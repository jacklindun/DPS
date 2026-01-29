# Copyright 2025 CollabLLM team and/or its affiliates
# Copyright 2025 Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import inspect
import asyncio
import importlib.util
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Optional

import torch
from transformers import PreTrainedTokenizer

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register as reward_manager_register
from verl.workers.reward_manager.abstract import AbstractRewardManager


def conversation_level_reward_func(messages, reward_scores, metrics, **kwargs
) -> torch.Tensor:
    """
    Async version of conversation-level reward function.

    Apply conversation-level reward function to the future interactions between the user simulator
    and policy model, which are generated from `verl/interactions/collabllm_interation.py`
    """

    rewards = {}
    for metric in metrics:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        metric_file_path = os.path.join(current_dir, f"metrics/{metric}.py")

        if not os.path.exists(metric_file_path):
            print(f"Error: Metric file '{metric_file_path}' not found. Assigning 0 to metric '{metric}'.")
            rewards[metric] = 0.0
            continue

        spec = importlib.util.spec_from_file_location(f"metric_{metric}", metric_file_path)
        if spec is None:
            print(f"Error: Could not create spec for metric '{metric}'. Assigning 0 to metric '{metric}'.")
            rewards[metric] = 0.0
            continue

        module = importlib.util.module_from_spec(spec)

        try:
            sys.modules[f"metric_{metric}"] = module
            assert spec.loader is not None
            spec.loader.exec_module(module)
        except Exception as e:
            print(f"Error loading metric module from '{metric_file_path}': {e}. Assigning 0 to metric '{metric}'.")
            rewards[metric] = 0.0
            continue

        # Assume each metric file has a compute_score function
        if not hasattr(module, "compute_score"):
            print(
                f"Error: Function 'compute_score' not found in '{metric_file_path}'. Assigning 0 to metric '{metric}'."
            )
            rewards[metric] = 0.0
            continue

        compute_score_fn = module.compute_score
        rewards[metric] = compute_score_fn(messages, reward_scores, **kwargs)


    # Return dict with metric names as keys
    return {metric: torch.tensor(reward, dtype=torch.float32) for metric, reward in rewards.items()}


@reward_manager_register("gsm8k")
class IHRRewardManager(AbstractRewardManager):
    """
    The Reward Manager used in https://github.com/Wuyxin/collabllm/
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        num_examine: int,
        metric_weights: dict,
        reward_fn_key: str = "data_source",
        compute_score: Optional[Callable] = None,
        normalize_by_data_source=False,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        # 使用 conversation_level_reward_func 作为默认值，确保 solution_ref 等参数能正确传递给各个 metric
        self.compute_score = compute_score or conversation_level_reward_func
        self.reward_fn_key = reward_fn_key

        self.metric_weights = metric_weights
        self.normalize_by_data_source = normalize_by_data_source

        self.metrics = list(self.metric_weights.keys())


    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]
        # Use thread-compatible async loop management instead of asyncio.run()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

        def _compute_one(i: int, data_item):
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]

            # NOTE: valid_prompt_ids / valid_response_ids not used in current logic, keep only lengths
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()

            messages = data_item.non_tensor_batch["messages"]
            reward_scores = data_item.non_tensor_batch["reward_scores"]

            # 根据1.py的数据格式，solution_ref可能存储在：
            # 1. interaction_kwargs['extra_info']['solution_ref']
            # 2. reward_model['ground_truth']
            # 3. 直接存储在 non_tensor_batch['extra_info']['solution_ref']（如果框架做了扁平化）
            # 4. 直接存储在 non_tensor_batch['ground_truth']
            solution_ref = ""
            ground_truth = ""

            interaction_kwargs = data_item.non_tensor_batch.get("interaction_kwargs", {})
            if isinstance(interaction_kwargs, dict):
                extra_info_from_kwargs = interaction_kwargs.get("extra_info", {})
                if isinstance(extra_info_from_kwargs, dict):
                    solution_ref = extra_info_from_kwargs.get("solution_ref", "")

            if "reward_model" in data_item.non_tensor_batch:
                reward_model = data_item.non_tensor_batch["reward_model"]
                if isinstance(reward_model, dict):
                    ground_truth = reward_model.get("ground_truth", "")

            if not solution_ref:
                extra_info = data_item.non_tensor_batch.get("extra_info", {})
                if isinstance(extra_info, dict):
                    solution_ref = extra_info.get("solution_ref", "")

            if not ground_truth:
                ground_truth = data_item.non_tensor_batch.get("ground_truth", "")

            if not solution_ref and ground_truth:
                solution_ref = ground_truth

            scores_by_metrics = self.compute_score(
                messages, reward_scores, self.metrics, solution_ref=solution_ref
            )

            weighted_scores_by_metrics = {
                metric: torch.clamp(
                    scores_by_metrics[metric] * self.metric_weights[metric],
                    min=-1.0,
                    max=1.0,
                )
                for metric in self.metrics
            }

            scores = torch.stack([weighted_scores_by_metrics[metric] for metric in self.metrics]).sum(dim=0)
            return i, valid_response_length, scores_by_metrics, scores

        # 并行按sample计算reward（避免逐个for循环阻塞），但限制并发避免打爆外部LLM/IO
        batch_size = 128
        max_workers = 128
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_compute_one, i, data[i]) for i in range(batch_size)]
            for future in as_completed(futures):
                i, valid_response_length, scores_by_metrics, scores = future.result()
                print("scores_by_metrics:", scores_by_metrics)
                reward_tensor[i, valid_response_length.item() - 1] = scores

        if return_dict:
            return {"reward_tensor": reward_tensor}
        else:
            return reward_tensor


from verl.experimental.reward.reward_loop import register
from verl.experimental.reward.reward_loop.base import RewardLoopManagerBase


@register("gsm8k")
class IHRRewardLoopManager(RewardLoopManagerBase):
    """The reward manager."""

    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        self.compute_score = compute_score or default_compute_score
        self.is_async_reward_score = inspect.iscoroutinefunction(self.compute_score)
        self.reward_router_address = reward_router_address

        self.metric_weights = config['reward_model']['reward_kwargs']['metric_weights']
        self.metrics = list(self.metric_weights.keys())
        self.reward_model_tokenizer = reward_model_tokenizer

    async def run_single(self, data: DataProto) -> dict:
        assert len(data) == 1, "Only support single data item"
        data_item = data[0]
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]
        
        messages = data.non_tensor_batch["extra_info"]["messages"]
        reward_scores = data.non_tensor_batch["extra_info"]["turn_scores"]
        
        # 获取solution_ref（如果存在）
        extra_info = data.non_tensor_batch.get("extra_info", {})
        solution_ref = extra_info.get("solution_ref", "")
        ground_truth = data.non_tensor_batch.get("ground_truth", "")
        if not solution_ref and ground_truth:
            solution_ref = ground_truth

        if self.is_async_reward_score:
            scores_by_metrics = await self.compute_score(
                messages,
                reward_scores,
                self.metrics,
                reward_router_address=self.reward_router_address,
                reward_model_tokenizer=self.reward_model_tokenizer,
                solution_ref=solution_ref,
            )
        else:
            scores_by_metrics = await self.loop.run_in_executor(
                None,
                lambda: self.compute_score(
                    messages,
                    reward_scores,
                    self.metrics,
                    reward_router_address=self.reward_router_address,
                    reward_model_tokenizer=self.reward_model_tokenizer,
                    solution_ref=solution_ref,
                ),
            )
        print("scores_by_metrics:", scores_by_metrics)
        reward_extra_info = {}

        weighted_scores_by_metrics = {
            metric: torch.clamp(
                scores_by_metrics[metric] * self.metric_weights[metric],
                min=-1.0,
                max=1.0,
            )
            for metric in self.metrics
        }
        score = torch.stack([weighted_scores_by_metrics[metric] for metric in self.metrics]).sum(dim=0)

        reward_extra_info["acc"] = score

        reward = score

        return {"reward_score": reward, "reward_extra_info": reward_extra_info}
