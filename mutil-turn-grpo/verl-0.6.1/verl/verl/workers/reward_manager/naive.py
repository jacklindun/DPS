import torch
from collections import defaultdict
from typing import Any
from concurrent.futures import ThreadPoolExecutor # Import for multi-threading
from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager

@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source") -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        # Added max_workers to control thread count


    def _process_single_item(self, i, data_item):
        """Helper method to process a single data item in a thread."""
        prompt_ids = data_item.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]

        valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
        valid_prompt_ids = prompt_ids[-valid_prompt_length:]

        response_ids = data_item.batch["responses"]
        valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]

        # Decode tokens to strings
        prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
        response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

        ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        data_source = data_item.non_tensor_batch[self.reward_fn_key]
        extra_info = data_item.non_tensor_batch.get("extra_info", {}).copy() # Copy to avoid race conditions
        
        num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
        rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
        extra_info["num_turns"] = num_turns
        extra_info["rollout_reward_scores"] = rollout_reward_scores

        score = self.compute_score(
            data_source=data_source,
            solution_str=response_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
        )

        return i, score, valid_response_length, prompt_str, response_str, ground_truth, data_source

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        already_print_data_sources = {}

        # Use ThreadPoolExecutor for parallel processing
        items = [(i, data[i]) for i in range(len(data))]
        with ThreadPoolExecutor(max_workers=16) as executor:
            # map ensures we process them, but we use submit if we want more control
            futures = [executor.submit(self._process_single_item, i, item) for i, item in items]
            
            for future in futures:
                i, score, valid_res_len, p_str, r_str, gt, d_source = future.result()

                # Process the score results
                if isinstance(score, dict):
                    reward = score["score"]
                    for key, value in score.items():
                        reward_extra_info[key].append(value)
                else:
                    reward = score

                # Assign to tensor (index i ensures correct order)
                reward_tensor[i, valid_res_len - 1] = reward

                # Handle debug printing (Serial logic to avoid garbled console output)
                if d_source not in already_print_data_sources:
                    already_print_data_sources[d_source] = 0

                if already_print_data_sources[d_source] < self.num_examine:
                    already_print_data_sources[d_source] += 1
                    print(f"[prompt] {p_str}\n[response] {r_str}\n[ground_truth] {gt}")
                    print(f"[score] {score}\n" + "-"*20)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": dict(reward_extra_info)}
        return reward_tensor