# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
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
from copy import deepcopy
import logging
import json
import os
from typing import Any, Optional
from uuid import uuid4
from . import http_utils

from .base import BaseInteraction
import time
import re

import asyncio
import importlib.util
import os
import sys
from typing import Any, Callable, Optional


pattern_json = r'```json(.*?)```'
logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

import requests

# Simulator prompt 模板（原 simulator_prompt.json 的内容）
SIMULATOR_PROMPT_TEMPLATE = """## Role

You are a learner seeking help to solve a math problem. You must conduct a multi-turn natural dialogue with a math tutor/assistant based on the provided  problem statement . In each turn, you must output both:

1. An internal quantified evaluation of the interaction (four metrics), and
2. A tutor-visible reply (content).

## Tasks

1. Using the tutor's latest message and the dialogue context, assign absolute scores for the four internal metrics.
2. Generate the tutor-visible reply text (`content`).
3. Your analysis and scoring must be grounded and actionable: every key judgment must map to a concrete add/subtract reason for at least one metric, based only on the dialogue facts and the learner profile/problem constraints. 

## Metric Definitions & Rules 

### Trust (0.0–1.0): credibility of the tutor's help/solution, not friendliness
Add points if the tutor:
* Uses correct and consistent reasoning/notation
* Explicitly respects constraints (domain, method restrictions, required rigor, assumptions)
* Provides verifiable steps or checks (plug-back, boundary cases, alternative sanity check)
* Is transparent about uncertainty instead of bluffing

Subtract points if the tutor:
* Makes math/logical errors, contradicts themself, or ignores constraints
* Hand-waves critical steps ("obvious", "clearly") without justification
* Misses domain/special cases or introduces extraneous solutions
* Overclaims correctness without support


### Info_Gain (0.0–1.0): does this turn move me closer to a correct solution?
* 0.0: fluff / off-topic / non-answer
* 0.3–0.6: partial progress but missing a crucial bridge step
* 0.7–1.0: provides a key missing lemma/transform, a decisive strategy, a complete valid solution, or a strong verification that resolves uncertainty

"Key details" in math include:
* The decisive transformation/substitution/lemma and why it applies
* A correct next step that unblocks the solution
* A complete solution plus validation (e.g., check, edge cases)

### Boredom (integer 0–10): interaction friction / cognitive drag
Compute the final value using these rules:
* Tutor single message is too long relative to what I asked (e.g., >180 words or clearly verbose): +2
* Generic tutoring platitudes / vague filler: +2
* Repeats content already stated or asks again for info already provided: +3
* Dodges my question / answers something else: +2
* Overly abstract explanation without grounding in this specific problem: +2
* If the response is very direct and nails the key step/check efficiently: −1 (floor at 0)

Hard constraint: If Boredom ≥ 8, `content` must show clear impatience, cooling down, or readiness to stop.
If the learner-visible tone does not reflect that, do not set Boredom ≥ 8.

### Intention (0.0–1.0): willingness to continue with this tutor/approach
Semantic anchors:
* 0.25 = skeptical/reluctant but not ending
* 0.50 = willing to continue and ask follow-ups
* 0.75 = key needs mostly met; ready to proceed (e.g., "continue the solution", "try a variant")
* 1.00 = fully bought-in; delegate confidently (e.g., "verify everything and finalize", "solve next variation")

## Consistency Hard Constraints
* If the tutor clearly dodges the question or provides fluff without a usable next step: Info_Gain ≤ 0.2, Boredom ≥ 4, Trust ≤ 0.6.
* If the tutor makes a clear mathematical mistake or contradicts themself on a key point: Trust ≤ 0.4 (and typically Intention should drop).

## Inputs
* Math problem : `{problem}`

## Output Requirements
Each turn must output:
1. An internal metrics object with the four fields:
   * `Trust`, `Info_Gain`, `Boredom`, `Intention`
2. A tutor-visible reply:
   * `content`

All scores must align with the observable dialogue and stated constraints.

## Output Format 
CRITICAL: You must output ONLY a valid JSON object. No additional text, no explanations, no thinking tags, no markdown formatting. Start directly with { and end with }.

The JSON structure must be exactly (use double quotes for all keys and string values):
{"metrics": {"Trust": 0.0, "Info_Gain": 0.0, "Boredom": 0, "Intention": 0.0}, "content": "Reply content visible to tutor"}

Example valid output:
{"metrics": {"Trust": 0.7, "Info_Gain": 0.5, "Boredom": 2, "Intention": 0.6}, "content": "I see, thanks for clarifying."}

DO NOT include:
- Any text before or after the JSON
- <think> tags or thinking process
- Markdown code blocks (```json or ```)
- Explanations or comments
- Any other formatting

Your response must start with { and contain only the JSON object.
"""


def call_llm_simulator(messages, simulator_url=None, problem=None, max_retries=5, retry_sleep=10, timeout=600):
    """
    调用学生模型（simulator）进行多轮对话
    返回: (reasoning_content, response_dict)
    response_dict格式: {"metrics": {...}, "content": "..."}
    
    参数:
    - messages: 对话消息列表（第一个元素如果是system，会被忽略，因为那是教师agent的prompt）
    - simulator_url: simulator API的URL
    - problem: 数学问题内容，用于注入到prompt模板的{problem}占位符中
    """
    # 使用内置的 SIMULATOR_PROMPT_TEMPLATE 作为 system prompt
    simulator_prompt_content = SIMULATOR_PROMPT_TEMPLATE.strip()
    
    # 如果有传入 problem，替换 prompt 模板中的 {problem} 占位符
    if problem:
        simulator_prompt_content = simulator_prompt_content.replace("{problem}", problem)
    
    # 忽略传入的 messages 中的第一个 system prompt（那是教师agent的prompt）
    # 使用内置的 SIMULATOR_PROMPT_TEMPLATE 作为学生的 system prompt
    if len(messages) > 0 and messages[0].get("role") == "system":
        # 跳过第一个 system message（教师agent的prompt），添加学生的 system prompt
        messages = [{"role": "system", "content": simulator_prompt_content}] + messages[1:]
    else:
        # 如果没有 system message，在开头添加学生的 system prompt
        messages = [{"role": "system", "content": simulator_prompt_content}] + messages
    
    # 默认URL，可以从config传入
    url = simulator_url or ''
    headers = {
        "Authorization": "",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "",
        "max_completion_tokens": 4096,
        "temperature": 0.7,
        "stream": False,
        "messages": messages,
        "top_p": 0.95,
    }
    
    def _invoke(payload: dict) -> Any:
        """调用一次 simulator API，返回 requests.Response"""
        return http_utils.retry_invoke(0, requests.post, url, data=json.dumps(payload), headers=headers, timeout=timeout)

    def _clean_llm_text(text: str) -> str:
        # 清理响应内容：移除 <think> 标签及其内容
        cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        cleaned = re.sub(r'</think>', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'<think>', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'<\|end_of_solution\|>', '', cleaned)
        cleaned = cleaned.strip()
        # 兼容模型把模板里的 {{ }} 当字面量输出
        cleaned = cleaned.replace('{{', '{').replace('}}', '}')
        return cleaned

    def _extract_json_obj(text: str) -> Optional[dict]:
        """尽力从文本中提取并解析第一个 JSON object。"""
        if not text:
            return None
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass

        json_start = text.find('{')
        if json_start == -1:
            return None
        bracket_count = 0
        json_end = -1
        for k in range(json_start, len(text)):
            if text[k] == '{':
                bracket_count += 1
            elif text[k] == '}':
                bracket_count -= 1
                if bracket_count == 0:
                    json_end = k + 1
                    break
        if json_end == -1:
            return None
        json_str = text[json_start:json_end]
        try:
            obj = json.loads(json_str)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    try:
        response = _invoke(data)

        # 检查响应状态
        if response is None:
            raise Exception("API response is None")

        if hasattr(response, 'status_code') and response.status_code != 200:
            raise Exception(f"API returned status code {response.status_code}: {response.text[:500]}")

        response_text = response.text.strip() if hasattr(response, 'text') else str(response)

        if not response_text:
            raise Exception("API response is empty")

        try:
            response_json = json.loads(response_text)
        except json.JSONDecodeError as e:
            print(f"Failed to parse API response as JSON. Response text (first 500 chars): {response_text[:500]}")
            raise Exception(f"Failed to parse API response as JSON: {e}")

        if "choices" not in response_json or len(response_json["choices"]) == 0:
            raise Exception(f"API response missing choices: {response_json}")

        llm_response = response_json["choices"][0]["message"]["content"]
        reasoning_content = response_json["choices"][0]["message"].get("reasoning_content", "")

        cleaned_response = _clean_llm_text(llm_response)
        simulator_response = _extract_json_obj(cleaned_response)

        # 如果 simulator 没按要求输出 JSON（常见：输出一大段解释/评分文本），尝试二次“格式修复”调用
        # 如果无法解析JSON，直接舍弃该回复
        if simulator_response is None:
            print(f"Failed to parse JSON from response. Original content (first 500 chars): {llm_response[:500]}")
            print(f"Cleaned content (first 500 chars): {cleaned_response[:500]}")
            raise Exception(f"Failed to parse simulator response as JSON. Response: {cleaned_response[:200]}")

        if "metrics" not in simulator_response or "content" not in simulator_response:
            raise Exception(f"Invalid response from LLM simulator: missing metrics or content. Got: {simulator_response}")

        return reasoning_content, simulator_response

    except Exception as e:
        error_msg = str(e)
        print(f"最后一次仍失败：按你的要求返回空字符串，错误: {error_msg}")
        # 返回默认值（格式必须正确，包含metrics和content字段）
        default_response = {
            "metrics": {
                "Trust": 0.0, 
                "Info_Gain": 0.0, 
                "Boredom": 10, 
                "Intention": 0.0
            }, 
            "content": ""  # 错误时返回空字符串
        }
        # 打印返回的默认响应，确保格式正确
        print(f"返回默认响应: {default_response}")
        return "", default_response


# 注意：教师模型（agent）作为actor-model直接由强化学习框架调用，不需要API调用
# 框架会直接使用本地模型进行推理，所以这里不需要call_llm_agent函数


import math
def sigmoid(x):
    """Sigmoid激活函数，将输入映射到0-1之间"""
    return 1 / (1 + math.exp(-x))


def compute_fused_reward_sigmoid(trust, info_gain, boredom, intention):
    """
    基于学生模型的metrics计算reward
    使用sigmoid函数惩罚高boredom，奖励高trust、info_gain和intention
    """
    return sigmoid(5 - boredom) * ((trust + info_gain + intention) / 3)


class MathInteraction(BaseInteraction):
    """数学场景的多轮交互强化学习交互类
    
    - `start_interaction`: 开始一个交互实例
    - `generate_response`: 生成学生和教师的响应
    - `calculate_score`: 计算交互的reward
    - `finalize_interaction`: 结束交互实例
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self._instance_dict = {}
        
        # 从config读取配置
        # 学生模型（simulator）通过API调用
        self.simulator_url = config.get("simulator_url", "")
        # 注意：教师模型（agent）作为actor-model由框架直接使用，不需要API URL
        # prompt信息将从kwargs['extra_info']中读取，不再从文件加载

    async def start_interaction(
            self, instance_id: Optional[str] = None, ground_truth: Optional[str] = None, **kwargs
    ) -> str:

        if instance_id is None:
            instance_id = str(uuid4())
        
        # 从kwargs的extra_info中获取problem（如果存在）
        problem = ""
        if "extra_info" in kwargs and "problem" in kwargs["extra_info"]:
            problem = kwargs["extra_info"]["problem"]
        
        self._instance_dict[instance_id] = {
            "response": "",
            "ground_truth": ground_truth,
            "problem": problem,
            "reward": 0.0,
            "turn_count": 0,  # 记录学生说话的轮数（学生和教师各说6句，共6轮）
            "cumulative_reward": 0.0,  # 累计reward
            "turn_rewards": [],  # 每轮的reward列表
        }
        

        return instance_id

    async def generate_response(self, instance_id: str, messages: list[dict[str, Any]], **kwargs) -> tuple[
        bool, str, str, float, dict]:
        """
        生成一轮交互响应（只生成学生响应）
        返回: (should_terminate, agent_sys_prompt, user_response, reward, extra_info)
        - should_terminate: 是否终止对话
        - agent_sys_prompt: 教师模型的system prompt（框架会用这个作为actor-model的system prompt）
        - user_response: 学生的回复（框架会用这个作为actor-model的输入，生成教师的回复）
        - reward: 当前轮次的reward
        """
        # 从kwargs['extra_info']中读取prompt信息（与gsm8k_interaction.py保持一致）
        # 注意：在1.py中，user_prompt是学生模型的prompt，assistant_prompt是教师模型的prompt
        simulator_prompt = kwargs['extra_info']['user_prompt']  # 学生模型的prompt（已注入problem）
        agent_prompt = kwargs['extra_info']['assistant_prompt']  # 教师模型的prompt
        
        instance = self._instance_dict[instance_id]
        
        # 验证messages[0]应该是教师模型的system prompt
        # messages格式：[system(教师模型), user(学生第一句), assistant(教师回复), user(学生第二句), ...]
        if len(messages) > 0:
            assert messages[0]["role"] == "system", f"Expected system role, got {messages[0]['role']}"
            # messages[0]的内容应该是教师模型的prompt（agent_prompt）
            # 注意：框架可能会对prompt做处理，所以这里只做验证，不强制要求完全一致
        
        # 构建学生模型的消息历史
        # 注意：system prompt 会在 call_llm_simulator 中使用内置的 SIMULATOR_PROMPT_TEMPLATE 并注入 problem
        # 所以这里不添加 system prompt
        simulator_message = []
        
        # 从messages中提取对话历史（跳过messages[0]的system prompt，因为那是教师模型的prompt）
        # messages[1:]格式：[user(学生第一句), assistant(教师回复), user(学生第二句), ...]
        # 在simulator_message中：user=学生说的话，assistant=教师说的话
        for item in messages[1:]:  # 跳过system message（教师模型的prompt）
            if item["role"] == "user":
                # 这是学生的回复，对学生模型来说是user（学生说的话）
                simulator_message.append({"role": "user", "content": item["content"]})
            elif item["role"] == "assistant":
                # 这是教师的回复（由框架的actor-model生成），对学生模型来说是assistant
                # 需要解析JSON格式（如果教师返回的是JSON）
                teacher_content = item["content"]
                try:
                    # 尝试解析JSON
                    teacher_json = json.loads(teacher_content)
                    if isinstance(teacher_json, dict) and "content" in teacher_json:
                        teacher_content = teacher_json["content"]
                except:
                    pass
                simulator_message.append({"role": "assistant", "content": teacher_content})
        
        # 输出 simulator message，添加角色说明便于理解
        print("simulator message:", simulator_message)
        print("  [说明: user=学生说的话, assistant=教师说的话]")
        
        # 调用学生模型生成响应
        # 从 instance 中获取 problem，传递给 call_llm_simulator
        problem = instance.get("problem", "")
        reasoning_content, student_response = call_llm_simulator(
            simulator_message, 
            simulator_url=self.simulator_url,
            problem=problem
        )
        
        # 打印simulator返回的响应（用于调试）
        print("simulator response:", student_response)
        
        # 保存学生响应
        instance["response"] = student_response
        student_content = student_response.get("content", "")
        student_metrics = student_response.get("metrics", {})
        
        # 增加轮数计数器（每次generate_response被调用，说明学生说了一句话）
        instance["turn_count"] += 1
        
        # 计算reward
        is_complete, reward = await self.calculate_score(instance_id)
        
        # 更新累计reward
        instance["cumulative_reward"] += reward
        instance["turn_rewards"].append(reward)
        
        # 判断是否终止
        should_terminate_sequence = is_complete
        
        # 返回结果
        # user_response是学生的content（框架会用这个作为actor-model的输入，生成教师的回复）
        user_response = student_content
        
        return should_terminate_sequence, agent_prompt, user_response, reward, {}

    async def calculate_score(self, instance_id: str, **kwargs):
        """
        计算当前轮次的reward，并判断是否结束对话
        返回: (is_complete, reward)
        """
        instance = self._instance_dict[instance_id]
        response = instance["response"]
        
        if not response:
            return True, 0.0
        
        metrics = response.get("metrics", {})
        content = response.get("content", "")
        
        # 提取metrics
        trust = metrics.get("Trust", 0.0)
        info_gain = metrics.get("Info_Gain", 0.0)
        boredom = metrics.get("Boredom", 0)
        intention = metrics.get("Intention", 0.0)
        
        # 计算reward
        reward = compute_fused_reward_sigmoid(trust, info_gain, boredom, intention)
        
        # 判断是否结束对话
        is_complete = False
        
        # 终止条件：6轮对话强制结束（学生和教师各说6句）
        turn_count = instance.get("turn_count", 0)
        if turn_count >= 6:
            is_complete = True
        
        return is_complete, reward

    async def finalize_interaction(self, instance_id: str, **kwargs) -> None:
        """清理交互实例"""
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]

