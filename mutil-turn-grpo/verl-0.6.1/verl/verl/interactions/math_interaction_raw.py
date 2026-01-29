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


def call_llm_simulator(messages, simulator_url=None, max_retries=5, retry_sleep=10, timeout=600):
    """
    调用学生模型（simulator）进行多轮对话
    返回: (reasoning_content, response_dict)
    response_dict格式: {"metrics": {...}, "content": "..."}
    """
    # 默认URL，可以从config传入
    url = simulator_url or 'http://22.12.153.200:8000/v1/chat/completions'
    headers = {"Content-Type": "application/json"}
    
    payload = json.dumps(
        {
            "model": "math_simulator",
            "messages": messages,
            "temperature": 0.7,
            "top_p": 0.95,
            "max_tokens": 2048
        }
    )
    
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, data=payload, timeout=timeout)
            resp.raise_for_status()
            full_output = json.loads(resp.text)
            
            full_output = full_output["choices"][0]["message"]["content"]
            
            # 尝试提取思维链（如果有）
            reasoning_match = re.search(r"<think>(.*?)</think>", full_output, re.DOTALL)
            reasoning_content = reasoning_match.group(1).strip() if reasoning_match else ""
            llm_response = full_output.replace(reasoning_content, "").replace("</think>", "").replace("<think>", "").strip()
            
            # 解析JSON响应
            # 可能包含前置的思维链文本，需要提取JSON部分
            simulator_response = None
            try:
                # 先尝试直接解析
                simulator_response = json.loads(llm_response)
            except json.JSONDecodeError:
                # 如果失败，尝试提取JSON部分
                json_start = llm_response.find('{')
                if json_start != -1:
                    bracket_count = 0
                    json_end = -1
                    for i in range(json_start, len(llm_response)):
                        if llm_response[i] == '{':
                            bracket_count += 1
                        elif llm_response[i] == '}':
                            bracket_count -= 1
                            if bracket_count == 0:
                                json_end = i + 1
                                break
                    
                    if json_end != -1:
                        json_str = llm_response[json_start:json_end]
                        try:
                            simulator_response = json.loads(json_str)
                        except json.JSONDecodeError:
                            pass
            
            if simulator_response is None:
                raise Exception("Failed to parse simulator response as JSON")
            
            if "metrics" not in simulator_response or "content" not in simulator_response:
                raise Exception("Invalid response from LLM simulator: missing metrics or content")
            
            return reasoning_content, simulator_response

        except Exception as e:
            if attempt == max_retries:
                print("最后一次仍失败：按你的要求返回空字符串")
                # 返回默认值
                return "", {
                    "metrics": {
                        "Trust": 0.0, 
                        "Info_Gain": 0.0, 
                        "Boredom": 10, 
                        "Intention": 0.0
                    }, 
                    "content": ""
                }
            time.sleep(retry_sleep)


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
        self.simulator_url = config.get("simulator_url", "http://22.12.153.200:8000/v1/chat/completions")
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
        simulator_prompt = kwargs['extra_info']['user_prompt']  # 学生模型的prompt（已注入problem）
        agent_prompt = kwargs['extra_info']['assistant_prompt']  # 教师模型的prompt
        
        instance = self._instance_dict[instance_id]
        
        # 构建学生模型的消息历史
        simulator_message = [{"role": "system", "content": simulator_prompt}]
        
        # 从messages中提取对话历史
        # messages格式：[system, user, assistant, user, assistant, ...]
        # 注意：第一句由学生发起，所以messages[1]应该是user（学生的第一句话）
        # user是学生的回复，assistant是教师的回复（由框架的actor-model生成）
        for item in messages[1:]:  # 跳过system message
            if item["role"] == "user":
                # 这是学生的回复，对学生模型来说是assistant（学生模型自己说的话）
                simulator_message.append({"role": "assistant", "content": item["content"]})
            elif item["role"] == "assistant":
                # 这是教师的回复（由框架的actor-model生成），对学生模型来说是user
                # 需要解析JSON格式（如果教师返回的是JSON）
                teacher_content = item["content"]
                try:
                    # 尝试解析JSON
                    teacher_json = json.loads(teacher_content)
                    if isinstance(teacher_json, dict) and "content" in teacher_json:
                        teacher_content = teacher_json["content"]
                except:
                    pass
                simulator_message.append({"role": "user", "content": teacher_content})
        
        # print("simulator message:", simulator_message)
        #print("*************************************************************************")
        
        # 调用学生模型生成响应
        reasoning_content, student_response = call_llm_simulator(
            simulator_message, 
            simulator_url=self.simulator_url
        )
        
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

