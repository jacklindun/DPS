import os
import re
import time

import requests

# Note:
# - This file is intentionally NOT registering any reward manager (no @register).
# - It is safe to be loaded via verl.utils.import_utils.load_extern_object as `custom_reward_function.path`.

os.environ["api_key"] = os.getenv(
    "api_key",
    "",
)
os.environ["api_base"] = os.getenv("api_base", "")

API_KEY = os.environ.get("api_key")
API_BASE = os.environ.get("api_base")
MODEL_NAME = os.getenv("reward_model_name", "")


def _call_llm_api(payload, retries: int = 3):
    if not API_KEY or not API_BASE:
        return None
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    url = f"{API_BASE}/chat/completions" if not API_BASE.endswith("completions") else API_BASE
    for attempt in range(retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            if response.status_code == 200:
                return response.json()
            if response.status_code == 429:
                time.sleep(2 * (attempt + 1))
            else:
                time.sleep(1)
        except Exception as e:
            print(f"[_call_llm_api] Error on attempt {attempt + 1}: {e}")
            time.sleep(1)
    return None


def get_total_reward(data_source, solution_str, ground_truth, extra_info=None, question=None):
    """
    计算数学问题的奖励分数（基于对话历史判断）

    Args:
        data_source: 数据源标识（保留参数以兼容，不使用）
        solution_str: 模型生成的解答
        ground_truth: 标准答案（保留参数以兼容，不使用）
        extra_info: 额外信息，应包含对话历史 messages
        question: 问题文本（保留参数以兼容，不使用）

    Returns:
        float: 奖励分数 (0.0-1.0)
    """
    conversation_history = ""
    if extra_info:
        msgs = extra_info.get("messages", []) or extra_info.get("prompt", [])
        if isinstance(msgs, dict):
            msgs = msgs.get("items", [])
        if isinstance(msgs, list):
            conversation_parts = []
            for m in msgs:
                role = m.get("role", "")
                content = m.get("content", "")
                if role and content:
                    conversation_parts.append(f"{role.capitalize()}: {content}")
            conversation_history = "\n".join(conversation_parts)

    if not conversation_history:
        conversation_history = f"User: [Math problem]\nAssistant: {solution_str}"
    else:
        conversation_history += f"\nAssistant: {solution_str}"

    system_prompt = """You are an expert Math Grader. Your task is to evaluate the assistant's response in a math problem solving conversation.

Scoring Criteria (Total 1.0):
1. [Logical Rigor] (0.4): Are the derivation steps mathematically sound? Are there any hallucinations or logical leaps?
2. [Correctness] (0.4): Is the final answer correct? Does the reasoning lead to a valid solution?
3. [Conciseness] (0.2): Is the explanation clear and to the point? (Penalty for excessive filler words, repetitive politeness, or "yapping").

Output Format:
Output ONLY a single floating-point number between 0.0 and 1.0. Do not provide any explanation."""

    user_prompt = f"""
[Conversation History]
{conversation_history}

Please rate the Assistant's final response (0.0 - 1.0):
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 10,
    }
    res_json = _call_llm_api(payload)
    if res_json:
        try:
            content = res_json.get("choices", [])[0].get("message", {}).get("content", "")
            match = re.search(r"(\d+(\.\d+)?)", content)
            if match:
                return max(0.0, min(1.0, float(match.group(1))))
        except Exception as e:
            print(f"[get_total_reward] Error parsing response: {e}")
    return 0.0

