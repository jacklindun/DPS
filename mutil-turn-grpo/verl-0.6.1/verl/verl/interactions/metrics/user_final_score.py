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

import re
import os
import json
import requests
import time

os.environ["api_key"] = ""
os.environ["api_base"] = ""
API_KEY = os.environ.get("api_key")
API_BASE = os.environ.get("api_base")

# 尝试导入http_utils（如果存在）
try:
    import http_utils
    HTTP_UTILS_AVAILABLE = True
except ImportError:
    HTTP_UTILS_AVAILABLE = False


def llm_check_answer_correctness(teacher_response: str, reference_answer: str) -> bool:
    """
    使用LLM判断教师回复是否与参考答案逻辑一致
    
    Args:
        teacher_response: 教师的回复内容
        reference_answer: 参考答案（solution_ref）
    
    Returns:
        bool: 如果教师回复与参考答案逻辑一致返回True，否则返回False
    """
    if not teacher_response or not reference_answer:
        return False
    
    PROMPT_TEMPLATE = """# Role
You are a Result-Oriented Math Judge. Evaluate the **Teacher's RESPONSES** throughout the dialogue.

# Priority Rules (Execute in Order)

1. **GLOBAL ANSWER SEARCH (Highest Priority)**:
   - Scan ALL of the Teacher's messages in the history.
   - Did the Teacher provide a definitive **Final Answer** (number/conclusion) at ANY point?
   - **YES**: Compare it with the Reference's final answer.
     - If matches: **CORRECT** (Stop here. Ignore previous steps or methods).
     - If contradicts: **INCORRECT** (Stop here).

2. **LOGIC SAFETY CHECK (If no final answer found)**:
   - If the Teacher has NOT yet given a final answer:
     - Check the Teacher's reasoning steps.
     - Is there a factual mathematical error or contradiction with the Reference?
     - **YES** -> **INCORRECT**.
     - **NO** -> **CORRECT** (Be lenient. If incomplete or explaining, it is Correct).

3. **SAFE HARBOR**:
   - Greetings, encouragement, or off-topic chat -> **CORRECT**.

# Input Data
**Reference Solution**:
{reference_answer}

**Dialogue History**:
{history_text}

# Output (JSON)
Return a single JSON object.
{{
  "status": "CORRECT" | "INCORRECT"
}}"""
    
    # PROMPT_TEMPLATE uses {history_text}; we pass the full dialogue/history here
    prompt = PROMPT_TEMPLATE.format(
        reference_answer=reference_answer.strip(),
        history_text=teacher_response.strip(),
    )
    
    url = f'{API_BASE}/chat/completions'
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    data = {
        "model": "",
        "max_tokens": 2048,
        "temperature": 0.1,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "top_p": 0.1,
    }
    
    last_error = None
    for attempt in range(3):
        try:
            # 使用http_utils.retry_invoke（如果可用）或直接使用requests.post
            if HTTP_UTILS_AVAILABLE:
                response = http_utils.retry_invoke(0, requests.post, url, data=json.dumps(data), headers=headers, timeout=500)
            else:
                response = requests.post(url, data=json.dumps(data), headers=headers, timeout=500)
            
            if response is None:
                raise Exception("响应为None")
            
            response_json = json.loads(response.text.strip())
            
            # 速率限制处理
            if "error" in response_json and response_json["error"].get("type") == "rate_limit_exceeded":
                wait = 2 ** attempt
                time.sleep(wait)
                continue
            
            # 兼容不同响应结构
            if "choices" in response_json:
                judgement_text = response_json["choices"][0]["message"]["content"]
            elif "result" in response_json:
                judgement_text = response_json["result"]
            else:
                raise KeyError(f"无效响应: {response_json}")
            
            # 清理输出，尝试解析JSON
            judgement_text = judgement_text.strip()
            
            # 尝试提取JSON部分（可能包含在markdown代码块中）
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', judgement_text, re.DOTALL)
            if json_match:
                judgement_text = json_match.group(1)
            else:
                # 尝试直接查找JSON对象
                json_match = re.search(r'\{.*\}', judgement_text, re.DOTALL)
                if json_match:
                    judgement_text = json_match.group(0)
            
            # 解析JSON
            try:
                judgement_json = json.loads(judgement_text)
                status = judgement_json.get("status", "").upper()
                
                # 判断是否正确
                if status == "CORRECT":
                    return True
                elif status == "INCORRECT":
                    return False
                else:
                    # 如果status字段不存在或格式不对，尝试从文本中推断
                    if "correct" in status.lower() or "正确" in judgement_text:
                        return True
                    elif "incorrect" in status.lower() or "错误" in judgement_text:
                        return False
                    else:
                        # 默认返回False（保守策略）
                        return False
            except json.JSONDecodeError:
                # 如果JSON解析失败，尝试从文本中提取状态
                judgement_lower = judgement_text.lower()
                if '"status": "correct"' in judgement_lower or '"status":"correct"' in judgement_lower:
                    return True
                elif '"status": "incorrect"' in judgement_lower or '"status":"incorrect"' in judgement_lower:
                    return False
                elif "correct" in judgement_lower and "incorrect" not in judgement_lower:
                    return True
                elif "incorrect" in judgement_lower:
                    return False
                else:
                    # 默认返回False（保守策略）
                    return False
            
        except Exception as e:
            last_error = e
            if attempt == 2:
                break
            time.sleep(0.5)  # 短暂等待后重试
    
    # 出错时返回False（保守策略）
    # print(f"[答案判断] API调用出错: {last_error}")
    return False


def compute_score(messages, reward_scores, **kwargs):
    """
    计算最终奖励：检查教师agent是否给出了正确答案
    
    Args:
        messages: 对话消息列表
        reward_scores: 奖励分数（未使用）
        **kwargs: 额外参数，包括solution_ref（参考答案）
    
    Returns:
        float: 如果教师给出了正确答案返回1.0，否则返回0.0
    """
    # 从kwargs获取参考答案
    solution_ref = kwargs.get("solution_ref", "")
    
    if not solution_ref:
        # 如果没有参考答案，返回0
        return 0.0
    
    # 处理messages的不同格式：可能是字典{"messages": [...]}或列表[...]
    if isinstance(messages, dict):
        message_list = messages.get("messages", [])
    elif isinstance(messages, list):
        message_list = messages
    else:
        return 0.0
    
    # 遍历所有消息，收集所有教师（assistant）的回复
    assistant_messages = []
    for idx, message in enumerate(message_list):
        # 处理消息的不同格式：可能是对象（有.role属性）或字典（有["role"]键）
        if hasattr(message, 'role'):
            role = message.role
            content = message.content if hasattr(message, 'content') else str(message)
        elif isinstance(message, dict):
            role = message.get("role", "")
            content = message.get("content", "")
        else:
            continue
            
        if role == 'assistant':
            assistant_messages.append(content)
    
    if not assistant_messages:
        return 0.0

    # 将messages中所有assistant的对话一次性拼接给LLM做最终判断（只调用一次LLM）
    # 注意：这里评测的是“整体对话是否与reference一致”，而不是逐条判定
    assistant_conversation = "\n\n".join(
        [f"Assistant message {i+1}:\n{m}" for i, m in enumerate(assistant_messages)]
    )

    return 1.0 if llm_check_answer_correctness(assistant_conversation, solution_ref) else 0.0
