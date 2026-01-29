import os
import requests
import time
import re
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor, as_completed
from verl import DataProto

# =========================================================
# [防死锁导入区]
# =========================================================
# 1. 尽量兼容不同 verl 版本的 AbstractRewardManager 路径
#    - 有些 pip 版本没有 verl.workers.reward_manager.abstract
try:
    from verl.workers.reward_manager.abstract import AbstractRewardManager  # type: ignore
except Exception:
    try:
        # 某些版本可能在 __init__ 里导出
        from verl.workers.reward_manager import AbstractRewardManager  # type: ignore
    except Exception:
        # 兜底：不继承也能被框架调用（只要实现 __call__）
        AbstractRewardManager = object  # type: ignore
# 2. 只导入 registry 模块的具体字典对象 (如果能导出的化)
# 为了避免 import registry 导致死锁，我们直接修改 registry.py 里的字典
# 但这里我们采用最稳妥的方式：运行时获取
import sys

# ===== 1. 定义核心类 =====
# 尝试使用装饰器注册（如果可用）
try:
    # register 的位置也可能随版本变化
    try:
        from verl.workers.reward_manager.registry import register  # type: ignore
    except Exception:
        from verl.workers.reward_manager import register  # type: ignore
    @register("math_judge")
    class MathRewardManager(AbstractRewardManager):
        def __init__(self, tokenizer=None, num_examine=1, **kwargs):
            # 某些版本/兜底 object 没有 __init__
            try:
                super().__init__(tokenizer, num_examine, None, **kwargs)
            except Exception:
                pass
            self.tokenizer = tokenizer 
            self.num_examine = num_examine
            # 减少并发数以避免API限流，默认32（可根据API限制调整）
            self.max_workers = kwargs.get("max_workers", 32)
            print(f"[MathRewardManager] Initialized with {self.max_workers} workers.")

        def __call__(self, data: DataProto, return_dict: bool = False):
            # 检查是否已有rm_scores（参考旧文件的实现）
            if "rm_scores" in data.batch.keys():
                if return_dict:
                    reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                    reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                    return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
                else:
                    return data.batch["rm_scores"]
            
            batch_size = len(data)
            
            # 从data.batch中提取responses并解码（参考旧文件的实现）
            response_ids = data.batch["responses"]
            prompt_ids = data.batch.get("prompts", None)
            prompt_length = prompt_ids.shape[-1] if prompt_ids is not None else 0
            
            # 计算有效响应长度
            if 'attention_mask' in data.batch:
                if prompt_length > 0:
                    valid_response_lengths = data.batch['attention_mask'][:, prompt_length:].sum(dim=-1)
                else:
                    valid_response_lengths = data.batch['attention_mask'].sum(dim=-1)
            else:
                valid_response_lengths = torch.full((batch_size,), response_ids.shape[-1], device=response_ids.device)
            
            # 解码响应文本
            solutions = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True) if self.tokenizer else [""] * batch_size
            
            # 提取ground_truth和extra_info
            ground_truths = []
            extra_infos = []
            data_sources = []
            
            # 兼容不同的数据格式
            if "reward_model" in data.non_tensor_batch:
                ground_truths = [data[i].non_tensor_batch.get("reward_model", {}).get("ground_truth", "") for i in range(batch_size)]
            elif "ground_truth" in data.non_tensor_batch:
                ground_truths = data.non_tensor_batch.get("ground_truth", [""] * batch_size)
            elif "label" in data.non_tensor_batch:
                labels = data.non_tensor_batch.get("label", [])
                ground_truths = [str(labels[i]) if i < len(labels) else "" for i in range(batch_size)]
            else:
                ground_truths = [""] * batch_size
            
            # 提取extra_info
            if "extra_info" in data.non_tensor_batch:
                extra_infos_raw = data.non_tensor_batch.get("extra_info", [])
                # 处理 numpy 数组：转换为 Python 列表
                if isinstance(extra_infos_raw, np.ndarray):
                    extra_infos_raw = extra_infos_raw.tolist()
                # 处理列表
                if isinstance(extra_infos_raw, list):
                    extra_infos = []
                    for item in extra_infos_raw:
                        # 确保每个元素都是字典
                        if isinstance(item, dict):
                            extra_infos.append(item)
                        elif isinstance(item, np.ndarray):
                            # 如果是 numpy 数组，尝试转换为字典或使用默认值
                            try:
                                extra_infos.append(item.item() if item.size == 1 else {})
                            except:
                                extra_infos.append({})
                        else:
                            extra_infos.append({})
                    # 确保长度匹配 batch_size
                    while len(extra_infos) < batch_size:
                        extra_infos.append({})
                    extra_infos = extra_infos[:batch_size]
                else:
                    # 如果不是列表，尝试转换为字典
                    if isinstance(extra_infos_raw, dict):
                        extra_infos = [extra_infos_raw] * batch_size
                    else:
                        extra_infos = [{}] * batch_size
            else:
                extra_infos = [{}] * batch_size
            
            # 提取data_source
            if "data_source" in data.non_tensor_batch:
                data_sources = data.non_tensor_batch.get("data_source", ["math"] * batch_size)
            else:
                data_sources = ["math"] * batch_size
            
            # 从extra_info中提取questions（用于数学问题）
            questions = []
            for i in range(batch_size):
                q = ""
                if i < len(extra_infos):
                    # 确保 extra_infos[i] 是字典
                    extra_info_item = extra_infos[i]
                    if not isinstance(extra_info_item, dict):
                        # 如果不是字典，尝试转换或使用默认值
                        if isinstance(extra_info_item, np.ndarray):
                            try:
                                extra_info_item = extra_info_item.item() if extra_info_item.size == 1 else {}
                            except:
                                extra_info_item = {}
                        else:
                            extra_info_item = {}
                    
                    # 安全地获取 messages 或 prompt
                    msgs = extra_info_item.get('messages', []) if isinstance(extra_info_item, dict) else []
                    if not msgs:
                        msgs = extra_info_item.get('prompt', []) if isinstance(extra_info_item, dict) else []
                    
                    if isinstance(msgs, dict): 
                        msgs = msgs.get('items', [])
                    if isinstance(msgs, list):
                        for m in reversed(msgs):
                            if isinstance(m, dict) and m.get('role') == 'user': 
                                q = m.get('content', '')
                                break
                questions.append(q)

            # 并发计算奖励
            results = {}
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_idx = {
                    executor.submit(get_total_reward, data_sources[i], solutions[i], ground_truths[i], extra_infos[i] if i < len(extra_infos) else {}, questions[i]): i
                    for i in range(batch_size)
                }
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try: 
                        results[idx] = future.result()
                    except Exception as e:
                        print(f"[MathRewardManager] Error computing reward for index {idx}: {e}")
                        results[idx] = 0.0

            # 创建reward_tensor并填充
            reward_tensor = torch.zeros_like(response_ids, dtype=torch.float32)
            
            for i in range(batch_size):
                if i in results:
                    # 将奖励放在有效响应长度的最后一个位置
                    valid_len = valid_response_lengths[i].item()
                    if valid_len > 0:
                        idx = max(0, min(valid_len - 1, reward_tensor.shape[1] - 1))
                        reward_tensor[i, idx] = results[i]

            if return_dict: 
                return {"reward_tensor": reward_tensor}
            return reward_tensor
except ImportError:
    # 如果无法导入 register，定义类但不使用装饰器
    class MathRewardManager(AbstractRewardManager):
        def __init__(self, tokenizer=None, num_examine=1, **kwargs):
            try:
                super().__init__(tokenizer, num_examine, None, **kwargs)
            except Exception:
                pass
            self.tokenizer = tokenizer 
            self.num_examine = num_examine
            # 减少并发数以避免API限流，默认32（可根据API限制调整）
            self.max_workers = kwargs.get("max_workers", 32)
            print(f"[MathRewardManager] Initialized with {self.max_workers} workers.")

        def __call__(self, data: DataProto, return_dict: bool = False):
            # 检查是否已有rm_scores（参考旧文件的实现）
            if "rm_scores" in data.batch.keys():
                if return_dict:
                    reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                    reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                    return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
                else:
                    return data.batch["rm_scores"]
            
            batch_size = len(data)
            
            # 从data.batch中提取responses并解码（参考旧文件的实现）
            response_ids = data.batch["responses"]
            prompt_ids = data.batch.get("prompts", None)
            prompt_length = prompt_ids.shape[-1] if prompt_ids is not None else 0
            
            # 计算有效响应长度
            if 'attention_mask' in data.batch:
                if prompt_length > 0:
                    valid_response_lengths = data.batch['attention_mask'][:, prompt_length:].sum(dim=-1)
                else:
                    valid_response_lengths = data.batch['attention_mask'].sum(dim=-1)
            else:
                valid_response_lengths = torch.full((batch_size,), response_ids.shape[-1], device=response_ids.device)
            
            # 解码响应文本
            solutions = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True) if self.tokenizer else [""] * batch_size
            
            # 提取ground_truth和extra_info
            ground_truths = []
            extra_infos = []
            data_sources = []
            
            # 兼容不同的数据格式
            if "reward_model" in data.non_tensor_batch:
                ground_truths = [data[i].non_tensor_batch.get("reward_model", {}).get("ground_truth", "") for i in range(batch_size)]
            elif "ground_truth" in data.non_tensor_batch:
                ground_truths = data.non_tensor_batch.get("ground_truth", [""] * batch_size)
            elif "label" in data.non_tensor_batch:
                labels = data.non_tensor_batch.get("label", [])
                ground_truths = [str(labels[i]) if i < len(labels) else "" for i in range(batch_size)]
            else:
                ground_truths = [""] * batch_size
            
            # 提取extra_info
            if "extra_info" in data.non_tensor_batch:
                extra_infos_raw = data.non_tensor_batch.get("extra_info", [])
                # 处理 numpy 数组：转换为 Python 列表
                if isinstance(extra_infos_raw, np.ndarray):
                    extra_infos_raw = extra_infos_raw.tolist()
                # 处理列表
                if isinstance(extra_infos_raw, list):
                    extra_infos = []
                    for item in extra_infos_raw:
                        # 确保每个元素都是字典
                        if isinstance(item, dict):
                            extra_infos.append(item)
                        elif isinstance(item, np.ndarray):
                            # 如果是 numpy 数组，尝试转换为字典或使用默认值
                            try:
                                extra_infos.append(item.item() if item.size == 1 else {})
                            except:
                                extra_infos.append({})
                        else:
                            extra_infos.append({})
                    # 确保长度匹配 batch_size
                    while len(extra_infos) < batch_size:
                        extra_infos.append({})
                    extra_infos = extra_infos[:batch_size]
                else:
                    # 如果不是列表，尝试转换为字典
                    if isinstance(extra_infos_raw, dict):
                        extra_infos = [extra_infos_raw] * batch_size
                    else:
                        extra_infos = [{}] * batch_size
            else:
                extra_infos = [{}] * batch_size
            
            # 提取data_source
            if "data_source" in data.non_tensor_batch:
                data_sources = data.non_tensor_batch.get("data_source", ["math"] * batch_size)
            else:
                data_sources = ["math"] * batch_size
            
            # 从extra_info中提取questions（用于数学问题）
            questions = []
            for i in range(batch_size):
                q = ""
                if i < len(extra_infos):
                    msgs = extra_infos[i].get('messages', []) or extra_infos[i].get('prompt', [])
                    if isinstance(msgs, dict): 
                        msgs = msgs.get('items', [])
                    if isinstance(msgs, list):
                        for m in reversed(msgs):
                            if m.get('role') == 'user': 
                                q = m.get('content', '')
                                break
                questions.append(q)

            # 并发计算奖励
            results = {}
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_idx = {
                    executor.submit(get_total_reward, data_sources[i], solutions[i], ground_truths[i], extra_infos[i], questions[i]): i
                    for i in range(batch_size)
                }
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try: 
                        results[idx] = future.result()
                    except Exception as e:
                        print(f"[MathRewardManager] Error computing reward for index {idx}: {e}")
                        results[idx] = 0.0

            # 创建reward_tensor并填充
            reward_tensor = torch.zeros_like(response_ids, dtype=torch.float32)
            
            for i in range(batch_size):
                if i in results:
                    # 将奖励放在有效响应长度的最后一个位置
                    valid_len = valid_response_lengths[i].item()
                    if valid_len > 0:
                        idx = max(0, min(valid_len - 1, reward_tensor.shape[1] - 1))
                        reward_tensor[i, idx] = results[i]

            if return_dict: 
                return {"reward_tensor": reward_tensor}
            return reward_tensor

# ===== 2. 核心注册逻辑 (运行时动态注入) =====
# 如果装饰器注册失败，尝试手动注册
try:
    try:
        from verl.workers.reward_manager.registry import REWARD_MANAGER_REGISTRY  # type: ignore
    except Exception:
        # 有些版本可能把注册表放在别处；如果拿不到就跳过（至少模块能导入）
        REWARD_MANAGER_REGISTRY = None  # type: ignore
    if isinstance(REWARD_MANAGER_REGISTRY, dict):
        if "math_judge" not in REWARD_MANAGER_REGISTRY:
            REWARD_MANAGER_REGISTRY["math_judge"] = MathRewardManager
            print(f"[Module] 已手动注册 math_judge 到 REWARD_MANAGER_REGISTRY")
        else:
            print(f"[Module] math_judge 已存在于注册表中")
except Exception as e:
    print(f"[Module] 手动注册失败: {e}，尝试备用方法")
    # 备用方法：通过 sys.modules
    try:
        if 'verl.workers.reward_manager.registry' in sys.modules:
            registry_module = sys.modules['verl.workers.reward_manager.registry']
            if hasattr(registry_module, 'REWARD_MANAGER_REGISTRY'):
                registry_module.REWARD_MANAGER_REGISTRY['math_judge'] = MathRewardManager
                print(f"[Module] 已通过 sys.modules 注入 math_judge")
    except Exception as e2:
        print(f"[Module] 备用注册方法也失败: {e2}")

# ===== 3. 工具函数 =====
os.environ["api_key"] = os.getenv("api_key", "")
os.environ["api_base"] = os.getenv("api_base", "")
API_KEY = os.environ.get("api_key")
API_BASE = os.environ.get("api_base")
MODEL_NAME = ""

def _call_llm_api(payload, retries=10, timeout=500):
    """
    调用 LLM API，带重试和指数退避
    参考 simulator_reward_0105.py 的实现方式
    
    Args:
        payload: API 请求负载
        retries: 重试次数（默认10次，与 http_utils 一致）
        timeout: 超时时间（秒，默认500秒，与 simulator_reward_0105.py 一致）
    """
    if not API_KEY or not API_BASE: 
        return None
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    url = f"{API_BASE}/chat/completions" if not API_BASE.endswith("completions") else API_BASE
    
    # 使用与 simulator_reward_0105.py 相同的请求格式：data=json.dumps()
    import json
    data_str = json.dumps(payload)
    
    for attempt in range(retries):
        try:
            # 使用与 simulator_reward_0105.py 相同的超时设置：timeout=500
            response = requests.post(
                url, 
                headers=headers, 
                data=data_str,  # 使用 data=json.dumps() 格式，与 simulator_reward_0105.py 一致
                timeout=timeout
            )
            
            if response.status_code == 200:
                # 使用与 simulator_reward_0105.py 相同的解析方式
                try:
                    response_json = json.loads(response.text.strip())
                    # 检查是否有错误
                    if "error" in response_json:
                        error_type = response_json["error"].get("type", "")
                        if error_type == "rate_limit_exceeded":
                            wait_time = min(2 ** attempt, 30)
                            print(f"[_call_llm_api] Rate limit exceeded, waiting {wait_time}s before retry {attempt + 1}/{retries}")
                            if attempt < retries - 1:
                                time.sleep(wait_time)
                                continue
                        else:
                            print(f"[_call_llm_api] API error: {response_json['error']}")
                            if attempt < retries - 1:
                                time.sleep(min(2 ** attempt, 10))
                                continue
                    return response_json
                except json.JSONDecodeError as e:
                    print(f"[_call_llm_api] JSON decode error: {e}, response text: {response.text[:200]}")
                    if attempt < retries - 1:
                        time.sleep(min(2 ** attempt, 5))
                        continue
            elif response.status_code == 429:
                # 限流：指数退避，最多等待30秒
                wait_time = min(2 ** attempt, 30)
                print(f"[_call_llm_api] Rate limited (429), waiting {wait_time}s before retry {attempt + 1}/{retries}")
                if attempt < retries - 1:
                    time.sleep(wait_time)
            elif response.status_code >= 500:
                # 服务器错误：指数退避
                wait_time = min(2 ** attempt, 10)
                print(f"[_call_llm_api] Server error ({response.status_code}), waiting {wait_time}s before retry {attempt + 1}/{retries}")
                if attempt < retries - 1:
                    time.sleep(wait_time)
            else:
                # 其他错误：短暂等待后重试
                print(f"[_call_llm_api] HTTP {response.status_code}, response: {response.text[:200]}")
                if attempt < retries - 1:
                    time.sleep(min(2 ** attempt, 5))
        except requests.exceptions.Timeout as e:
            wait_time = min(2 ** attempt, 15)
            print(f"[_call_llm_api] Timeout on attempt {attempt + 1}/{retries} (timeout={timeout}s), waiting {wait_time}s before retry")
            if attempt < retries - 1:
                time.sleep(wait_time)
        except requests.exceptions.ConnectionError as e:
            wait_time = min(2 ** attempt, 10)
            print(f"[_call_llm_api] Connection error on attempt {attempt + 1}/{retries}: {e}, waiting {wait_time}s")
            if attempt < retries - 1:
                time.sleep(wait_time)
        except Exception as e:
            wait_time = min(2 ** attempt, 5)
            print(f"[_call_llm_api] Error on attempt {attempt + 1}/{retries}: {e}, waiting {wait_time}s")
            if attempt < retries - 1:
                time.sleep(wait_time)
    
    print(f"[_call_llm_api] All {retries} attempts failed, returning None")
    return None

def get_total_reward(data_source, solution_str, ground_truth, extra_info=None, question=None):
    """
    计算数学问题的奖励分数（基于对话历史判断）
    
    Args:
        data_source: 数据源标识
        solution_str: 模型生成的解答
        ground_truth: 标准答案（保留参数以兼容，但不使用）
        extra_info: 额外信息，应包含对话历史 messages
        question: 问题文本（保留参数以兼容，但不使用）
    
    Returns:
        float: 奖励分数 (0.0-1.0)
    """
    # 从extra_info中提取对话历史
    conversation_history = ""
    if extra_info:
        msgs = extra_info.get('messages', []) or extra_info.get('prompt', [])
        if isinstance(msgs, dict): 
            msgs = msgs.get('items', [])
        if isinstance(msgs, list):
            # 构建对话历史字符串
            conversation_parts = []
            for m in msgs:
                role = m.get('role', '')
                content = m.get('content', '')
                if role and content:
                    conversation_parts.append(f"{role.capitalize()}: {content}")
            conversation_history = "\n".join(conversation_parts)
    
    # 如果没有对话历史，使用solution_str作为上下文
    if not conversation_history:
        conversation_history = f"User: [Math problem]\nAssistant: {solution_str}"
    else:
        # 将当前回答添加到对话历史
        conversation_history += f"\nAssistant: {solution_str}"
    
    # 构造 Judge Prompt (English Version)
    # 核心逻辑：基于对话历史判断答案质量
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
            {"role": "user", "content": user_prompt}
        ], 
        "temperature": 0.1, 
        "max_tokens": 10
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
