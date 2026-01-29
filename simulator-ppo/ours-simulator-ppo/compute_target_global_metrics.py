# -*- coding: utf-8 -*-
"""
从真实数据 ppo_1229.json 计算全局指标的目标值
包括：
1. 意图转移矩阵（用于KL/JS散度计算）
2. 各意图类别的UQTD目标值（意图内表达多样性）

这些目标值将用于引导式学习，在PPO训练中引导模型生成符合真实数据分布的行为
"""

import json
import numpy as np
from collections import defaultdict
from typing import List, Dict
from tqdm import tqdm
import sys
import os

# 导入工具函数（避免循环依赖，直接实现）
def extract_candidate_text_from_message(msg: dict) -> str:
    """从消息中提取文本内容"""
    content = msg.get("content", "") or ""
    content = str(content)
    try:
        import json
        obj = json.loads(content)
        if isinstance(obj, dict) and "content" in obj:
            return obj.get("content") or ""
    except Exception:
        pass
    return content

def extract_candidate_action_from_message(msg: dict) -> str:
    """从消息中提取action"""
    if "action" in msg and msg.get("action"):
        return str(msg.get("action"))
    content = msg.get("content", "") or ""
    content = str(content)
    try:
        import json
        obj = json.loads(content)
        if isinstance(obj, dict) and obj.get("action"):
            return str(obj["action"])
    except Exception:
        pass
    return None

def llm_intention_classification(candidate_text: str, candidate_action: str) -> str:
    """
    使用LLM API进行意图分类
    （这里直接实现，避免导入simulator_reward1211.py造成循环依赖）
    """
    import requests
    import json
    import time
    import os
    
    # API配置（与simulator_reward1211.py保持一致）
    API_KEY = os.environ.get("api_key", "")
    API_BASE = os.environ.get("api_base", "")
    
    # 通过action判断（不需要调用LLM）
    C_CLICK_ACTION = "[行为]C点击企微卡片"
    SEND_RESUME_ACTION = "[行为]发送简历"
    SEND_ATTACH_RESUME_ACTION = "[行为]发送附件简历"
    SEND_PHONE_ACTION = "[行为]发送电话"
    APPLY_WECHAT_ACTION = "[行为]申请交换微信"
    
    if candidate_action == C_CLICK_ACTION:
        return "成功转化"
    elif candidate_action in [SEND_RESUME_ACTION, SEND_ATTACH_RESUME_ACTION, 
                              SEND_PHONE_ACTION, APPLY_WECHAT_ACTION]:
        return "发送简历或联系方式"
    
    if not candidate_text or not candidate_text.strip():
        return "信息咨询"
    
    chat_content = candidate_text
    if candidate_action:
        chat_content = f"{candidate_text} {candidate_action}"
    
    PROMPT_TEMPLATE = """你是一个意图判断专家，你需要判断"候选人"的会话内容所属"标签"，意图标签定义如下：

            1. 信息咨询：初步咨询，候选人主动询问岗位和公司的信息，比如`看看`、`在招岗位咨询`、`公司信息`、`要怎么做`、`岗位福利`、`薪资待遇`、合同问题等；
            2. 有意向：候选人开始考虑接受岗位，表现出积极信号。比如`可以聊聊`、`岗位有意向`、深入详细的咨询等，出现`可以聊聊`一律算有意向；
            3. 对岗位有顾虑：候选人对岗位表现出疑虑或负面情绪。 比如`岗位有顾虑`、`虚假岗位`、`靠谱么`、`质疑岗位匹配度`、`抽成高、要花钱`等，还有单个标点比如`？`和`。`或者`额`等语气词，也包括想找其他岗位；
            4. 拒绝：候选人表现出比较明确的拒绝岗位，包括`不考虑`、`不合适`、`不做`、`做不了` ，还包括不想换平台沟通/不想加微信；
            5. 无关节点：不影响主流程的交流情况。和求职无关的消息或者没有实质信息的消息；
            6. 成功转化：字段与"[行为]C点击企微卡片"一字不差，无需扩展延伸；
            7. 发送简历或联系方式：发送简历，发送/交换联系方式/微信，字段需要出现`[行为]`，如`[行为]发送附件简历`，无需扩展延伸；
            8. 对自己有顾虑：因为自身原因顾虑，包括性格、容貌、工作经验能力、缺乏经验、缺少设备（电脑耳机）、没时间等；
            9. 有意向但因操作失败：包括加不了微信，添加失败;

            【注意】发送/交换微信 和 点击企微卡片是两码事，前者算标签7，后者算标签6
            【候选人表现】:{user_dialogue}

        回答只需要输出标签名，即【信息咨询、有意向、对岗位有顾虑、对自己有顾虑、拒绝、无关节点、成功转化、发送简历或联系方式、有意向但因操作失败】之一，不需要阐述理由和多余的话"""
    
    prompt = PROMPT_TEMPLATE.format(user_dialogue=chat_content)
    url = f'{API_BASE}/chat/completions'
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    data = {
        "model": "",
        "max_tokens": 2048,
        "temperature": 0.1,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "top_p": 0.1,
    }
    
    # 尝试调用API（最多3次）
    for attempt in range(3):
        try:
            # 使用requests直接调用（这里简化，实际可能需要重试逻辑）
            response = requests.post(url, data=json.dumps(data), headers=headers, timeout=500)
            if response is None:
                raise Exception("响应为None")
            
            response_json = json.loads(response.text.strip())
            
            if "error" in response_json:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                else:
                    return "信息咨询"
            
            if "choices" in response_json:
                judgement = response_json["choices"][0]["message"]["content"]
            elif "result" in response_json:
                judgement = response_json["result"]
            else:
                return "信息咨询"
            
            judgement = judgement.strip()
            valid_intentions = [
                "信息咨询", "有意向", "对岗位有顾虑", "对自己有顾虑", 
                "拒绝", "无关节点", "成功转化", "发送简历或联系方式", 
                "有意向但因操作失败"
            ]
            for intent in valid_intentions:
                if intent in judgement:
                    return intent
            
            return judgement.split()[0] if judgement else "信息咨询"
            
        except Exception as e:
            if attempt == 2:
                print(f"[意图分类] API调用出错: {e}")
                return "信息咨询"
            time.sleep(0.5)
    
    return "信息咨询"

# 导入UQTD计算函数
try:
    from diversity_judge import uqtd_simcse
    UQTD_AVAILABLE = True
except ImportError:
    print("[警告] diversity_judge模块未找到，将跳过UQTD计算")
    UQTD_AVAILABLE = False

# 意图类别列表（与simulator_reward1211.py保持一致）
INTENT_CATEGORIES = [
    "信息咨询", "有意向", "对岗位有顾虑", "对自己有顾虑", 
    "拒绝", "无关节点", "成功转化", "发送简历或联系方式", 
    "有意向但因操作失败"
]

def build_transition_matrix_from_intent_lists(all_intent_lists: List[List[str]]) -> np.ndarray:
    """
    从多个意图序列构建意图转移矩阵
    
    Args:
        all_intent_lists: 所有对话的意图序列列表，每个元素是一个对话的意图序列
        
    Returns:
        n_intents × n_intents 的转移矩阵
    """
    n_intents = len(INTENT_CATEGORIES)
    matrix = np.zeros((n_intents, n_intents))
    
    intent_to_idx = {intent: idx for idx, intent in enumerate(INTENT_CATEGORIES)}
    
    # 遍历所有对话的意图序列
    for intent_list in all_intent_lists:
        for i in range(len(intent_list) - 1):
            from_intent = intent_list[i]
            to_intent = intent_list[i + 1]
            
            if from_intent in intent_to_idx and to_intent in intent_to_idx:
                from_idx = intent_to_idx[from_intent]
                to_idx = intent_to_idx[to_intent]
                matrix[from_idx][to_idx] += 1
    
    return matrix

def extract_intent_sequence_from_messages(messages: List[Dict]) -> List[str]:
    """
    从messages中提取意图序列
    
    Args:
        messages: 对话消息列表
        
    Returns:
        意图序列列表
    """
    intent_sequence = []
    
    for msg in messages:
        if msg.get("role") == "assistant":
            text = extract_candidate_text_from_message(msg)
            action = extract_candidate_action_from_message(msg)
            intent = llm_intention_classification(text, action)
            intent_sequence.append(intent)
    
    return intent_sequence

def compute_target_metrics(data_path: str, output_path: str = None, sample_limit: int = None):
    """
    计算目标全局指标
    
    Args:
        data_path: ppo_1229.json 文件路径
        output_path: 输出文件路径（如果为None，则使用默认路径）
        sample_limit: 限制处理的样本数量（用于测试，None表示处理全部）
    """
    print(f"正在加载数据: {data_path}")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if sample_limit:
        data = data[:sample_limit]
        print(f"限制处理前 {sample_limit} 条数据（用于测试）")
    
    print(f"共 {len(data)} 条对话数据")
    
    # 1. 提取所有对话的意图序列
    print("\n步骤1: 提取意图序列...")
    all_intent_sequences = []
    all_dialogues_by_intent = defaultdict(list)  # {intent: [text1, text2, ...]}
    
    for idx, item in enumerate(tqdm(data, desc="提取意图序列")):
        messages = item.get("messages", [])
        
        # 一次遍历提取意图序列并收集文本样本（避免重复调用LLM API）
        intent_sequence = []
        for msg in messages:
            if msg.get("role") == "assistant":
                text = extract_candidate_text_from_message(msg)
                action = extract_candidate_action_from_message(msg)
                intent = llm_intention_classification(text, action)
                intent_sequence.append(intent)
                
                # 同时收集各意图的文本样本（用于UQTD计算）
                # 只收集非"成功转化"意图的文本（因为成功转化没有文本内容）
                if intent != "成功转化" and text and text.strip():
                    text_str = text.strip()
                    # 去重（如果相同文本已存在，不重复添加）
                    if text_str not in all_dialogues_by_intent[intent]:
                        all_dialogues_by_intent[intent].append(text_str)
        
        if len(intent_sequence) > 0:
            all_intent_sequences.append(intent_sequence)
    
    print(f"成功提取 {len(all_intent_sequences)} 个意图序列")
    print(f"意图分布: {dict([(intent, len(texts)) for intent, texts in all_dialogues_by_intent.items()])}")
    
    # 2. 构建意图转移矩阵
    print("\n步骤2: 构建意图转移矩阵...")
    transition_matrix = build_transition_matrix_from_intent_lists(all_intent_sequences)
    
    # 转换为列表格式（便于JSON序列化）
    transition_matrix_list = transition_matrix.tolist()
    
    print("转移矩阵形状:", transition_matrix.shape)
    print("转移矩阵统计:")
    print(f"  总转移次数: {int(transition_matrix.sum())}")
    print(f"  非零元素数量: {int((transition_matrix > 0).sum())}")
    
    # 3. 计算各意图类别的UQTD值
    print("\n步骤3: 计算各意图类别的UQTD值...")
    uqtd_targets = {}
    
    if UQTD_AVAILABLE:
        for intent in INTENT_CATEGORIES:
            texts = all_dialogues_by_intent.get(intent, [])
            if len(texts) >= 2:
                print(f"  计算 {intent} 的UQTD（样本数: {len(texts)}）...")
                try:
                    uqtd_score = uqtd_simcse(texts)
                    uqtd_targets[intent] = float(uqtd_score)
                    print(f"    UQTD = {uqtd_score:.4f}")
                except Exception as e:
                    print(f"    计算UQTD时出错: {e}")
                    uqtd_targets[intent] = None
            else:
                print(f"  {intent}: 样本数不足（{len(texts)}），跳过UQTD计算")
                uqtd_targets[intent] = None
    else:
        print("  UQTD计算不可用，跳过")
        for intent in INTENT_CATEGORIES:
            uqtd_targets[intent] = None
    
    # 4. 保存结果
    target_metrics = {
        "transition_matrix": transition_matrix_list,
        "uqtd_targets": uqtd_targets,
        "intent_categories": INTENT_CATEGORIES,
        "num_dialogues": len(all_intent_sequences),
        "statistics": {
            "total_transitions": int(transition_matrix.sum()),
            "non_zero_elements": int((transition_matrix > 0).sum()),
            "intent_sample_counts": {intent: len(texts) for intent, texts in all_dialogues_by_intent.items()}
        }
    }
    
    if output_path is None:
        output_path = "ppo训练数据/target_global_metrics.json"
    
    print(f"\n步骤4: 保存结果到 {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(target_metrics, f, ensure_ascii=False, indent=2)
    
    print("\n目标指标计算完成！")
    print(f"\n结果摘要:")
    print(f"  - 意图转移矩阵: {transition_matrix.shape}")
    print(f"  - UQTD目标值: {len([v for v in uqtd_targets.values() if v is not None])} 个意图类别")
    print(f"  - 输出文件: {output_path}")
    
    return target_metrics

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="从真实数据计算全局指标目标值")
    parser.add_argument("--data_path", type=str, default="ppo训练数据/ppo_1229.json",
                       help="输入数据文件路径")
    parser.add_argument("--output_path", type=str, default="ppo训练数据/target_global_metrics.json",
                       help="输出文件路径")
    parser.add_argument("--sample_limit", type=int, default=None,
                       help="限制处理的样本数量（用于测试）")
    
    args = parser.parse_args()
    
    compute_target_metrics(args.data_path, args.output_path, args.sample_limit)

