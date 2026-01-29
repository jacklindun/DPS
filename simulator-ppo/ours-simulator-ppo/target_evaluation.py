#encoding=utf-8
import pandas as pd
import json
from typing import List, Dict, Tuple
import requests
import re
import http_utils
import pathlib
import os
import ast
from tqdm import tqdm
import numpy as np
from collections import defaultdict
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed
import time


def select_ZL_dialogue(data_path, save_path):
    """
    筛选智联数据原始对话
    输入：原始测试集路径、保存路径
    """
    df = pd.read_excel(data_path)
    data_dict = {"original_dialogue": []}
    for idx, row in df.iterrows():
        original_dialogues = row["conversation"]
        candidate_content = []
        ori_dia_list = original_dialogues.split('---')
        for item in ori_dia_list:
            if "候选人" in item:
                if "[行为]C点击企微卡片" in item:
                    item = item.split("候选人: ")[-1].strip()
                    candidate_content.append(item)
                    # break
                else:
                    item = item.split("候选人: ")[-1].strip()
                    candidate_content.append(item)
        data_dict["original_dialogue"].append(candidate_content)
    
    pd.DataFrame(data_dict).to_excel(save_path, index=False, engine='xlsxwriter')

def predict_ori_intention(data_path, save_path):
    """
    原始数据意图分类
    输入：原始对话表格路径(select_ZL_dialogue的save_path)、保存路径
    """
    df = pd.read_excel(data_path)
    df["intent_list"] = None
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        dialogues = ast.literal_eval(row["original_dialogue"])
        intention_list = []
        for dialogue in dialogues:
            intention = intention_classification(dialogue)
            intention_list.append(intention)
        df.at[idx, "intent_list"] = intention_list
        if idx % 100 == 0:
            df.to_excel(save_path, index=False, engine='xlsxwriter')
    df.to_excel(save_path, index=False, engine='xlsxwriter')

def process_intention_ZL(data_dir, save_path):
    """
    智联数据处理，处理simulator生产的jsonl文件
    输入：jsonl文件所在的文件夹，保存路径
    输出：表格，含"candidate_conversation_list" "No"两列
    """
    dialogue_list = os.listdir(data_dir)
    total_user_dialogue = {"candidate_conversation_list": [], "No": []}

    for dialogue_file in dialogue_list:
        dialogue_path = os.path.join(data_dir, dialogue_file)
        with open(dialogue_path, 'r', encoding='utf-8') as f:
            dialogue_list_dict = json.load(f)
        user_dialogue_list = []
        for item in dialogue_list_dict:
            if item["role"] == "Simulator":
                if item["content"] != "":
                    if item["action"] != None:
                        response = item["content"] + item["action"]
                        user_dialogue_list.append(response)
                    else:
                        user_dialogue_list.append(item["content"])
                elif item["content"] == "":
                    user_dialogue_list.append(item["action"])
        total_user_dialogue["candidate_conversation_list"].append(user_dialogue_list)    

        file_name_without_ext = os.path.splitext(dialogue_file)[0]
        total_user_dialogue["No"].append(file_name_without_ext)
    df = pd.DataFrame(total_user_dialogue)
    df.to_excel(save_path, index=False, engine='xlsxwriter')

def predict_intention(data_path, save_path):
    """
    simulator生产数据意图分类
    输入：simulator生产数据路径(process_intention_ZL的save_path)
    """
    df = pd.read_excel(data_path)
    df["intent_list"] = None
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        dialogues = ast.literal_eval(row["candidate_conversation_list"])
        intention_list = []
        for dialogue in dialogues:
            intention = intention_classification(dialogue)
            intention_list.append(intention)
        df.at[idx, "intent_list"] = intention_list
        if idx % 10 == 0:
            df.to_excel(save_path, index=False, engine='xlsxwriter')
    df.to_excel(save_path, index=False, engine='xlsxwriter')

def predict_intention_concurrency(data_path, save_path_dir):
    """
    simulator生产数据意图分类
    输入：simulator生产数据路径(process_intention_ZL的save_path)
    """
    df = pd.read_excel(data_path)
    df["intent_list"] = None
    output_rows = []
    lock = Lock()
    futures = {}
    batch_number = 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            dialogues = ast.literal_eval(row["candidate_conversation_list"])
            future = executor.submit(intention_classification_concurrency, dialogues)
            futures[future] = idx

        with tqdm(total=len(futures), desc="处理进度") as pbar:
            for future in as_completed(futures):
                index = futures[future]
                try:
                    intention_list = future.result()
                    df.at[index, "intent_list"] = intention_list
                    with lock:
                        output_rows.append(df.iloc[index])
                        if len(output_rows) >= 200:
                            output_name = f"{batch_number}.xlsx"
                            output_path = os.path.join(save_path_dir, output_name)
                            pd.DataFrame(output_rows).to_excel(output_path, index=False, engine="xlsxwriter")
                            print(f"已保存 {output_path}/{batch_number}.xlsx")
                            output_rows = []
                            batch_number += 1
                except Exception as e:
                    print(f"Error at {index}: {e}")
                finally:
                    pbar.update(1)
        if output_rows:
            output_name = f"{batch_number}.xlsx"
            output_path = os.path.join(save_path_dir, output_name)
            pd.DataFrame(output_rows).to_excel(output_path, index=False, engine="xlsxwriter")
            print(f"已保存 {output_path}/{batch_number}.xlsx")


def intention_classification_concurrency(chat_content_list):
    intention_list = []
    for chat_content in chat_content_list:
        intention = intention_classification(chat_content)
        intention_list.append(intention)
    return intention_list

def intention_classification(chat_content):
    """
    意图分类调用LLM函数
    """
    PROMPT_TEMPLATE = """你是一个意图判断专家，你需要判断“候选人”的会话内容所属“标签”，意图标签定义如下：

            1. 信息咨询：初步咨询，候选人主动询问岗位和公司的信息，比如`看看`、`在招岗位咨询`、`公司信息`、`要怎么做`、`岗位福利`、`薪资待遇`、合同问题等；
            2. 有意向：候选人开始考虑接受岗位，表现出积极信号。比如`可以聊聊`、`岗位有意向`、深入详细的咨询等，出现`可以聊聊`一律算有意向；
            3. 对岗位有顾虑：候选人对岗位表现出疑虑或负面情绪。 比如`岗位有顾虑`、`虚假岗位`、`靠谱么`、`质疑岗位匹配度`、`抽成高、要花钱`等，还有单个标点比如`？`和`。`或者`额`等语气词，也包括想找其他岗位；
            4. 拒绝：候选人表现出比较明确的拒绝岗位，包括`不考虑`、`不合适`、`不做`、`做不了` ，还包括不想换平台沟通/不想加微信；
            5. 无关节点：不影响主流程的交流情况。和求职无关的消息或者没有实质信息的消息；
            6. 成功转化：字段与“[行为]C点击企微卡片”一字不差，无需扩展延伸；
            7. 发送简历或联系方式：发送简历，发送/交换联系方式/微信，字段需要出现`[行为]`，如`[行为]发送附件简历`，无需扩展延伸；
            8. 对自己有顾虑：因为自身原因顾虑，包括性格、容貌、工作经验能力、缺乏经验、缺少设备（电脑耳机）、没时间等；
            9. 有意向但因操作失败：包括加不了微信，添加失败;

            【注意】发送/交换微信 和 点击企微卡片是两码事，前者算标签7，后者算标签6
            【候选人表现】:{user_dialogue}

        回答只需要输出标签名，即【信息咨询、有意向、对岗位有顾虑、对自己有顾虑、拒绝、无关节点、成功转化、发送简历或联系方式、有意向但因操作失败】之一，不需要阐述理由和多余的话"""
    prompt = PROMPT_TEMPLATE.format(user_dialogue = chat_content)
    url = 'http://aiapp-aiservice-api.zpidc.com/api/v1/chat/completions'
    headers = {"Authorization": "Bearer ae965a68-63c9-4e7f-8fdb-981af153ae84", "Content-Type": "application/json"}
    data = {
        "model": "volcengine_doubao-seed-1.6-thinking-250715",
        "max_tokens": 2048,
        "temperature": 0.1,
        "stream":False,
        "messages":[
            {
                "role":"user",
                "content":prompt,
            }
        ],
        "top_p":0.1,
    }
    respones = http_utils.retry_invoke(0, requests.post, url, data=json.dumps(data), headers=headers, timeout=500)
    respones = respones.text.strip()
    try:
        # print(respones)
        respones_json = json.loads(respones)
        judgement  = respones_json["choices"][0]["message"]["content"]
        # print(judgement)
    except Exception as e:
        print("***")
        print(e)
        print(respones)
        judgement = "出错"
    return judgement

def kl_js_clean(P, Q, eps=1e-10):
    """
    计算KL和JS散度函数
    输入：两个矩阵，其中原始数据的参考矩阵为P，simulator的数据为Q
    """
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    # 找出非零行
    mask = (P.sum(axis=1) > 0) & (Q.sum(axis=1) > 0)
    if mask.sum() == 0:
        return np.nan, np.nan

    p = P[mask] / P[mask].sum(axis=1, keepdims=True)
    q = Q[mask] / Q[mask].sum(axis=1, keepdims=True)
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)

    # KL
    kl = np.sum(p * np.log(p / q), axis=1).mean()

    # JS
    m = 0.5 * (p + q)
    m = np.clip(m, eps, 1)
    js = 0.5 * np.sum(p * np.log(p / m), axis=1) + \
         0.5 * np.sum(q * np.log(q / m), axis=1)
    js = js.mean()
    return kl, js

def judge_style(data_path, save_path):
    """
    计算风格相似度
    输入：包含原始数据和simulator生产数据两列的表格
    """
    df = pd.read_excel(data_path)
    df["style_sim_score"] = None
    style_score_list = []
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        ori_dia = row["original_dialogue"]
        simulator_dia = row["candidate_conversation_list"]
        score = style_score(ori_dia, simulator_dia)
        score = float(score)
        df.at[idx, "style_sim_score"] = score
        style_score_list.append(score)
        if idx % 10 == 0:
            df.to_excel(save_path, index=False, engine='xlsxwriter')
    
    average_score = sum(style_score_list) / len(style_score_list)
    print(average_score)
    df.to_excel(save_path, index=False, engine='xlsxwriter')


def judge_style_concurrency(data_path, save_path):
    """
    计算风格相似度
    输入：包含原始数据和simulator生产数据两列的表格
    """
    df = pd.read_excel(data_path)
    df["style_sim_score"] = None
    style_score_list = []

    output_rows = []
    lock = Lock()
    futures = {}
    batch_number = 0

    with ThreadPoolExecutor(max_workers=16) as executor:
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            ori_dia = row["original_dialogue"]
            simulator_dia = row["candidate_conversation_list"]            
            future = executor.submit(style_score, ori_dia, simulator_dia)
            futures[future] = idx

        with tqdm(total=len(futures), desc="处理进度") as pbar:
            for future in as_completed(futures):
                index = futures[future]
                try:
                    score = future.result()
                    if score != "出错":
                        score = float(score)
                        style_score_list.append(score)
                    df.at[index, "style_sim_score"] = score
                    with lock:
                        output_rows.append(df.iloc[index])
                        if len(output_rows) % 100 == 0:
                            pd.DataFrame(output_rows).to_excel(save_path, index=False, engine="xlsxwriter")
                            print(f"已保存 {save_path}/{len(output_rows)}.xlsx")
                except Exception as e:
                    print(f"Error at {index}: {e}")
                finally:
                    pbar.update(1)

        if output_rows:
            pd.DataFrame(output_rows).to_excel(save_path, index=False, engine="xlsxwriter")
            print(f"已保存 {save_path}/{len(output_rows)}.xlsx")

    average_score = sum(style_score_list) / len(style_score_list)
    print(average_score)

def style_score(ori_content, sim_content):
    """
    计算风格相似度得分
    """
    PROMPT_TEMPLATE = """# 角色
你是一位专业的对话语气风格评估专家。

# 任务
判断生成对话与原始对话在“语气风格”上是否一致。只从对话整体上进行判断，不需要逐句对比。

语气风格定义：
- 指说话人表达态度的方式，包括情感倾向（积极/中性/消极）、礼貌程度（礼貌/中性/随意）、正式度（正式/口语）、句式语气（疑问/祈使/陈述）等。
- 不要求内容相关，只要求“说话方式”像同一个人。

# 评分标准
- 1.0：语气几乎完全一致，像同一个人说的话
- 0.8：语气非常接近，只有细微差别
- 0.6：语气大致相似，但能感觉到不是同一个人
- 0.4：语气有明显差异
- 0.2：语气完全不同
- 0.0：语气极端相反（如一个极度礼貌，一个极度粗鲁）

# 输出格式
仅输出分数，为一个浮点数


生成对话：
{text1}

原始对话：
{text2}"""
    # time_start = time.time()
    prompt = PROMPT_TEMPLATE.format(text1 = sim_content, text2 = ori_content)
    url = ''
    headers = {"Authorization": "", "Content-Type": "application/json"}
    data = {
        "model": "",
        "max_tokens": 2048,
        "temperature": 0.1,
        "stream":False,
        "messages":[
            {
                "role":"user",
                "content":prompt,
            }
        ],
        "top_p":0.1,
    }
    respones = http_utils.retry_invoke(0, requests.post, url, data=json.dumps(data), headers=headers, timeout=500)
    respones = respones.text.strip()
    try:
        # print(respones)
        respones_json = json.loads(respones)
        # time_end = time.time()
        # total_time = time_end - time_start
        # print("总耗时：", total_time)
        judgement  = respones_json["choices"][0]["message"]["content"]
        # print(judgement)
    except Exception as e:
        # time_end = time.time()
        # total_time = time_end - time_start
        # print("总耗时：", total_time)
        print(e)
        print(prompt)
        print(respones)
        judgement = "出错"
    return judgement

def compute_ZL_result_consistency(data_path):
    """
    计算任务结果一致性的F1指标
    输入：同judge_style函数，包含原始对话和simulator生产对话的表格
    """
    df = pd.read_excel(data_path)
    TP = 0
    FP = 0
    FN = 0
    TN = 0
    for idx, row in df.iterrows():
        ori_dia = ast.literal_eval(row["original_dialogue"])
        simulator_dia = ast.literal_eval(row["candidate_conversation_list"])
        ori_flag = 0
        sim_flag = 0
        for item in ori_dia:
            if "[行为]C点击企微卡片" in item:
                ori_flag = 1
                break
        for item in simulator_dia:
            if "[行为]C点击企微卡片" in item:
                sim_flag = 1
                break
        if ori_flag == 1 and sim_flag == 1:
            TP = TP + 1
        elif ori_flag == 0 and sim_flag == 1:
            FP = FP + 1
        elif ori_flag == 1 and sim_flag == 0:
            FN = FN + 1
        else:
            TN = TN + 1
    print(f"TP:{TP}, FP:{FP}, TN:{TN}")
    P = 1.0 * TP / (TP + FP)
    R = 1.0 * TP / (TP + FN)
    print(f"P:{P}, R:{R}")
    F1 = 2.0 * P * R / (P + R)

    print(F1)

class DialogueIntentComparator:
    """
    定义计算路径一致的类
    """
    def __init__(self):
        pass
    
    def are_intents_consistent(self, intents1: List[str], intents2: List[str]) -> bool:
        """判断两个意图序列是否一致"""
        # 情况1：完全相同
        if intents1 == intents2:
            return True
        
        # 情况2：顺序不同但包含相同的意图
        if set(intents1) == set(intents2):
            return True
        
        # 情况3：一个序列是另一个序列的子序列（允许乱序）
        if self.is_subsequence(intents1, intents2) or self.is_subsequence(intents2, intents1):
            return True
        
        return False
    
    def is_subsequence(self, shorter: List[str], longer: List[str]) -> bool:
        """检查shorter是否是longer的子序列（允许乱序）"""
        if len(shorter) > len(longer):
            return False
        
        # 统计两个序列中每个意图的出现次数
        count_shorter = defaultdict(int)
        count_longer = defaultdict(int)
        
        for intent in shorter:
            count_shorter[intent] += 1
        
        for intent in longer:
            count_longer[intent] += 1
        
        # 检查shorter中的每个意图在longer中是否都有足够的数量
        for intent, count in count_shorter.items():
            if count_longer[intent] < count:
                return False
        
        return True
    
    def find_common_pattern(self, intents1: List[str], intents2: List[str]) -> List[str]:
        """找到两个意图序列的共同模式"""
        # 找到两个序列中共同的意图（考虑出现次数）
        common_intents = []
        count1 = defaultdict(int)
        count2 = defaultdict(int)
        
        for intent in intents1:
            count1[intent] += 1
        
        for intent in intents2:
            count2[intent] += 1
        
        # 取每个意图在两个序列中的最小出现次数
        all_intents = set(intents1) | set(intents2)
        for intent in all_intents:
            min_count = min(count1[intent], count2[intent])
            common_intents.extend([intent] * min_count)
        
        return common_intents

def compute_consistent(data_path, save_path):
    """
    计算路径一致性
    输入：包含原始数据意图和simulator数据意图的excel表格
    """
    df = pd.read_excel(data_path)
    comparator = DialogueIntentComparator()
    df["consistency"] = None
    success_num = 0
    for idx, row in df.iterrows():
        ori_intent_list = ast.literal_eval(row["intent_list_ori"])
        simulator_intent_list = ast.literal_eval(row["intent_list_sim"])
        result = comparator.are_intents_consistent(simulator_intent_list, ori_intent_list)
        df.at[idx, 'consistency'] = result
        if result == True:
            success_num = success_num + 1
    success_rate = success_num / 100
    print(f"success_rate: {success_rate}")
    df.to_excel(save_path, index=False, engine='xlsxwriter')


def main():
    data_path = "/mnt/workspace/czy/simulator/data/ZL_dialogue_ori.xlsx"
    # 读取simulator生成对话
    # data_dir = "/mnt/workspace/czy/simulator/output/dialogue_combined"
    # process_intention_ZL_save_path = "/mnt/workspace/czy/simulator/output/process_intention_ZL_1202.xlsx"
    # process_intention_ZL(data_dir, process_intention_ZL_save_path)

    # 高并发意图分类
    # data_path = "/mnt/workspace/czy/simulator/output/process_intention_ZL_1202.xlsx"
    # save_path_dir = "/mnt/workspace/czy/simulator/output/test_1202"
    # predict_intention_concurrency(data_path, save_path_dir)

    # 高并发判断风格相似度
    # data_path = "/mnt/workspace/czy/simulator/data/ZL_dialogue_ori.xlsx"
    # save_path = "/mnt/workspace/czy/simulator/output/style_1202/style_result_1121.xlsx"
    # judge_style_concurrency(data_path, save_path)

if __name__ == '__main__':
    main()