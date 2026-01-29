import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from scipy.stats import entropy
from simcse import SimCSE
from tqdm import tqdm
from typing import List
import pandas as pd
import ast

# ---------- 配置 ----------
MAX_K = 20                # 是否确定k？
MODEL_NAME = "./unsup-simcse-bert-base-uncased"  # 无监督中文
RANDOM_STATE = 42
# --------------------------

def auto_k_cluster(emb, max_k=MAX_K):
    """Silhouette 自动选 k（2~max_k）"""
    best_k, best_score = 2, -1
    rng = range(2, min(max_k + 1, len(emb)))   # 至少 2 类
    for k in tqdm(rng, desc="选 k"):
        labels = MiniBatchKMeans(k, random_state=RANDOM_STATE, batch_size=256).fit_predict(emb)
        score = silhouette_score(emb, labels)
        if score > best_score:
            best_k, best_score = k, score
    print(f"自动选 k = {best_k}（Silhouette = {best_score:.3f}）")
    return best_k

def uqtd_simcse(questions: List[str]) -> float:
    """主流程：返回 UQTD ∈ [0,1]"""
    assert len(questions) >= 2, "问题数必须 ≥2"
    print("SimCSE 编码中...")
    model = SimCSE(MODEL_NAME)
    emb = model.encode(questions, batch_size=64)

    best_k = auto_k_cluster(emb)
    labels = MiniBatchKMeans(best_k, random_state=RANDOM_STATE, batch_size=256).fit_predict(emb)

    # 熵 → 归一化
    counts = np.bincount(labels, minlength=best_k)
    probs = counts / counts.sum()
    H = entropy(probs, base=2)
    uqtd = H / np.log2(len(questions))
    print("各问题所属簇 ID：", labels)
    return uqtd

# ---------- 演示 ----------
if __name__ == "__main__":
    data_path = "data_1202/all_result_1202.xlsx"
    df = pd.read_excel(data_path)
    intention_dict = {}
    for idx, row in df.iterrows():
        # dialogues = ast.literal_eval(row["candidate_conversation_list"])
        # intentions = ast.literal_eval(row["intent_list_sim"])
        dialogues = ast.literal_eval(row["original_dialogue"])
        intentions = ast.literal_eval(row["intent_list_ori"])
        for rank, dia in enumerate(dialogues):
            intention = intentions[rank]
            if intention != "成功转化":
                if intention not in intention_dict.keys():
                    intention_dict[intention] = []
                    intention_dict[intention].append(dia)
                else:
                    if dia not in intention_dict[intention]:
                        intention_dict[intention].append(dia)
    # print(intention_dict)
    sim_list = []
    for key in intention_dict.keys():
        qs = intention_dict[key]
        if len(qs) >= 2:
            score = uqtd_simcse(qs)
            print(f"UQTD = {score:.3f}")      
            sim_list.append(score)
    average_score = 1.0 * sum(sim_list) / len(sim_list)
    # qs = ["工资多少？",
    #       "上班时间多少？",
    #       "工资如何发放？",
    #       "有五险一金吗？",
    #       "工作地点在哪？"]
    # score = uqtd_simcse(qs)
    # print(f"UQTD = {score:.3f}")