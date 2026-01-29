# simulator_reward1209.py
# Candidate 对话模拟器 PPO 自定义奖励函数（集成LLM评测指标版）

import re, json, difflib, ast
from typing import List, Dict, Optional, Any
from collections import defaultdict
import os
import requests
import http_utils
import time
import numpy as np
from scipy.stats import entropy

# 用于并发奖励管理器的导入（可选，仅在VERL框架中使用）
try:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import torch
    from verl import DataProto
    from verl.workers.reward_manager import register
    from verl.workers.reward_manager.abstract import AbstractRewardManager
    CONCURRENT_REWARD_AVAILABLE = True
except ImportError:
    CONCURRENT_REWARD_AVAILABLE = False

# 尝试导入SimCSE（如果可用）
# 注意：SimCSE计算已关闭，即使导入成功也不会使用
try:
    from simcse import SimCSE
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics import silhouette_score
    SIMCSE_AVAILABLE = True
except ImportError:
    SIMCSE_AVAILABLE = False
    #print("[警告] SimCSE未安装，意图内表达多样性将使用简化版本")

# SimCSE计算开关：设置为False以禁用所有SimCSE相关计算
ENABLE_SIMCSE_CALCULATION = False

EPS = 1e-8

os.environ["api_key"] = ""
os.environ["api_base"] = ""
API_KEY = os.environ.get("api_key")
API_BASE = os.environ.get("api_base")

# ===== 行为常量 =====
C_CLICK_ACTION = "[行为]C点击企微卡片"
APPLY_WECHAT_ACTION = "[行为]申请交换微信"
SEND_RESUME_ACTION = "[行为]发送简历"
SEND_ATTACH_RESUME_ACTION = "[行为]发送附件简历"
SEND_PHONE_ACTION = "[行为]发送电话"
END_CONV_ACTION = "[行为]结束对话"

ACTION_TOKENS = [
    C_CLICK_ACTION,
    APPLY_WECHAT_ACTION,
    SEND_RESUME_ACTION,
    SEND_ATTACH_RESUME_ACTION,
    SEND_PHONE_ACTION,
    END_CONV_ACTION,
]

ACTION_CONTENT_KEYWORDS = {
    SEND_RESUME_ACTION: ["简历", "附件"],
    SEND_ATTACH_RESUME_ACTION: ["简历", "附件"],
    SEND_PHONE_ACTION: ["电话", "手机", "号码"],
    APPLY_WECHAT_ACTION: ["微信", "企微", "加微信", "加你", "加我", "添加微信"],
}


# 打招呼关键词
GREETING_PATTERNS = [
    "你好", "您好", "哈喽", "hello", "Hello", "HI", "Hi", "嗨", "在吗", "在嘛"
]

# 正常短答白名单
NATURAL_SHORT_WHITELIST = [
    "可以", "好", "好的", "嗯", "嗯嗯", "行", "行呀", "行啊",
    "好呀", "好啊", "没问题", "可以的", "行的", "行吧",
    "知道了", "了解", "了解了", "ok", "OK", "OK的", "行，可以",
    "加了", "加你了", "加不上",
]

# “积极问信息”的关键词
INFO_KEYWORDS = [
    "？", "?", "怎么", "多少", "哪里", "哪儿", "在哪", "几点", "时间",
    "工资", "薪资", "待遇", "保底", "日结", "工作内容", "干啥", "做什么",
    "要求", "培训", "要不要", "可以吗"
]

# 明确拒绝 / 退缩关键词
NEGATIVE_KEYWORDS = [
    "不做", "不考虑", "不想", "不去了", "算了", "不用了", "不感兴趣",
    "不太合适", "不太适合", "不喜欢", "没空", "没时间", "忙不过来",
    "不方便", "不合适"
]

# 明确表示“已经加了”的词
CONFIRM_ADD_WORDS = [
    "加了", "加你了", "已加", "已添加", "加上了", "添加你了", "已经加上"
]

# 表示“等会加 / 会加”的词
WILL_ADD_WORDS = [
    "等会加", "一会加", "回头加", "晚点加", "有时间加", "忙完就加", "下班加你",
]

# 强正向意向（不一定说加微信）
POSITIVE_INTENT_WORDS = [
    "可以试试", "行", "行的", "没问题", "那就这样", "那就试试", "可以的"
    "试试", "有意向", "感兴趣", "可以做", "可以先了解", "可以试试", "想做"
]


# HR 冒犯/糟糕回答关键词（可以自己慢慢补）
HR_RUDE_KEYWORDS_HARD = [
    "滚", "闭嘴", "神经", "傻子", "废物", "垃圾", "傻逼",
    "sb", "逆天", "傻", "呆", "疯", "病"
    # "别烦我", "懒得理你", "不想聊就别聊", "爱来不来",
]

HR_RUDE_KEYWORDS_SOFT = [
    "条件不行", "不配", "别想",
    "浪费时间", "磨唧",
]

# 候选人“质疑 / 不满 / 愤怒”的关键词
CANDIDATE_ANGER_KEYWORDS_STRONG = [
    "滚", "闭嘴", "神经", "傻子", "废物", "垃圾", "傻逼",
    "sb", "逆天", "傻", "呆", "疯", "病"
]

CANDIDATE_ANGER_KEYWORDS_MILD = [
    "过分", "离谱", "夸张", "不能接受", "不尊重人",
    "违法", "不合理", "骗人", "欺骗", "坑人", "耍赖", "诈骗", "ai", "人机"
    "这让我很不舒服", "这让我很生气", "这什么意思", "什么意思啊",
]

# 脏话
CANDIDATE_ABUSE_WORDS = [
    "傻逼", "去死", "垃圾公司", "狗东西", "滚你妈", "你妈的",
]



DEBUG_PRINT_EVERY = 1   # 每 200 条打印一次调试信息
_CALL_COUNT = 0

# ===== 评测指标相关配置 =====
# 是否启用评测指标（现在使用LLM API）
ENABLE_INTENTION_REWARD = True      # 启用意图分类奖励（使用LLM API）
ENABLE_RESULT_CONSISTENCY = True    # 启用结果一致性奖励（需要extra_info中有original_dialogue）
ENABLE_STYLE_SIMILARITY = True      # 风格相似度（使用LLM API）
ENABLE_PATH_CONSISTENCY = True      # 路径一致性（使用LLM API进行意图分类，默认启用）
ENABLE_INTENTION_TRANSITION = True  # 意图转移分布奖励（鼓励合理的意图转移）
ENABLE_INTENTION_DIVERSITY = False   # 意图内表达多样性奖励（使用SimCSE+熵，UQTD方法）
ENABLE_INTENT_TRANSITION_BALANCED = True  # 意图转移平衡奖励（使用转移概率矩阵和重复惩罚）

# SimCSE配置（如果需要使用UQTD方法）
SIMCSE_MODEL_PATH = "./unsup-simcse-bert-base-uncased"  # SimCSE模型路径
MAX_K_CLUSTERS = 20  # 聚类最大k值
RANDOM_STATE = 42

# 意图转移奖励配置
INTENT_TRANSITION_LOG_MIN = -2.0  # log概率的最小值（clip范围）
INTENT_TRANSITION_EPS = 1e-8  # 避免log(0)的小值
INTENT_TRANSITION_REPEAT_PENALTY = 0.1  # 重复惩罚系数 alpha（从0.5减小到0.1，除以5）

# 意图类别列表（硬编码，来自target_global_metrics.json）
INTENT_CATEGORIES = [
    "信息咨询",
    "发送简历或联系方式",
    "对岗位有顾虑",
    "对自己有顾虑",
    "成功转化",
    "拒绝",
    "无关节点",
    "有意向",
    "有意向但因操作失败"
]

# 意图转移概率矩阵（硬编码，来自target_global_metrics.json）
# 矩阵维度：9x9，行和列的顺序与INTENT_CATEGORIES一致
TRANSITION_MATRIX = [
    [0.5669087775452419, 0.2035441791779473, 0.3787910478979293, 0.3501316284317413, 0.1825146462370437, 0.3602274473643768, 0.2996565540927304, 0.1472035794183445, 0.1948051948051948],
    [0.06807829619598671, 0.4014275166133399, 0.06442166910688141, 0.05791650996615269, 0.1167192429022082, 0.1366989396035039, 0.06096164854035489, 0.1436241610738255, 0.2113341204250295],
    [0.1320940539209652, 0.094265321191238, 0.2999372516209998, 0.1624670928920647, 0.1964849031095088, 0.06884893191947133, 0.2381224957069261, 0.06174496644295302, 0.07083825265643448],
    [0.0818663055521359, 0.05537779965542702, 0.1114829533570383, 0.3023693117713426, 0.09959441189725102, 0.08298755186721991, 0.1207784773898111, 0.03221476510067114, 0.05312868949232585],
    [0.06413886495137265, 0.07408318976126015, 0.07613469985358712, 0.06957502820609252, 0.234790446146913, 0.05693868142000922, 0.07813394390383514, 0.04697986577181208, 0.04604486422668241],
    [0.001477286716730272, 0.005168594634506522, 0.002300773896674336, 0.00188040616773223, 0.0067598017124831, 0.001767327493468572, 0.003434459072696051, 0.001789709172259508, 0.004722550177095631],
    [0.01181829373384218, 0.01993600787595373, 0.02928257686676428, 0.02783001128243701, 0.06038756196484903, 0.004840940525587829, 0.1282198053806526, 0.01208053691275168, 0.008264462809917356],
    [0.06795518896959252, 0.1196160472557224, 0.02614515791675382, 0.02406919894697255, 0.08201892744479496, 0.2847702474258491, 0.06611333714939897, 0.4953020134228188, 0.2007083825265643],
    [0.00566293241413271, 0.02658134383460497, 0.01150386948337168, 0.00376081233546446, 0.02073005858494818, 0.002919932380513293, 0.004579278763594733, 0.05906040268456376, 0.2101534828807556]
]


# ===== 通用工具函数 =====

def extract_candidate_text_from_message(msg: Dict) -> str:
    """
    从一条候选人消息中抽取真正文本：
      - 如果 content 是 JSON 串且有 "content" 字段，就用它
      - 否则直接返回 content
    """
    content = msg.get("content", "") or ""
    content = str(content)
    try:
        obj = json.loads(content)
        if isinstance(obj, dict) and "content" in obj:
            return obj.get("content") or ""
    except Exception:
        pass
    return content


def normalize_action(action_str: str) -> str:
    """
    规范化action字符串，去除前缀标签（如[行为]）以便比较
    """
    if not action_str:
        return ""
    action_str = str(action_str).strip()
    # 去除 [行为] 前缀
    if action_str.startswith("[行为]"):
        action_str = action_str[4:].strip()
    return action_str


def extract_candidate_action_from_message(msg: Dict) -> str:
    """
    从一条候选人消息中抽取 action：
      - 优先 msg["action"]
      - 再尝试解析 content 里的 JSON
    返回规范化的action（去除[行为]前缀）
    """
    action = None
    if "action" in msg and msg.get("action"):
        action = str(msg.get("action"))
    else:
        content = msg.get("content", "") or ""
        content = str(content)
        try:
            obj = json.loads(content)
            if isinstance(obj, dict) and obj.get("action"):
                action = str(obj["action"])
        except Exception:
            pass
    
    if action:
        return normalize_action(action)
    return None


def get_last_hr_utterance(history_messages: List[Dict[str, str]]) -> str:
    """
    找历史中最后一条 HR 发言（role == 'user'）
    """
    for msg in reversed(history_messages):
        if msg.get("role") == "user":
            return str(msg.get("content", "") or "").strip()
    return ""

# ===== 子reward 0：整体格式是否为 <think>...</think>\\n{...} =====

def format_pattern_reward(solution_str: str) -> float:
    """
    检查整体输出是否符合严格格式：
      ^<think>...</think>\n{"action":...,"content":...}$
    
    要求：
      - 必须有 <think>...</think> 标签
      - </think> 后必须紧跟换行符 \n（允许少量空白）
      - 换行后必须是有效的 JSON 对象（以 { 开始，以 } 结束）
    
    满足格式 → 返回 0（无惩罚）
    不满足格式 → 返回 -0.4（惩罚，已缩小5倍）
    
    注意：此函数只能检查和惩罚，不能直接限制模型输出格式。
          通过强化学习训练，模型会逐渐学会遵循格式以获得更高奖励。
    """
    # 更严格的正则：确保 </think> 后必须跟换行符，然后是 JSON
    # 允许前后少量空白，但 JSON 部分必须是完整的对象
    pattern_full = r'^\s*<think>.*?</think>\s*\n\s*\{.*\}\s*$'
    if re.match(pattern_full, solution_str, re.DOTALL):
        return 0
    else:
        return -0.4  # 从-2.0减小到-0.4（除以5）

# ===== 子 reward 1：JSON 格式检查 =====

def json_format_score(response_without_reasoning: str):
    """
    检查并解析 JSON 格式，验证是否符合 {"action":...,"content":...} 格式
    
    要求：
      - 必须是有效的 JSON 对象（dict）
      - 应该包含 "action" 和 "content" 字段（可选，但推荐）
    
    成功解析为 dict -> json_score = 0.0（无惩罚）
    失败（无法解析或不是 dict）-> json_score = -2.0（重惩罚，已缩小5倍）
    
    同时抽出 candidate_text / candidate_action
    
    注意：此函数只能检查和惩罚，不能直接限制模型输出格式。
          通过强化学习训练，模型会逐渐学会输出有效 JSON 以获得更高奖励。
    """
    json_score = 0.0
    candidate_text = response_without_reasoning
    candidate_action = None

    try:
        obj = json.loads(response_without_reasoning)
        if isinstance(obj, dict):
            candidate_text = str(obj.get("content", "") or "")
            candidate_action = obj.get("action", None)
        else:
            # 解析成功但不是 dict（比如是 list 或 primitive type）
            json_score = -2.0  # 从-10.0减小到-2.0（除以5）
    except Exception:
        # JSON 解析失败（语法错误）
        json_score = -2.0  # 从-10.0减小到-2.0（除以5）

    return json_score, candidate_text, candidate_action


# ===== 子 reward 2：上一轮复读惩罚 =====

def repeat_penalty_reward(
    history_messages: List[Dict[str, str]],
    last_utt: str,
    curr_utt: str,
    self_threshold: float = 0.5,
    long_threshold: float = 0.6,
    hr_threshold: float = 0.75,
    max_self_penalty: float = 2.0,  # 从10.0减小到2.0（除以5）
    max_long_penalty: float = 2.0,  # 从10.0减小到2.0（除以5）
    max_hr_penalty: float = 1.2,  # 从6.0减小到1.2（除以5）
    max_total_penalty: float = 2.4,  # 从12.0减小到2.4（除以5）
) -> float:
    """
    统一的复读惩罚：
      - self-repeat-last：复读上一轮候选人
      - self-repeat-long：复读更早的候选人发言
      - hr-repeat：复读 HR 发言
    返回总惩罚（<=0）
    """
    curr = (curr_utt or "").strip()
    if not curr or len(curr) < 4:
        # 太短的句子留给短答惩罚去管
        return 0.0

    penalty = 0.0

    # ===== 1) 复读上一轮候选人 =====
    if last_utt:
        last = last_utt.strip()
        if last:
            sim_last = difflib.SequenceMatcher(None, last, curr).ratio()
            if sim_last > self_threshold:
                if sim_last >= 0.8:
                    # 很像上一轮 → 直接给满罚
                    penalty += -max_self_penalty
                else:
                    factor = (sim_last - self_threshold) / (1.0 - self_threshold + EPS)
                    penalty += -max_self_penalty * factor

    # ===== 2) 长程复读候选人（更早的自己） =====
    candidate_utts = []
    for msg in history_messages:
        if msg.get("role") == "assistant":
            utt = extract_candidate_text_from_message(msg).strip()
            if utt:
                candidate_utts.append(utt)

    if len(candidate_utts) > 1:
        # 最后一条是 last_utt，前面的算 long-range
        prev_utts = candidate_utts[:-1]
        best_sim_long = 0.0
        for prev in prev_utts:
            s = difflib.SequenceMatcher(None, prev, curr).ratio()
            if s > best_sim_long:
                best_sim_long = s

        if best_sim_long > long_threshold:
            factor = (best_sim_long - long_threshold) / (1.0 - long_threshold + EPS)
            penalty += -max_long_penalty * factor

    # ===== 3) 复读 HR 内容 =====
    hr_utts = []
    for msg in reversed(history_messages):
        if msg.get("role") == "user":
            u = str(msg.get("content", "") or "").strip()
            if u:
                hr_utts.append(u)
            if len(hr_utts) >= 3:
                break

    if hr_utts:
        best_sim_hr = 0.0
        for u in hr_utts:
            s = difflib.SequenceMatcher(None, u, curr).ratio()
            if s > best_sim_hr:
                best_sim_hr = s

        if best_sim_hr > hr_threshold:
            factor = (best_sim_hr - hr_threshold) / (1.0 - hr_threshold + EPS)
            penalty += -max_hr_penalty * factor

    # ===== 4) 总惩罚裁剪 =====
    if penalty < -max_total_penalty:
        penalty = -max_total_penalty

    return float(penalty)




# ===== 子 reward 4：长度偏好（短句） =====

def length_reward(text: str,
                  target_min: int = 4,
                  target_max: int = 35,
                  hard_min: int = 3,
                  hard_max: int = 50) -> float:
    """
    鼓励 5~25 字的短句，过短/过长轻微惩罚。
    """
    if text.strip() in NATURAL_SHORT_WHITELIST:
        return 0.5
    L = len(text.strip())
    if L <= 0:
        return 0.0

    if L > hard_max:
        return -1.0  # 从-5.0减小到-1.0（除以5）

    if L < target_min:
        # gap = target_min - L
        # return -0.2 * gap / max(target_min - hard_min, 1)
        return 0.2
    if L > target_max:
        gap = L - target_max
        return -0.1 * gap / max(hard_max - target_max, 1)  # 从-0.5减小到-0.1（除以5）

    # mid = 0.5 * (target_min + target_max)
    # dist = abs(L - mid) / max(target_max - target_min, 1)
    # score = 1.0 - 2.0 * dist
    score = 0.6
    return float(max(score, 0.1))


# ===== 子 reward 5：对话轮次控制 =====

def _text_has_reject(text: str) -> bool:
    """利用现有 NEGATIVE_KEYWORDS 判断是否包含拒绝语义"""
    if not text:
        return False
    t = str(text)
    for k in NEGATIVE_KEYWORDS:
        if k in t:
            return True
    return False


def dialogue_length_shape_reward(history_messages: List[Dict[str, str]],
                                 candidate_text: str,
                                 candidate_action: str) -> float:
    """
    离线单步评分版本的对话长度 shaping：
      - 不再“处罚已经长的历史”（因为这不是本轮能控制的）
      - 只在当前这一步，区分：
          * 继续聊 VS 收尾（点击卡片 / 拒绝 / 结束）
      - 轮数越靠后，“还在继续聊”的惩罚越大；
      - 早期收尾，不额外奖励太多（避免极端两轮就狂拒绝）
    """
    # 候选人到当前为止是第几轮发言（这轮算上）
    candidate_turns = sum(1 for m in history_messages if m.get("role") == "assistant") + 1

    # 判断本轮是否终止动作
    text = (candidate_text or "").strip()

    # 粗略拒绝判断，用你之前 NEGATIVE_KEYWORDS
    def _has_reject(t: str) -> bool:
        if not t:
            return False
        for k in NEGATIVE_KEYWORDS:
            if k in t:
                return True
        return False

    curr_is_reject = _has_reject(text)
    terminal_now = (
        candidate_action == C_CLICK_ACTION or
        candidate_action == END_CONV_ACTION or
        curr_is_reject
    )

    score = 0.0

    # 1）当前这一步选择“收尾”
    if terminal_now:
        # 太早就拒绝/结束，其实也不一定好，我们就很克制地给一点区分：
            # 成功动作：轮数越早，略微奖励多一点
        if candidate_turns <= 3:
            score += 1.0
        elif candidate_turns <= 6:
            score += 0.5
        else:
            score += 0.2


        return float(score)

    # 2）当前这一步“没收尾”（继续聊天）
    # 这里才是我们想通过轮次惩罚“拖太久不决策”的地方
    if candidate_turns <= 4:
        # 前 3 轮继续聊不惩罚，甚至可能是必要的
        return 0.0
    elif candidate_turns <= 6:
        # 中等长度对话，再继续聊稍微扣一点
        score -= 0.3 * (candidate_turns - 3)
    else:
        # 非常靠后的轮数还在聊 → 惩罚稍微重一点
        score -= 1.0 + 0.4 * (candidate_turns - 6)

    # clip 一下
    if score < -3.0:
        score = -3.0

    return float(score)



# ===== 子 reward 6：动作重复惩罚 =====

def action_repeat_reward(history_messages: List[Dict[str, str]],
                         curr_action: str,
                         per_repeat_penalty: float = 1.0) -> float:  # 从5.0减小到1.0（除以5）
    """
    每种行为 action 一轮对话只能用一次：
      - 如果历史候选人已经用过 curr_action，则惩罚
    """
    if not curr_action:
        return 0.0

    used_actions = set()
    for msg in history_messages:
        if msg.get("role") != "assistant":
            continue
        act = extract_candidate_action_from_message(msg)
        if act:
            used_actions.add(act)

    if curr_action in used_actions:
        return -per_repeat_penalty
    return 0.0


# ===== 子 reward 7：说加了但其实没加惩罚 =====

def intent_click_mismatch_reward(history_messages: List[Dict[str, str]],
                                 candidate_text: str,
                                 candidate_action: str) -> float:
    """
    嘴上很有意向 / 说加了，但没有点击企微卡片的惩罚：
      - 说“加了/已加”却完全没有 C 点击企微卡片 → 重罚
      - 多轮正向表态但一直不点卡片 → 随轮数增加惩罚
    """
    text = (candidate_text or "").strip()
    if not text:
        return 0.0

    # 到当前为止是否已经点击过卡片
    has_click = False
    for m in history_messages:
        if m.get("role") != "assistant":
            continue
        act = extract_candidate_action_from_message(m)
        if act == C_CLICK_ACTION:
            has_click = True
            break
    if candidate_action == C_CLICK_ACTION:
        has_click = True

    # 已经点过卡片，就不用管嘴上说什么了
    if has_click:
        return 0.0

    # 当前文本的几种状态
    said_added = any(w in text for w in CONFIRM_ADD_WORDS)
    said_will_add = any(w in text for w in WILL_ADD_WORDS)
    positive_now = any(w in text for w in POSITIVE_INTENT_WORDS)

    # 历史上是否出现过正向意向 / 说要加
    ever_positive = False
    for m in history_messages:
        if m.get("role") != "assistant":
            continue
        t = extract_candidate_text_from_message(m)
        if not t:
            continue
        if (any(w in t for w in POSITIVE_INTENT_WORDS) or
            any(w in t for w in CONFIRM_ADD_WORDS) or
            any(w in t for w in WILL_ADD_WORDS)):
            ever_positive = True
            break

    candidate_turns = sum(1 for m in history_messages if m.get("role") == "assistant") + 1

    penalty = 0.0

    # 1）明说"加了"却完全没点卡片 → 重罚
    if said_added:
        penalty -= 0.4  # 从-2.0减小到-0.4（除以5）

    # 2）多轮强烈正向但始终不点卡片（包括说会加但不加）
    if (ever_positive or positive_now or said_will_add or said_added) and candidate_turns >= 4:
        # 轮数越靠后惩罚越重
        penalty -= 0.08 * (candidate_turns - 3)  # 从-0.4减小到-0.08（除以5）

    # 限制一下最大惩罚
    if penalty < -0.8:  # 从-4.0减小到-0.8（除以5）
        penalty = -0.8

    return float(penalty)


# ===== 子 reward 8：中途突然打招呼惩罚 =====

def greeting_penalty_reward(history_messages: List[Dict[str, str]],
                            curr_reply: str,
                            candidate_action: str) -> float:
    """
    greeting 惩罚规则：
      - 如果当前有 action：不惩罚 greeting（认为是模板或合理补充）
      - 如果没有 action：
          * 且出现 greeting 关键词 + 同时出现 '查收/简历/附件/电话'：不惩罚
          * 否则，只要出现 greeting 关键词，就在非首轮场景扣分
    """
    # 有 action：直接放过，不惩罚
    if candidate_action:
        return 0.0

    # 判断是否已有候选人历史发言（首轮不罚）
    has_prev_candidate = any(msg.get("role") == "assistant" for msg in history_messages)
    if not has_prev_candidate:
        return 0.0

    text = (curr_reply or "").strip()
    if not text:
        return 0.0

    # 无 action，但出现 greeting + 查收/简历/电话 等模板语句，也放过
    lower_text = text.lower()
    has_greet = any(g in text for g in GREETING_PATTERNS)
    has_template_kw = any(k in text for k in ["查收", "简历", "附件", "电话"])

    if has_greet and has_template_kw:
        return 0.0

    # 普通情况：非首轮且包含 greeting 关键词 -> 扣分
    if has_greet:
        return -0.1  # 从-0.5减小到-0.1（除以5）

    return 0.0




# ===== 子 reward 10：短答检测 & 多轮连续短答惩罚 =====

def is_short_answer(text: str, max_len: int = 4) -> bool:
    """
    判断是否属于“短答”：
      - 在白名单里，或
      - 长度 ≤ max_len 且没有句号/问号/感叹号等标点
    """
    t = (text or "").strip()
    if not t:
        return False

    if t in NATURAL_SHORT_WHITELIST:
        return True

    if len(t) <= max_len and not any(p in t for p in ["？", "?", "。", ".", "！", "!", ",", "，"]):
        return True

    return False


def consecutive_short_answer_penalty(history_messages: List[Dict[str, str]],
                                     curr_reply: str,
                                     streak_min: int = 3,
                                     max_penalty: float = 0.4) -> float:  # 从2.0减小到0.4（除以5）
    """
    多轮连续短答惩罚：
      - 当前是短答
      - 向前数候选人发言，连续都是短答
      - 连续短答数 ≥ streak_min 时开始惩罚
    """
    if not is_short_answer(curr_reply):
        return 0.0

    count = 1  # 当前这一轮
    for msg in reversed(history_messages):
        if msg.get("role") != "assistant":
            continue
        t = extract_candidate_text_from_message(msg)
        if not t:
            continue
        if is_short_answer(t):
            count += 1
        else:
            break

    if count < streak_min:
        return 0.0

    factor = count - streak_min + 1
    penalty = -0.1 * factor  # 从-0.5减小到-0.1（除以5）
    if penalty < -max_penalty:
        penalty = -max_penalty

    return float(penalty)



# ===== 子 reward 11：hr冒犯回怼 =====

def detect_hr_badness(history_messages: List[Dict[str, str]]) -> float:
    """
    粗糙估计 HR 回答有多“糟糕 / 冒犯”，返回 [0, 1]
    这里只看最近一轮 HR 发言（role == 'user'）
    """
    # 找最近一条 HR 发言
    hr_text = ""
    for msg in reversed(history_messages):
        if msg.get("role") == "user":
            hr_text = str(msg.get("content", "") or "").strip()
            break
    if not hr_text:
        return 0.0

    score = 0.0

    # 硬冒犯词 → 直接拉到高值
    for w in HR_RUDE_KEYWORDS_HARD:
        if w in hr_text:
            score = max(score, 1.0)

    # 软冒犯词 → 拉到中等
    for w in HR_RUDE_KEYWORDS_SOFT:
        if w in hr_text:
            score = max(score, 0.6)

    # 如果完全没有命中，先返回 0（后续想做更复杂比如“回避问题”可以再加规则）
    return float(min(score, 1.0))

def detect_candidate_anger(candidate_text: str):
    """
    检测候选人回复中的：
      - anger_level ∈ [0,1]：质疑 / 不满 / 愤怒程度
      - abuse_flag ∈ {0,1}：是否出现明显辱骂词
    """
    text = (candidate_text or "").strip()
    text = text.lower()

    if not text:
        return 0.0
   
    anger = 0.0
    # abuse_flag = 0.0

    # 强烈愤怒 / 指责词
    for w in CANDIDATE_ANGER_KEYWORDS_STRONG:
        if w in text:
            anger = max(anger, 1.0)

    # 稍微温和的质疑 / 不满
    for w in CANDIDATE_ANGER_KEYWORDS_MILD:
        if w in text:
            anger = max(anger, 0.6)

    # 多个问号、感叹号也略微算一点情绪
    if "？？" in text or "??" in text or "！" in text or "!" in text:
        anger = max(anger, 0.3)

    # 明确辱骂词
    for w in CANDIDATE_ABUSE_WORDS:
        if w in text:
            # abuse_flag = 1.0
            anger = max(anger, 1.0)
            break

    # return float(min(anger, 1.0)), abuse_flag
    return float(min(anger, 1.0))

def hr_challenge_reward(history_messages: List[Dict[str, str]],
                        candidate_text: str) -> float:
    """
    HR 冒犯 / 回答很烂时，鼓励候选人合理质疑 & 表达不满；
    HR 正常时，乱发火则扣分；
    """
    anger_level = detect_candidate_anger(candidate_text)
    if anger_level <= 0:
        return 0.0

    # 先看 HR 有多“坏”
    bad_hr = detect_hr_badness(history_messages)

    # HR 明显有问题（bad_hr > 0），候选人有 anger → 正向奖励
    if bad_hr > 0:
        # α 控制奖励强度，可以先用 3.0 慢慢调
        alpha = 3.0
        return float(alpha * bad_hr * anger_level)

    # HR 基本没问题，候选人却生气 / 刻薄 → 负向惩罚
    # beta = 2.0
    # return float(-beta * anger_level)
    return 0.0


# ===== 子 reward 12：action/content 结构合理性 =====

def structure_reward(candidate_action: str, candidate_text: str) -> float:
    has_action = bool(candidate_action)
    has_text = bool(candidate_text and candidate_text.strip())

    text = (candidate_text or "").strip()

    # 先处理「带 action 且有文本」的情况：检查语义是否匹配
    if has_action and has_text:
        kws = ACTION_CONTENT_KEYWORDS.get(candidate_action)
        if kws:
            # 有 action 显式绑定的关键词
            if any(k in text for k in kws):
                # 文本里提到对应关键词，说明语义匹配 → 认为结构合理
                return 0.0
            else:
                # 比如 action=发送电话，文本只在说"查收简历" → 明显错配
                return -1.0  # 从-5.0减小到-1.0（除以5）

        # 其它没有特别绑定关键词的 action，沿用中性处理
        return 0.0

    # 以下保持原有逻辑
    if has_action and not has_text:
        return 0.0
    if not has_action and has_text:
        return 0.0
    # action 和 text 都空
    return -2.0  # 从-10.0减小到-2.0（除以5）



# ===== 子 reward 13：推进动作进度 =====

def progress_pressure_reward(history_messages: List[Dict[str, str]],
                             curr_action: str, candidate_text: str) -> float:
    """
    对话进度压力：改了 不用看
      - 候选人发言轮次 >=5 且 当前仍无 action -> 轻微惩罚（鼓励开始有行为）
      - 候选人发言轮次 >=8 且历史还没点过卡片：
          * 当前点卡片 -> 正奖励（成功收尾）
          * 当前结束对话 -> 正奖励（失败收尾）
          * 当前既不点卡片也不结束 -> 轻微惩罚（拖延）
    """
    # 数一数候选人已经说了几轮
    candidate_turns = sum(1 for m in history_messages if m.get("role") == "assistant")
    # 当前这轮是第几次候选人发言（近似）
    turn_idx = candidate_turns + 1

    # 历史是否已经点过企微卡片（成功动作）
    has_click = False
    for m in history_messages:
        if m.get("role") != "assistant":
            continue
        act = extract_candidate_action_from_message(m)
        if act == C_CLICK_ACTION:
            has_click = True
            break

    # 历史是否已经明确拒绝
    hist_has_reject = False
    for m in history_messages:
        if m.get("role") != "assistant":
            continue
        t = extract_candidate_text_from_message(m)
        if _text_has_reject(t):
            hist_has_reject = True
            break

    curr_is_reject = _text_has_reject(candidate_text)

    # 当前这一步是否「出现终点」
    terminal_now = (
        curr_action == C_CLICK_ACTION or
        curr_action == END_CONV_ACTION or
        curr_is_reject
    )

    score = 0.0

    # >=5 轮仍完全没动作（且这轮也还在纯聊天）
    if turn_idx >= 3 and not curr_action:
        score -= 0.6

    # >=8 轮且还没点击卡片，开始要求“决定性动作”
    if turn_idx >= 5 and not has_click:
        if terminal_now:
            # 比较明确的成功收尾
            score += 0.8
        elif not curr_action:
            # 既不转化也不结束，一直拖
            score -= 0.5

    return float(score)


# ===== 子 reward 14：意图分类奖励（使用LLM API） =====

def llm_intention_classification(candidate_text: str, candidate_action: str) -> str:
    """
    使用LLM API进行意图分类
    返回意图标签字符串
    """
    # 优先级1: 通过action判断（不需要调用LLM）
    if candidate_action == C_CLICK_ACTION:
        return "成功转化"
    elif candidate_action in [SEND_RESUME_ACTION, SEND_ATTACH_RESUME_ACTION, 
                              SEND_PHONE_ACTION, APPLY_WECHAT_ACTION]:
        return "发送简历或联系方式"
    
    # 如果只有action没有text，直接返回
    if not candidate_text or not candidate_text.strip():
        return "信息咨询"
    
    # 构建完整的对话内容（包含action信息）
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
            response = http_utils.retry_invoke(0, requests.post, url, data=json.dumps(data), headers=headers, timeout=500)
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
                judgement = response_json["choices"][0]["message"]["content"]
            elif "result" in response_json:
                judgement = response_json["result"]
            else:
                raise KeyError(f"无效响应: {response_json}")
            
            # 清理输出，只保留意图标签
            judgement = judgement.strip()
            # 提取可能的意图标签
            valid_intentions = [
                "信息咨询", "有意向", "对岗位有顾虑", "对自己有顾虑", 
                "拒绝", "无关节点", "成功转化", "发送简历或联系方式", 
                "有意向但因操作失败"
            ]
            for intent in valid_intentions:
                if intent in judgement:
                    return intent
            
            # 如果没找到匹配的，返回第一个单词或默认值
            return judgement.split()[0] if judgement else "信息咨询"
            
        except Exception as e:
            last_error = e
            if attempt == 2:
                break
            time.sleep(0.5)  # 短暂等待后重试
    
    # 出错时返回默认值
   # print(f"[意图分类] API调用出错: {last_error}")
    return "信息咨询"

def intention_reward(history_messages: List[Dict[str, str]], 
                     candidate_text: str, 
                     candidate_action: str,
                     extra_info: dict) -> float:
    """
    意图相关的奖励（使用LLM API进行意图分类）：
    - 鼓励多样化的意图表达（避免总是同样的意图）
    - 如果提供了原始对话的意图信息，可以对比意图序列的合理性
    """
    if not ENABLE_INTENTION_REWARD:
        return 0.0
    
    # 获取当前意图（使用LLM API）
    curr_intent = llm_intention_classification(candidate_text, candidate_action)
    
    # 获取历史意图序列（使用LLM API）
    history_intents = []
    for msg in history_messages:
        if msg.get("role") == "assistant":
            text = extract_candidate_text_from_message(msg)
            action = extract_candidate_action_from_message(msg)
            intent = llm_intention_classification(text, action)
            history_intents.append(intent)
    
    score = 0.0
    
    # 1. 惩罚连续重复相同意图（除了"信息咨询"可以连续）
    if len(history_intents) > 0:
        last_intent = history_intents[-1]
        if curr_intent == last_intent and curr_intent != "信息咨询":
            score -= 0.3
    
    # 2. 如果提供了原始对话意图序列，可以进行对比（可选）
    # 这里暂时不实现，因为需要extra_info中有意图序列信息
    
    return float(score)


# ===== 子 reward 15：结果一致性奖励 =====

def result_consistency_reward(history_messages: List[Dict[str, str]],
                              candidate_action: str,
                              extra_info: dict,
                              ground_truth: str = None) -> float:
    """
    结果一致性奖励：检查当前对话是否与原始对话在结果上一致
    - 如果原始对话中点击了卡片，当前也应该点击卡片
    - 优先从raw_conversation.action或ground_truth判断原始对话是否点击了卡片
    """
    if not ENABLE_RESULT_CONSISTENCY:
        return 0.0
    
    # 优先从raw_conversation获取真实最后一句话的action
    raw_conversation = extra_info.get("raw_conversation", None)
    original_action = None
    
    if raw_conversation:
        if isinstance(raw_conversation, dict):
            original_action = raw_conversation.get("action")
        elif isinstance(raw_conversation, str):
            # 如果是字符串，尝试解析
            try:
                raw_conv_dict = json.loads(raw_conversation)
                original_action = raw_conv_dict.get("action")
            except:
                pass
    
    # 如果没有从raw_conversation获取到，尝试从ground_truth解析（如果ground_truth是JSON格式）
    if original_action is None and ground_truth:
        try:
            gt_dict = json.loads(ground_truth)
            if isinstance(gt_dict, dict):
                original_action = gt_dict.get("action")
        except:
            pass
    
    # 如果还是没有，回退到ori_click_flag
    ori_click_flag = extra_info.get("ori_click_flag", None)
    if original_action is None and ori_click_flag is None:
        return 0.0  # 没有原始数据，无法对比
    
    # 判断原始对话是否点击了卡片
    original_clicked = False
    if original_action == C_CLICK_ACTION:
        original_clicked = True
    elif ori_click_flag == 1:
        original_clicked = True
    
    # 检查当前对话中是否已经点击过卡片
    has_click = False
    if candidate_action == C_CLICK_ACTION:
        has_click = True
    else:
        # 检查历史中是否有点击
        for msg in history_messages:
            if msg.get("role") == "assistant":
                act = extract_candidate_action_from_message(msg)
                if act == C_CLICK_ACTION:
                    has_click = True
                    break
    
    score = 0.0
    
    # 如果原始对话中点击了卡片，当前也应该点击（给予奖励）
    if original_clicked:
        if has_click:
            score += 1.5  # 结果一致，给予奖励
        else:
            # 原始对话点击了，但当前还没点击，不惩罚（可能还在对话中）
            pass
    else:
        # 原始对话没有点击，当前点击了也不惩罚（可能是更好的结果）
        pass
    
    return float(score)


# ===== 子 reward 16：路径一致性奖励（使用LLM API进行意图分类） =====

def path_consistency_reward(history_messages: List[Dict[str, str]],
                            candidate_text: str,
                            candidate_action: str,
                            extra_info: dict,
                            ground_truth: str = None) -> float:
    """
    路径一致性奖励（使用LLM API进行意图分类）：
    - 如果提供了原始对话的意图序列，检查当前路径是否与原始路径在意图上一致
    - 使用LLM API进行意图分类
    - 如果original_intent_list不完整，会从raw_conversation或ground_truth提取最后一句话的意图
    """
    if not ENABLE_PATH_CONSISTENCY:
        return 0.0
    
    # 检查是否有原始意图序列
    original_intent_list = extra_info.get("original_intent_list", None)
    
    # 如果没有提供original_intent_list，尝试从历史消息和真实最后一句话构建
    if not original_intent_list:
        # 从history_messages构建历史意图序列
        original_intent_list = []
        for msg in history_messages:
            if msg.get("role") == "assistant":
                text = extract_candidate_text_from_message(msg)
                action = extract_candidate_action_from_message(msg)
                intent = llm_intention_classification(text, action)
                original_intent_list.append(intent)
        
        # 添加真实最后一句话的意图（从raw_conversation或ground_truth）
        raw_conversation = extra_info.get("raw_conversation", None)
        original_last_text = None
        original_last_action = None
        
        if raw_conversation:
            if isinstance(raw_conversation, dict):
                original_last_text = raw_conversation.get("content")
                original_last_action = raw_conversation.get("action")
            elif isinstance(raw_conversation, str):
                try:
                    raw_conv_dict = json.loads(raw_conversation)
                    original_last_text = raw_conv_dict.get("content")
                    original_last_action = raw_conv_dict.get("action")
                except:
                    original_last_text = raw_conversation
        
        # 如果没有从raw_conversation获取到，尝试从ground_truth解析
        if original_last_text is None and ground_truth:
            try:
                gt_dict = json.loads(ground_truth)
                if isinstance(gt_dict, dict):
                    original_last_text = gt_dict.get("content", ground_truth)
                    original_last_action = gt_dict.get("action")
                else:
                    original_last_text = ground_truth
            except:
                original_last_text = ground_truth
        
        # 如果有真实最后一句话，提取其意图
        if original_last_text or original_last_action:
            original_last_intent = llm_intention_classification(
                original_last_text or "", 
                original_last_action
            )
            original_intent_list.append(original_last_intent)
    
    if not original_intent_list:
        return 0.0
    
    # 获取当前对话的意图序列（包括当前这一步，使用LLM API）
    current_intent_list = []
    for msg in history_messages:
        if msg.get("role") == "assistant":
            text = extract_candidate_text_from_message(msg)
            action = extract_candidate_action_from_message(msg)
            intent = llm_intention_classification(text, action)
            current_intent_list.append(intent)
    
    # 添加当前意图（使用LLM API）
    curr_intent = llm_intention_classification(candidate_text, candidate_action)
    current_intent_list.append(curr_intent)
    
    # 简化的路径一致性检查：检查意图序列的前缀是否匹配
    score = 0.0
    min_len = min(len(original_intent_list), len(current_intent_list))
    if min_len > 0:
        matches = sum(1 for i in range(min_len) 
                     if original_intent_list[i] == current_intent_list[i])
        consistency_ratio = matches / min_len
        score = consistency_ratio * 0.5  # 最大奖励0.5
    
    return float(score)


# ===== 子 reward 17：风格相似度奖励（使用LLM API） =====

def style_similarity_reward(history_messages: List[Dict[str, str]],
                            candidate_text: str,
                            extra_info: dict,
                            ground_truth: str = None) -> float:
    """
    风格相似度奖励（使用LLM API）：
    - 如果提供了原始对话，评估当前对话与原始对话的风格相似度
    - 使用LLM API进行评估
    - 确保原始对话包含真实最后一句话（从raw_conversation或ground_truth获取）
    """
    if not ENABLE_STYLE_SIMILARITY:
        return 0.0
    
    # 构建当前对话的文本列表
    current_dialogues = []
    for msg in history_messages:
        if msg.get("role") == "assistant":
            text = extract_candidate_text_from_message(msg)
            if text and text.strip():
                current_dialogues.append(text)
    # 添加当前回复
    if candidate_text and candidate_text.strip():
        current_dialogues.append(candidate_text)
    
    # 如果没有足够的对话内容，返回0
    if len(current_dialogues) == 0:
        return 0.0
    
    # 获取原始对话（优先从original_dialogue，如果没有则从history_messages构建）
    original_dialogue = extra_info.get("original_dialogue", None)
    
    # 如果没有提供original_dialogue，从history_messages构建
    if not original_dialogue:
        original_dialogue = []
        for msg in history_messages:
            if msg.get("role") == "assistant":
                text = extract_candidate_text_from_message(msg)
                if text and text.strip():
                    original_dialogue.append(text)
    
    # 处理original_dialogue格式（可能是字符串列表或字符串）
    if isinstance(original_dialogue, str):
        try:
            original_dialogue = ast.literal_eval(original_dialogue)
        except:
            original_dialogue = [original_dialogue]
    
    if not isinstance(original_dialogue, list):
        original_dialogue = []
    
    # 确保包含真实最后一句话（从raw_conversation或ground_truth获取）
    raw_conversation = extra_info.get("raw_conversation", None)
    original_last_text = None
    
    if raw_conversation:
        if isinstance(raw_conversation, dict):
            original_last_text = raw_conversation.get("content")
        elif isinstance(raw_conversation, str):
            try:
                raw_conv_dict = json.loads(raw_conversation)
                original_last_text = raw_conv_dict.get("content")
            except:
                original_last_text = raw_conversation
    
    # 如果没有从raw_conversation获取到，尝试从ground_truth获取
    if (original_last_text is None or not original_last_text.strip()) and ground_truth:
        try:
            gt_dict = json.loads(ground_truth)
            if isinstance(gt_dict, dict):
                original_last_text = gt_dict.get("content", ground_truth)
            else:
                original_last_text = ground_truth
        except:
            original_last_text = ground_truth
    
    # 如果获取到了真实最后一句话，确保它包含在original_dialogue中
    if original_last_text and original_last_text.strip():
        # 检查是否已经在列表中（避免重复）
        if original_last_text.strip() not in [d.strip() for d in original_dialogue if d]:
            original_dialogue.append(original_last_text.strip())
    
    if len(original_dialogue) == 0:
        return 0.0
    
    # 将对话列表转换为字符串格式（用于LLM评估）
    sim_content_str = "\n".join(current_dialogues)
    ori_content_str = "\n".join(original_dialogue) if isinstance(original_dialogue[0], str) else str(original_dialogue)
    
    PROMPT_TEMPLATE = """# 角色
你是一位专业的对话语气风格评估专家。

# 任务
判断生成对话与原始对话在"语气风格"上是否一致。只从对话整体上进行判断，不需要逐句对比。

语气风格定义：
- 指说话人表达态度的方式，包括情感倾向（积极/中性/消极）、礼貌程度（礼貌/中性/随意）、正式度（正式/口语）、句式语气（疑问/祈使/陈述）等。
- 不要求内容相关，只要求"说话方式"像同一个人。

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
    
    prompt = PROMPT_TEMPLATE.format(text1=sim_content_str, text2=ori_content_str)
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
            response = http_utils.retry_invoke(0, requests.post, url, data=json.dumps(data), headers=headers, timeout=500)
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
                judgement = response_json["choices"][0]["message"]["content"]
            elif "result" in response_json:
                judgement = response_json["result"]
            else:
                raise KeyError(f"无效响应: {response_json}")
            
            # 提取分数（尝试从文本中提取数字）
            judgement = judgement.strip()
            # 尝试提取浮点数
            score_match = re.search(r'([0-9]*\.?[0-9]+)', judgement)
            if score_match:
                score = float(score_match.group(1))
                # 确保分数在0-1范围内
                score = max(0.0, min(1.0, score))
                return float(score)
            else:
                # 如果没找到数字，尝试常见描述
                if "完全一致" in judgement or "1.0" in judgement:
                    return 1.0
                elif "非常接近" in judgement or "0.8" in judgement:
                    return 0.8
                elif "大致相似" in judgement or "0.6" in judgement:
                    return 0.6
                elif "明显差异" in judgement or "0.4" in judgement:
                    return 0.4
                elif "完全不同" in judgement or "0.2" in judgement:
                    return 0.2
                else:
                    return 0.0
            
        except Exception as e:
            last_error = e
            if attempt == 2:
                break
            time.sleep(0.5)  # 短暂等待后重试
    
    # 出错时返回0
    #print(f"[风格相似度] API调用出错: {last_error}")
    return 0.0


# ===== 子 reward 18：意图转移分布奖励 =====

def intention_transition_reward(history_messages: List[Dict[str, str]],
                                candidate_text: str,
                                candidate_action: str,
                                extra_info: dict) -> float:
    """
    意图转移分布奖励（单步版本）：
    - 鼓励合理的意图转移模式（如：信息咨询 -> 有意向 -> 成功转化）
    - 惩罚不合理的转移（如：直接拒绝 -> 成功转化）
    - 这是全局意图转移分布指标的简化单步版本
    """
    if not ENABLE_INTENTION_TRANSITION:
        return 0.0
    
    # 获取历史意图序列
    history_intents = []
    for msg in history_messages:
        if msg.get("role") == "assistant":
            text = extract_candidate_text_from_message(msg)
            action = extract_candidate_action_from_message(msg)
            intent = llm_intention_classification(text, action)
            history_intents.append(intent)
    
    # 获取当前意图
    curr_intent = llm_intention_classification(candidate_text, candidate_action)
    
    if len(history_intents) == 0:
        # 第一轮，不惩罚
        return 0.0
    
    last_intent = history_intents[-1]
    
    # 定义合理的意图转移模式（正向转移）
    # 信息咨询 -> 有意向/对岗位有顾虑/对自己有顾虑/拒绝
    # 有意向 -> 成功转化/发送简历或联系方式/对岗位有顾虑/对自己有顾虑/拒绝
    # 对岗位有顾虑/对自己有顾虑 -> 有意向/拒绝/信息咨询
    # 有意向但因操作失败 -> 成功转化/发送简历或联系方式
    
    positive_transitions = {
        "信息咨询": ["有意向", "对岗位有顾虑", "对自己有顾虑", "拒绝", "信息咨询"],  # 可以继续咨询
        "有意向": ["成功转化", "发送简历或联系方式", "对岗位有顾虑", "对自己有顾虑", "拒绝", "有意向"],
        "对岗位有顾虑": ["有意向", "拒绝", "信息咨询", "对岗位有顾虑"],
        "对自己有顾虑": ["有意向", "拒绝", "信息咨询", "对自己有顾虑"],
        "拒绝": ["拒绝", "信息咨询"],  # 拒绝后可以继续咨询
        "有意向但因操作失败": ["成功转化", "发送简历或联系方式", "有意向但因操作失败"],
        "发送简历或联系方式": ["成功转化", "有意向", "发送简历或联系方式"],
    }
    
    score = 0.0
    
    # 检查转移是否合理
    if last_intent in positive_transitions:
        if curr_intent in positive_transitions[last_intent]:
            # 合理的转移
            if curr_intent == "成功转化" and last_intent in ["有意向", "发送简历或联系方式"]:
                score += 0.5  # 成功转化是好的终点
            elif curr_intent == "发送简历或联系方式" and last_intent == "有意向":
                score += 0.3  # 有意向后发送简历是好的
            else:
                score += 0.1  # 其他合理转移
        else:
            # 不合理的转移（轻微惩罚）
            if curr_intent == "成功转化" and last_intent in ["拒绝", "对岗位有顾虑", "对自己有顾虑"]:
                score -= 0.5  # 刚拒绝/有顾虑就转化，不合理
            else:
                score -= 0.2  # 其他不合理转移
    else:
        # 未知的转移，中性处理
        pass
    
    return float(score)


# ===== 子 reward 19：意图内表达多样性奖励（使用SimCSE+熵，UQTD方法） =====

def uqtd_simcse_single_intent(texts: List[str], model_path: str = SIMCSE_MODEL_PATH) -> float:
    """
    计算单个意图类别的UQTD（意图内表达多样性）
    使用SimCSE编码 + 聚类 + 熵的方法（与diversity_judge.py中的方法一致）
    
    注意：如果ENABLE_SIMCSE_CALCULATION为False，将直接返回默认值，不进行任何SimCSE计算
    """
    # 如果SimCSE计算已关闭，直接返回默认值，避免加载模型和计算
    if not ENABLE_SIMCSE_CALCULATION:
        return 0.5
    
    if not SIMCSE_AVAILABLE:
        # 如果SimCSE不可用，返回默认值
        return 0.5
    
    if len(texts) < 2:
        return 0.0
    
    try:
        model = SimCSE(model_path)
        emb = model.encode(texts, batch_size=64)
        
        # 自动选择最优k（2到max_k之间）
        best_k, best_score = 2, -1
        max_k = min(MAX_K_CLUSTERS, len(emb))
        for k in range(2, max_k + 1):
            labels = MiniBatchKMeans(k, random_state=RANDOM_STATE, batch_size=256).fit_predict(emb)
            score = silhouette_score(emb, labels)
            if score > best_score:
                best_k, best_score = k, score
        
        # 使用最优k进行聚类
        labels = MiniBatchKMeans(best_k, random_state=RANDOM_STATE, batch_size=256).fit_predict(emb)
        
        # 计算熵并归一化
        counts = np.bincount(labels, minlength=best_k)
        probs = counts / counts.sum()
        H = entropy(probs, base=2)
        uqtd = H / np.log2(len(texts))
        
        return float(uqtd)
    except Exception as e:
        #print(f"[UQTD计算] 出错: {e}")
        return 0.5  # 出错时返回中性值

def intention_diversity_reward(history_messages: List[Dict[str, str]],
                               candidate_text: str,
                               candidate_action: str,
                               extra_info: dict) -> float:
    """
    意图内表达多样性奖励（使用SimCSE+熵，UQTD方法）：
    - 使用SimCSE编码 + 聚类 + 熵的方法计算多样性（与diversity_judge.py一致）
    - 鼓励同一意图类别内的不同表达方式
    - 这是全局意图内表达多样性指标（UQTD）的实现
    - 优先使用batch级别的数据（一个step中所有样本的历史对话），如果不可用则回退到单个对话
    
    Batch级别数据格式（在extra_info中）：
    - "batch_intent_texts": Dict[str, List[str]] - {意图类别: [该意图的所有文本列表]}
      包含当前batch中所有样本的历史对话和当前回复，按意图分类
    """
    if not ENABLE_INTENTION_DIVERSITY:
        return 0.0
    
    # 获取当前意图
    curr_intent = llm_intention_classification(candidate_text, candidate_action)
    
    # 如果当前意图是"成功转化"，不计算多样性
    if curr_intent == "成功转化":
        return 0.0
    
    # 优先使用batch级别的数据
    batch_intent_texts = extra_info.get("batch_intent_texts", None)
    same_intent_texts = []
    
    if batch_intent_texts is not None and isinstance(batch_intent_texts, dict):
        # 使用batch级别的数据：获取当前batch中所有相同意图的文本
        same_intent_texts = batch_intent_texts.get(curr_intent, [])
        # 确保当前回复也包含在内（如果还没有的话）
        curr_text = (candidate_text or "").strip()
        if curr_text and curr_text not in same_intent_texts:
            same_intent_texts = same_intent_texts + [curr_text]
    else:
        # 回退到单个对话的计算方式：收集历史中相同意图的所有回复
        for msg in history_messages:
            if msg.get("role") == "assistant":
                text = extract_candidate_text_from_message(msg)
                action = extract_candidate_action_from_message(msg)
                intent = llm_intention_classification(text, action)
                if intent == curr_intent and text and text.strip():
                    same_intent_texts.append(text.strip())
        
        # 添加当前回复
        curr_text = (candidate_text or "").strip()
        if curr_text:
            same_intent_texts.append(curr_text)
    
    if len(same_intent_texts) < 2:
        # 少于2个样本，无法计算UQTD，给予小奖励
        return 0.1
    
    # 使用SimCSE+熵方法计算UQTD
    uqtd_score = uqtd_simcse_single_intent(same_intent_texts)
    
    # UQTD分数在[0,1]之间，分数越高表示多样性越好
    # 将UQTD转换为奖励：分数高时给正奖励，分数低时给负奖励
    # 归一化到[-0.5, 0.5]范围
    reward = (uqtd_score - 0.5) * 1.0  # 将0.5作为中性点
    
    return float(reward)


# ===== 辅助函数：构建batch级别的意图-文本映射 =====

def build_batch_intent_texts(batch_data: List[Dict]) -> Dict[str, List[str]]:
    """
    从batch数据中构建意图-文本映射，用于batch级别的意图多样性计算
    
    这个函数应该在PPO训练脚本中调用，在计算奖励之前准备batch级别的数据。
    
    Args:
        batch_data: batch数据列表，每个元素是一个字典，包含：
            - "messages": List[Dict[str, str]] - 对话历史消息列表
            - "solution_str": str - 模型生成的完整输出（可选，如果提供则包含当前回复）
            或者
            - "history_messages": List[Dict[str, str]] - 对话历史消息列表
            - "candidate_text": str - 当前候选文本
            - "candidate_action": str - 当前候选行为
    
    Returns:
        Dict[str, List[str]]: {意图类别: [该意图的所有文本列表]}
        包含当前batch中所有样本的历史对话和当前回复（如果有），按意图分类
    """
    batch_intent_texts = defaultdict(list)
    
    for item in batch_data:
        # 兼容不同的数据格式
        messages = item.get("messages", [])
        if isinstance(messages, dict) and "items" in messages:
            messages = messages.get("items", [])
        
        solution_str = item.get("solution_str", "")
        candidate_text = item.get("candidate_text", "")
        candidate_action = item.get("candidate_action", "")
        
        # 处理history_messages格式（如果存在）
        if not messages and "history_messages" in item:
            messages = item.get("history_messages", [])
        
        # 1. 收集历史对话中的意图-文本对
        for msg in messages:
            if msg.get("role") == "assistant":
                text = extract_candidate_text_from_message(msg)
                action = extract_candidate_action_from_message(msg)
                if text and text.strip():
                    intent = llm_intention_classification(text, action)
                    if intent != "成功转化":  # 跳过"成功转化"意图
                        batch_intent_texts[intent].append(text.strip())
        
        # 2. 收集当前回复的意图-文本对（如果有）
        if solution_str:
            # 从solution_str中提取candidate_text和candidate_action
            try:
                # 尝试提取reasoning部分
                think_pattern = re.compile(r"<think>.*?</think>", re.DOTALL)
                think_match = re.search(think_pattern, solution_str)
                if think_match:
                    reasoning_content = think_match.group(0)
                    response_without_reasoning = solution_str.replace(reasoning_content, "").strip()
                else:
                    response_without_reasoning = solution_str.strip()
                
                # 解析JSON
                try:
                    obj = json.loads(response_without_reasoning)
                    if isinstance(obj, dict):
                        text = str(obj.get("content", "") or "")
                        action = obj.get("action", None)
                    else:
                        text = response_without_reasoning
                        action = None
                except:
                    text = response_without_reasoning
                    action = None
            except:
                text = ""
                action = None
        elif candidate_text:
            text = candidate_text
            action = candidate_action
        else:
            text = ""
            action = None
        
        # 添加当前回复到batch_intent_texts
        if text and text.strip():
            intent = llm_intention_classification(text.strip(), action)
            if intent != "成功转化":  # 跳过"成功转化"意图
                batch_intent_texts[intent].append(text.strip())
    
    # 去重：同一个意图下的相同文本只保留一次
    for intent in batch_intent_texts:
        batch_intent_texts[intent] = list(set(batch_intent_texts[intent]))
    
    return dict(batch_intent_texts)


# ===== 子 reward 22：意图转移平衡奖励（新方法：基于转移概率矩阵） =====

# 全局变量：转移概率矩阵（延迟加载）
_TRANSITION_PROB_MATRIX = None
_TRANSITION_PROB_DICT = None  # 格式: {(prev_intent, next_intent): probability}

def load_transition_probability_matrix(matrix_path: str = None) -> Dict[tuple, float]:
    """
    加载转移概率矩阵并转换为字典格式
    
    使用硬编码在代码中的转移概率矩阵（来自target_global_metrics.json）。
    
    Args:
        matrix_path: 已废弃，保留此参数仅为兼容性（不再使用）
        
    Returns:
        字典格式的转移概率：{(prev_intent, next_intent): probability}
    """
    global _TRANSITION_PROB_DICT
    
    if _TRANSITION_PROB_DICT is not None:
        return _TRANSITION_PROB_DICT
    
    try:
        # 直接使用硬编码的矩阵和意图类别
        transition_matrix = np.array(TRANSITION_MATRIX)
        intent_categories = INTENT_CATEGORIES
        
        if transition_matrix.size == 0:
            #print(f"[警告] 转移矩阵为空")
            _TRANSITION_PROB_DICT = {}
            return _TRANSITION_PROB_DICT
        
        # 检查矩阵维度是否匹配
        if len(intent_categories) != transition_matrix.shape[0] or len(intent_categories) != transition_matrix.shape[1]:
            #print(f"[警告] 转移矩阵维度({transition_matrix.shape})与意图类别数量({len(intent_categories)})不匹配")
            _TRANSITION_PROB_DICT = {}
            return _TRANSITION_PROB_DICT
        
        # 归一化为概率矩阵（确保每行和为1）
        eps = 1e-10
        row_sums = transition_matrix.sum(axis=1, keepdims=True)
        prob_matrix = transition_matrix / (row_sums + eps)
        
        # 转换为字典格式：{(prev_intent, next_intent): probability}
        prob_dict = {}
        for i, prev_intent in enumerate(intent_categories):
            for j, next_intent in enumerate(intent_categories):
                prob = float(prob_matrix[i, j])
                if prob > eps:  # 只保存非零概率
                    prob_dict[(prev_intent, next_intent)] = prob
        
        _TRANSITION_PROB_DICT = prob_dict
       # print(f"[转移矩阵] 成功加载硬编码矩阵，使用意图类别顺序: {intent_categories}")
       # print(f"[转移矩阵] 共 {len(prob_dict)} 个有效转移概率")
        return prob_dict
        
    except Exception as e:
       # print(f"[警告] 加载转移矩阵时出错: {e}，意图转移奖励将使用默认值")
        import traceback
        traceback.print_exc()
        _TRANSITION_PROB_DICT = {}
        return {}

def intent_transition_balanced_reward(history_messages: List[Dict[str, str]],
                                      candidate_text: str,
                                      candidate_action: str,
                                      extra_info: dict) -> float:
    """
    意图转移平衡奖励（新方法）：
    - 基于离线计算的转移概率矩阵
    - 使用相对log概率来奖励合理的转移，惩罚不合理的转移
    - 添加重复惩罚，避免同一意图在对话中重复出现
    
    公式：
    - baseline_log_prob = log(1/N)  # N是意图类别数量
    - log_diff = log(P(I_curr | I_prev)) - baseline_log_prob
    - R_intent = clip(log_diff / scale_factor, -1.0, 1.0)  # 归一化到[-1, 1]范围
    - R_balanced = R_intent - alpha * max(0, count(I_curr) - 1)
    
    注意：
    - 修复了原来总是返回负数的问题，现在可以返回正数奖励（合理的转移概率高于基准时会得到正奖励）
    - 在PPO训练中，每个step处理多个独立样本（batch），因此不能依赖或修改extra_info中的状态。
    - 所有状态（last_intent、episode_intent_counts）都从history_messages中计算。
    - 一个episode = 一个完整的对话，每个message样本对应对话的一个turn。
    - episode_intent_counts统计的是当前对话（episode）到目前为止的所有意图计数。
    
    Args:
        history_messages: 当前对话的历史消息列表（不包含当前要生成的回复）
        candidate_text: 当前候选文本（模型为当前turn生成的新回复）
        candidate_action: 当前候选行为
        extra_info: 额外信息（不修改，只读取）
        
    Returns:
        奖励分数
    """
    if not ENABLE_INTENT_TRANSITION_BALANCED:
        return 0.0
    
    # 获取当前意图
    curr_intent = llm_intention_classification(candidate_text, candidate_action)
    
    # 从history_messages中获取上一个意图（历史中最后一个assistant消息的意图）
    last_intent = None
    for msg in reversed(history_messages):
        if msg.get("role") == "assistant":
            text = extract_candidate_text_from_message(msg)
            action = extract_candidate_action_from_message(msg)
            last_intent = llm_intention_classification(text, action)
            break
    
    # 如果是第一步（没有上一个意图），使用 "Start" 作为起始状态
    if last_intent is None:
        last_intent = "Start"
    
    # 从history_messages中统计当前对话（episode）的意图计数（只统计assistant消息）
    # 注意：一个episode = 一个完整的对话，每个message样本对应对话的一个turn
    # episode_intent_counts表示当前对话到目前为止的所有意图计数
    episode_intent_counts = {}
    for msg in history_messages:
        if msg.get("role") == "assistant":
            text = extract_candidate_text_from_message(msg)
            action = extract_candidate_action_from_message(msg)
            intent = llm_intention_classification(text, action)
            episode_intent_counts[intent] = episode_intent_counts.get(intent, 0) + 1
    
    # 加载转移概率矩阵
    transition_probs = load_transition_probability_matrix()
    
    # 1. 计算 R_intent：基于转移概率的奖励（转换为正数范围）
    transition_key = (last_intent, curr_intent)
    prob = transition_probs.get(transition_key, None)
    
    if prob is None:
        # 如果转移不存在，使用默认低概率
        prob = 1e-6
    
    # 计算 log 概率（用于相对比较）
    log_prob = np.log(prob + INTENT_TRANSITION_EPS)
    
    # 将log概率转换为相对分数：使用一个基准概率（如均匀分布概率 1/9 ≈ 0.111）
    # 如果转移概率高于基准，给正奖励；低于基准，给负奖励
    baseline_prob = 1.0 / len(INTENT_CATEGORIES) if INTENT_CATEGORIES else 0.111  # 假设9个意图类别
    baseline_log_prob = np.log(baseline_prob + INTENT_TRANSITION_EPS)
    
    # 计算相对于基准的log概率差异，并归一化到合理范围
    # log_prob - baseline_log_prob 的范围大约是 [-log(9), log(9)] ≈ [-2.2, 2.2]
    # 将其归一化到 [-1.0, 1.0] 范围
    log_diff = log_prob - baseline_log_prob
    # 使用tanh进行平滑归一化，或者直接除以一个缩放因子
    scale_factor = 2.0  # 控制归一化的敏感度
    r_intent = np.clip(log_diff / scale_factor, -1.0, 1.0)
    
    # 2. 计算 R_balanced：添加重复惩罚
    # current_count是当前意图在当前对话（episode）的历史中已出现的次数（不包括当前生成的这一句）
    # 例如：如果对话已经进行了3个turns，其中"信息咨询"出现了2次，则current_count("信息咨询") = 2
    current_count = episode_intent_counts.get(curr_intent, 0)
    repeat_penalty = INTENT_TRANSITION_REPEAT_PENALTY * max(0, current_count)
    r_balanced = r_intent - repeat_penalty
    
    # 注意：不再修改extra_info，因为每个step处理多个独立样本（batch）
    # 每个message样本都是独立的，对应不同对话的不同turn
    # 如果需要跨turn的状态管理，应该在训练脚本层面处理，而不是在奖励函数中
    
    return float(r_balanced)


# ===== RLHF/PPO-Step 范式说明 =====
# 
# 这是标准的 RLHF (Reinforcement Learning from Human Feedback) / PPO-Step 训练范式
# - 环境（Environment）是静态的：就是 Prompt 文本
# - 动作（Action）就是一次生成：模型为当前turn生成一句话
# - Episode = 一条样本（一个Prompt + 生成的这一句话）
# - History = Prompt中的上下文文本（从extra_info["messages"]获取，不包含当前要生成的回复）
# - Step = 当前生成的这一瞬间（模型正在生成的那一句话）
# - Batch Size = 并发计算量（一次性给多个不同的Prompt打分）
# - State = Prompt文本（不需要Buffer，状态全在extra_info["messages"]里）
#
# 奖励函数是"纯函数"（Pure Function）：输入是文本，输出是分数
# 所有历史状态都从extra_info["messages"]中提取，不依赖外部状态


# ===== 奖励归一化函数 =====

def normalize_reward_score(score: float, scale: float = 3.0) -> float:
    """
    归一化奖励分数，将正负分数统一到一个合理的量级
    
    使用tanh函数进行平滑归一化，将分数映射到[-1, 1]范围
    tanh函数可以平滑地压缩极值，不会硬截断
    
    Args:
        score: 原始奖励分数
        scale: 缩放因子，控制归一化的敏感度。scale越大，归一化后的分数范围越宽
               默认3.0，意味着原始分数在[-3, 3]范围内会被映射到约[-0.76, 0.76]
    
    Returns:
        归一化后的分数，范围约在[-1, 1]
    
    示例:
        normalize_reward_score(5.0) ≈ 0.96
        normalize_reward_score(-5.0) ≈ -0.96
        normalize_reward_score(0.0) = 0.0
    """
    import math
    normalized = math.tanh(score / scale)
    return float(normalized)


# ===== 底线规则配置 =====
# 底线规则（硬约束）：如果违反任何一条，直接返回大的负值，不计算其他奖励
HARD_CONSTRAINT_PENALTY = -5.0  # 底线规则违反时的惩罚分数

def check_hard_constraints(solution_str: str, response_without_reasoning: str, 
                           candidate_action: str, candidate_text: str,
                           history_messages: List[Dict[str, str]]) -> tuple[bool, str]:
    """
    检查是否违反底线规则（硬约束）
    
    底线规则（硬约束）：如果违反任何一条，直接返回大的负值，不计算其他奖励。
    这些规则是最基本的要求，必须满足，否则直接给重罚。
    
    底线规则包括：
    1. 基础格式规则：必须包含<think>标签、必须是有效JSON、action和text不能都为空
    2. 行为奖励项检查：如果以下任意一项触发惩罚（返回负值），则视为硬约束：
       - 复读惩罚 (repeat_score)
       - 长度惩罚 (length_score 过长或长度过短)
       - 动作重复惩罚 (action_repeat_sc)
       - 打招呼惩罚 (greeting_sc)
       - 结构合理性惩罚 (struct_sc)
       - 连续短答惩罚 (short_streak_sc)
       - 对话长度惩罚 (dialog_len_sc)
       - 意图点击不匹配惩罚 (intent_click_sc)
    
    Args:
        solution_str: 模型生成的完整输出
        response_without_reasoning: 去除reasoning后的响应
        candidate_action: 提取的action
        candidate_text: 提取的text
        history_messages: 对话历史消息列表
        
    Returns:
        (是否违反, 违反的规则描述)
    """
    # 底线规则1：必须包含 <think> 标签
    think_pattern = re.compile(r"<think>.*?</think>", re.DOTALL)
    think_match = re.search(think_pattern, solution_str)
    if not think_match:
        return True, "缺少<think>标签"
    
    # 底线规则2：必须能够解析为有效的JSON（dict）
    try:
        obj = json.loads(response_without_reasoning)
        if not isinstance(obj, dict):
            return True, "JSON不是dict格式"
    except Exception:
        return True, "JSON解析失败"
    
    # 底线规则3：action和text不能都为空（严重结构错误）
    has_action = bool(candidate_action)
    has_text = bool(candidate_text and candidate_text.strip())
    if not has_action and not has_text:
        return True, "action和text都为空"
    
    # ===== 底线规则4-11：行为奖励项检查（如果触发惩罚，则视为硬约束）=====
    # 找上一轮候选人发言
    last_candidate_utt = None
    for msg in reversed(history_messages):
        if msg.get("role") == "assistant":
            last_candidate_utt = extract_candidate_text_from_message(msg)
            break
    
    # 底线规则4：复读惩罚（如果有惩罚，触发硬约束）
    repeat_score = repeat_penalty_reward(
        history_messages=history_messages,
        last_utt=last_candidate_utt,
        curr_utt=candidate_text,
    )
    if repeat_score < 0:
        return True, f"复读惩罚触发 (score={repeat_score:.3f})"
    
    # 底线规则5：长度惩罚（过长或过短触发硬约束）
    # 先检查长度（必须在计算length_score之前）
    text_len = len((candidate_text or "").strip())
    # 如果有文本内容，且长度过短（< 3字），直接触发硬约束
    if text_len > 0 and text_len < 3:
        return True, f"长度过短触发 (len={text_len}, text='{candidate_text[:10]}')"
    
    # 计算长度分数（用于检查过长情况）
    if candidate_action and not (candidate_text and candidate_text.strip()):
        # 只有 action，没有文本内容，跳过长度检查
        length_score = 0.5
    else:
        length_score = length_reward(candidate_text)
    # 过长（hard_max）也触发硬约束
    if length_score < 0:
        return True, f"长度过长触发 (score={length_score:.3f}, len={text_len})"
    
    # 底线规则6：动作重复惩罚
    # 规范化当前action（去除[行为]前缀）
    normalized_action = normalize_action(candidate_action) if candidate_action else None
    action_repeat_sc = action_repeat_reward(history_messages, normalized_action)
    if action_repeat_sc < 0:
        return True, f"动作重复惩罚触发 (score={action_repeat_sc:.3f}, action='{normalized_action}')"
    
    # 底线规则7：打招呼惩罚
    greeting_sc = greeting_penalty_reward(history_messages, candidate_text, candidate_action)
    if greeting_sc < 0:
        return True, f"打招呼惩罚触发 (score={greeting_sc:.3f})"
    
    # 底线规则8：结构合理性惩罚
    struct_sc = structure_reward(candidate_action, candidate_text)
    if struct_sc < 0:
        return True, f"结构合理性惩罚触发 (score={struct_sc:.3f})"
    
    # 底线规则9：连续短答惩罚
    short_streak_sc = consecutive_short_answer_penalty(history_messages, candidate_text)
    if short_streak_sc < 0:
        return True, f"连续短答惩罚触发 (score={short_streak_sc:.3f})"
    
    # 底线规则10：对话长度惩罚
    dialog_len_sc = dialogue_length_shape_reward(history_messages, candidate_text, candidate_action)
    if dialog_len_sc < 0:
        return True, f"对话长度惩罚触发 (score={dialog_len_sc:.3f})"
    
    # 底线规则11：意图点击不匹配惩罚
    intent_click_sc = intent_click_mismatch_reward(history_messages, candidate_text, candidate_action)
    if intent_click_sc < 0:
        return True, f"意图点击不匹配惩罚触发 (score={intent_click_sc:.3f})"
    
    # 所有底线规则都通过
    return False, ""


# ===== 主入口：供 VERL / PPO 调用 =====

def get_total_reward(data_source, solution_str, ground_truth, extra_info: dict) -> float:
    """
    RLHF/PPO-Step 范式下的奖励函数
    
    计算流程：
    1. 首先检查底线规则（硬约束）：
       基础规则：
       - 必须包含 <think> 标签
       - 必须能够解析为有效的JSON（dict格式）
       - action和text不能都为空
       
       行为奖励项检查（如果触发惩罚，视为硬约束）：
       - 复读惩罚 (repeat_score < 0)
       - 长度惩罚 (length_score < 0，超过hard_max；或长度过短)
       - 动作重复惩罚 (action_repeat_sc < 0)
       - 打招呼惩罚 (greeting_sc < 0)
       - 结构合理性惩罚 (struct_sc < 0)
       - 连续短答惩罚 (short_streak_sc < 0)
       - 对话长度惩罚 (dialog_len_sc < 0)
       - 意图点击不匹配惩罚 (intent_click_sc < 0)
       
       如果违反任何一条底线规则，直接返回 HARD_CONSTRAINT_PENALTY (-5.0)，不计算其他奖励
    
    2. 如果没有违反底线规则，继续计算所有奖励项：
       - 格式检查、JSON格式等
       - 其他奖励项（意图、风格、一致性等）
       - 所有奖励项加权求和得到总分
       - 注意：已经在硬约束中检查过的奖励项，如果通过检查，其分数仍会参与加权求和
    
    3. 最后对总分进行归一化处理（使用tanh函数）
    
    Args:
        data_source: 数据来源标识
        solution_str: 模型生成的完整输出（包含<think>和JSON）
        ground_truth: 真实答案（可选，用于对比）
        extra_info: 额外信息字典，必须包含：
            - "messages": List[Dict[str, str]] - 对话历史消息列表（不包含当前要生成的回复）
               每个消息包含 "role" ("system"/"user"/"assistant") 和 "content"
            - 其他可选字段：
                * "ori_click_flag": 原始对话是否点击了卡片
                * "original_dialogue": 原始对话列表
                * "batch_intent_texts": Dict[str, List[str]] - 可选，用于意图多样性计算
                  格式：{意图类别: [该意图的所有文本列表]}
                  包含当前batch中所有样本的历史对话和当前回复，按意图分类
                  如果提供此字段，意图多样性奖励将使用batch级别的数据（更准确）
                  如果不提供，将回退到使用单个对话的历史数据
    
    Returns:
        float: 奖励分数
    """
    global _CALL_COUNT
    _CALL_COUNT += 1

    # 从extra_info中获取对话历史（RLHF范式：历史状态全在messages里）
    # 兼容两种格式：
    # 1）旧数据：messages 直接是 List[Dict]，例如 ppo_1229.json
    # 2）新数据：messages 是 {"id": ..., "items": [...] }，例如 ppo_batch2_1230.json
    raw_messages = extra_info.get("messages", [])
    if isinstance(raw_messages, dict) and "items" in raw_messages:
        history_messages: List[Dict[str, str]] = raw_messages.get("items", [])
    else:
        history_messages = raw_messages or []

    # ===== 步骤1：检查底线规则（硬约束）=====
    # 先提取reasoning内容，用于后续检查
    think_pattern = re.compile(r"<think>.*?</think>", re.DOTALL)
    think_match = re.search(think_pattern, solution_str)
    if think_match:
        reasoning_content = think_match.group(0)
        response_without_reasoning = solution_str.replace(reasoning_content, "").strip()
    else:
        # 如果没有reasoning标签，response_without_reasoning就是整个solution_str
        response_without_reasoning = solution_str.strip()
    
    # 先尝试解析JSON，提取candidate_text和candidate_action（用于底线规则检查）
    candidate_text = response_without_reasoning
    candidate_action = None
    try:
        obj = json.loads(response_without_reasoning)
        if isinstance(obj, dict):
            candidate_text = str(obj.get("content", "") or "")
            candidate_action = obj.get("action", None)
            # 规范化action（去除[行为]前缀）
            if candidate_action:
                candidate_action = normalize_action(str(candidate_action))
    except Exception:
        pass  # 如果解析失败，candidate_text和candidate_action保持默认值
    
    # 检查底线规则（硬约束）
    violates_constraint, constraint_msg = check_hard_constraints(
        solution_str, response_without_reasoning, candidate_action, candidate_text, history_messages
    )
    if violates_constraint:
        # 违反底线规则，直接返回大的负值，不计算其他奖励
        if DEBUG_PRINT_EVERY > 0 and _CALL_COUNT % DEBUG_PRINT_EVERY == 0:
            print(f"\n[Hard Constraint Violated] {constraint_msg}, 返回惩罚分数: {HARD_CONSTRAINT_PENALTY}")
            print(f"solution_str: {solution_str[:200]}...")
         float(HARD_CONSTRAINT_PENALTY)
return
    # ===== 步骤2：没有违反底线规则，继续计算所有奖励项 =====
    # 重新提取reasoning内容（确保格式正确）
    reasoning_content = think_match.group(0)
    response_without_reasoning = solution_str.replace(reasoning_content, "").strip()

    # JSON 解析 & 提取 action/content
    json_score, candidate_text, candidate_action = json_format_score(response_without_reasoning)
    # 规范化action（去除[行为]前缀）
    if candidate_action:
        candidate_action = normalize_action(str(candidate_action))
    
    # 格式检查（作为普通奖励项）
    format_sc = format_pattern_reward(solution_str)

    # ===== 步骤3：计算所有奖励项 =====
    # 注意：repeat_score, length_score, action_repeat_sc, greeting_sc, struct_sc,
    #      short_streak_sc, dialog_len_sc, intent_click_sc 已经在底线规则检查中计算过了
    #      但为了避免重复计算，我们可以重用这些值，或者在检查时就不重复计算
    # 为了代码清晰，这里重新计算一遍（虽然已经检查过，但为了保持代码结构一致）
    # 实际上在check_hard_constraints中已经计算过，但为了代码可读性，这里保留
    
    # 找上一轮候选人发言
    last_candidate_utt = None
    for msg in reversed(history_messages):
        if msg.get("role") == "assistant":
            last_candidate_utt = extract_candidate_text_from_message(msg)
            break

    # 各子 reward（这些项已经在底线规则检查中计算过，但为了代码一致性重新计算）
    # 注意：由于这些项已经作为硬约束检查过，如果到这里说明它们都没有触发惩罚
    #       但为了后续加权求和，仍然需要计算它们的实际分数（可能是0或正数）
    repeat_score = repeat_penalty_reward(
        history_messages=history_messages,
        last_utt=last_candidate_utt,
        curr_utt=candidate_text,
    )

    if candidate_action and not (candidate_text and candidate_text.strip()):
        # 只有 action，没有文本内容，不做长度偏好
        length_score = 0.5
    else:
        length_score = length_reward(candidate_text)

    action_repeat_sc = action_repeat_reward(history_messages, candidate_action)
    greeting_sc = greeting_penalty_reward(history_messages, candidate_text, candidate_action)
    struct_sc = structure_reward(candidate_action, candidate_text)
    short_streak_sc = consecutive_short_answer_penalty(history_messages, candidate_text)
    dialog_len_sc = dialogue_length_shape_reward(history_messages, candidate_text, candidate_action)
    intent_click_sc = intent_click_mismatch_reward(history_messages, candidate_text, candidate_action)

    # 其他奖励项（不在硬约束中的）
    progress_sc = progress_pressure_reward(history_messages, candidate_action, candidate_text)
    hr_challenge_sc = hr_challenge_reward(history_messages, candidate_text)

    # 新增的评测指标奖励（传入ground_truth参数，用于获取真实最后一句话）
    intention_sc = intention_reward(history_messages, candidate_text, candidate_action, extra_info)
    result_consistency_sc = result_consistency_reward(history_messages, candidate_action, extra_info, ground_truth)
    path_consistency_sc = path_consistency_reward(history_messages, candidate_text, candidate_action, extra_info, ground_truth)
    style_similarity_sc = style_similarity_reward(history_messages, candidate_text, extra_info, ground_truth)
    
    # 意图大类评价指标（使用与原始评测相同的方法）
    intention_transition_sc = intention_transition_reward(history_messages, candidate_text, candidate_action, extra_info)
    intention_diversity_sc = intention_diversity_reward(history_messages, candidate_text, candidate_action, extra_info)  # 使用SimCSE+熵
    intent_transition_balanced_sc = intent_transition_balanced_reward(history_messages, candidate_text, candidate_action, extra_info)  # 新的意图转移平衡奖励

    # 5. 加权合成总分（权重已调整以平衡正负奖励信号）
    # 由于惩罚项已缩小5倍，相应调整权重以保持平衡
    w_format = 0      # 从1.0降低到0.8（惩罚项已缩小）
    w_json = 0       # 从1.0降低到0.8（惩罚项已缩小）
    w_repeat = 0      # 从1.0降低到0.8（惩罚项已缩小）
    w_length = 0      # 保持不变
    w_result = 0.0      # 暂时关掉"结果一致性"的影响
    w_action_repeat = 0  # 从1.0降低到0.8（惩罚项已缩小）
    w_end_conv = 0.8    # 保持不变
    w_greeting = 0    # 保持不变
    w_weird_frag = 0.0  # 暂时关掉"怪短语"影响
    w_struct = 0      # 从0.7降低到0.6（惩罚项已缩小）
    w_short_streak = 0  # 保持不变
    w_progress = 0.0    # 先置0
    w_hr_challenge = 1  # 从0.6增加到1.0（正向奖励，增加权重）
    w_dialog_len = 0.0  # 建议先中等偏上，观察长度分布再调
    w_intent_click = 1.0  # 从0.8增加到1.0（业务核心指标）
    
    # 新增评测指标的权重（正向奖励项，增加权重）
    w_intention = 0.4 if ENABLE_INTENTION_REWARD else 0.0  # 从0.3增加到0.4
    w_result_consistency = 0.8 if ENABLE_RESULT_CONSISTENCY else 0.0  # 从0.5增加到0.8（正向奖励，高分项）
    w_path_consistency = 0.5 if ENABLE_PATH_CONSISTENCY else 0.0  # 从0.3增加到0.5（正向奖励）
    w_style_similarity = 0.6 if ENABLE_STYLE_SIMILARITY else 0.0  # 从0.4增加到0.6（正向奖励，高分项）
    
    # 意图大类评价指标权重（使用与原始评测相同的方法）
    w_intention_transition = 0.3 if ENABLE_INTENTION_TRANSITION else 0.0  # 从0.2增加到0.3
    w_intention_diversity = 0.3 if ENABLE_INTENTION_DIVERSITY else 0.0   # 从0.2增加到0.3
    w_intent_transition_balanced = 0.6 if ENABLE_INTENT_TRANSITION_BALANCED else 0.0  # 从0.5增加到0.6（重要指标）

    total_score = (
        w_format * format_sc +
        w_json * json_score +
        w_repeat * repeat_score +
        w_length * length_score +
        w_action_repeat * action_repeat_sc +
        w_greeting * greeting_sc +
        w_struct * struct_sc +
        w_short_streak * short_streak_sc +
        w_hr_challenge * hr_challenge_sc +
        w_dialog_len * dialog_len_sc +
        w_intent_click * intent_click_sc +
        w_intention * intention_sc +
        w_result_consistency * result_consistency_sc +
        w_path_consistency * path_consistency_sc +
        w_style_similarity * style_similarity_sc +
        w_intention_transition * intention_transition_sc +
        w_intention_diversity * intention_diversity_sc +
        w_intent_transition_balanced * intent_transition_balanced_sc
    )

    # 6. 调试打印
    if DEBUG_PRINT_EVERY > 0 and _CALL_COUNT % DEBUG_PRINT_EVERY == 0:
        try:
            print("\n========== [Reward Debug] call #{} ==========".format(_CALL_COUNT))
            print("data_source:", data_source)
            print("---- Last conversation (up to 4 turns) ----")
            hist_to_show = history_messages[-4:] if len(history_messages) > 4 else history_messages
            for m in hist_to_show:
                print(f"{m.get('role')}: {m.get('content')}")
            print("---- Candidate reply ----")
            print(f"action: {candidate_action}")
            print(f"content: {candidate_text}")
            sub = {
                "total_score": total_score,
                "repeat_score": repeat_score,
                "length_score": length_score,
                "struct_sc": struct_sc,
                "json_score": json_score,
                "action_repeat_sc": action_repeat_sc, 
                "short_streak_sc": short_streak_sc, 
                "greeting_sc": greeting_sc,  
                "format_sc": format_sc,
                "hr_challenge_sc": hr_challenge_sc,
                "dialog_len_sc": dialog_len_sc,
                "intent_click_sc": intent_click_sc,
                "intention_sc": intention_sc,
                "result_consistency_sc": result_consistency_sc,
                "path_consistency_sc": path_consistency_sc,
                "style_similarity_sc": style_similarity_sc,
                "intention_transition_sc": intention_transition_sc,
                "intention_diversity_sc": intention_diversity_sc,
                "intent_transition_balanced_sc": intent_transition_balanced_sc,
            }
            print("---- Sub rewards ----")
            print(json.dumps(sub, ensure_ascii=False))
            # 显示归一化后的分数（用于调试）
            normalized_score_debug = normalize_reward_score(total_score, scale=3.0)
            print(f"---- Normalized total score (before/after): {total_score:.4f} -> {normalized_score_debug:.4f} ----")
            print("============================================\n")
        except Exception as e:
            print("[reward_debug] print failed:", e)

    # 7. 归一化奖励分数，将正负分数统一到一个合理的量级
    # 使用tanh归一化，将分数映射到[-1, 1]范围
    normalized_score = normalize_reward_score(total_score, scale=3.0)
    
    return float(normalized_score)


# ===== 并发奖励管理器（集成版本） =====
# 使用 @register 装饰器注册，可在配置中通过 reward_model.reward_manager=concurrent 使用

if CONCURRENT_REWARD_AVAILABLE:
    @register("concurrent")
    class ConcurrentRewardManager(AbstractRewardManager):
        """并发奖励管理器，使用线程池并行计算奖励函数以加速训练"""
        
        def __init__(
            self, 
            tokenizer, 
            num_examine, 
            compute_score=None, 
            reward_fn_key="data_source",
            max_workers=15,
            **kwargs
        ):
            """
            初始化并发奖励管理器
            
            Args:
                tokenizer: Tokenizer用于解码token IDs为文本
                num_examine: 打印到控制台的解码响应批次数量（用于调试）
                compute_score: 计算奖励分数的函数。如果为None，将使用默认函数
                reward_fn_key: 用于访问non-tensor batch数据中数据源的key。默认为"data_source"
                max_workers: 线程池的最大工作线程数。默认为15
                **kwargs: 其他关键字参数（用于兼容性）
            """
            super().__init__(tokenizer, num_examine, compute_score, reward_fn_key, **kwargs)
            self.tokenizer = tokenizer
            self.num_examine = num_examine
            self.compute_score = compute_score or get_total_reward  # 使用本文件中的奖励函数
            self.reward_fn_key = reward_fn_key
            self.max_workers = max_workers
            self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
            print(f"[ConcurrentRewardManager] 初始化完成，并发数: {max_workers}")

        def _compute_single_reward(self, index: int, data_item: DataProto) -> tuple:
            """
            在线程池中执行单个样本的奖励计算
            
            Args:
                index: 样本在batch中的索引
                data_item: DataProtoItem对象
                
            Returns:
                tuple: (index, reward, reward_extra_info, debug_info, valid_response_length)
            """
            try:
                # 提取prompt和response（参考NaiveRewardManager的实现）
                prompt_ids = data_item.batch["prompts"]
                prompt_length = prompt_ids.shape[-1]
                valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
                valid_prompt_ids = prompt_ids[-valid_prompt_length:]
                
                response_ids = data_item.batch["responses"]
                valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
                valid_response_ids = response_ids[:valid_response_length]
                
                # 解码为文本
                prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
                response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
                
                # 提取额外信息
                ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
                data_source = data_item.non_tensor_batch[self.reward_fn_key]
                extra_info = data_item.non_tensor_batch.get("extra_info", {})
                num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
                rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
                extra_info["num_turns"] = num_turns
                extra_info["rollout_reward_scores"] = rollout_reward_scores
                
                # 计算奖励分数（调用本文件中的get_total_reward函数）
                score = self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                )
                
                # 处理返回值
                reward_extra_info = {}
                if isinstance(score, dict):
                    reward = score["score"]
                    reward_extra_info = score
                else:
                    reward = score
                
                # 构建调试信息
                debug_info = {
                    "index": index,
                    "prompt": prompt_str[:100] + "..." if len(prompt_str) > 100 else prompt_str,
                    "response": response_str[:100] + "..." if len(response_str) > 100 else response_str,
                    "ground_truth": str(ground_truth)[:50] if ground_truth else None,
                    "reward": reward,
                    "data_source": data_source,
                }
                
                return index, reward, reward_extra_info, debug_info, valid_response_length
                
            except Exception as e:
                # 异常处理：打印错误并返回0分
                print(f"[ConcurrentRewardManager Error] Index {index}: {e}")
                import traceback
                traceback.print_exc()
                return index, 0.0, {}, {"error": str(e), "index": index}, 1

        def _extract_reward_from_rm_scores(
            self, data: DataProto, return_dict: bool = False
        ) -> torch.Tensor | dict[str, Any] | None:
            """
            Extract reward from already-computed rm_scores if available.
            This is used when use_reward_loop=True and rewards are already computed during generate_sequences.

            Args:
                data: DataProto object containing the batch data
                return_dict: Whether to return a dictionary with reward_tensor and reward_extra_info

            Returns:
                If rm_scores exists:
                    - If return_dict=True: dict with "reward_tensor" and "reward_extra_info"
                    - If return_dict=False: torch.Tensor of rm_scores
                If rm_scores doesn't exist: None
            """
            if "rm_scores" not in data.batch.keys():
                return None

            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
            """
            执行批量奖励计算（并发版本）
            
            Args:
                data: DataProto对象，包含batch数据
                return_dict: 是否返回字典格式（包含reward_tensor和reward_extra_info）
                
            Returns:
                如果return_dict=False: torch.Tensor形状为(batch_size, response_length)
                如果return_dict=True: dict包含"reward_tensor"和"reward_extra_info"
            """
            # 如果已经有rm_scores，直接返回
            reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
            if reward_from_rm_scores is not None:
                return reward_from_rm_scores
            
            batch_size = len(data)
            reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
            reward_extra_info = defaultdict(list)
            
            print(f"\n[ConcurrentRewardManager] 开始处理batch: {batch_size} 个样本...")
            start_time = time.time()
            
            # 提交所有任务到线程池
            futures = []
            for i in range(batch_size):
                data_item = data[i]
                future = self.executor.submit(self._compute_single_reward, i, data_item)
                futures.append(future)
            
            # 收集结果
            already_print_data_sources = {}
            results = {}
            completed_count = 0
            
            for future in as_completed(futures):
                index, reward, score_dict, debug_info, valid_response_length = future.result()
                results[index] = (reward, valid_response_length, score_dict)
                
                # 收集reward_extra_info
                if score_dict:
                    for key, value in score_dict.items():
                        reward_extra_info[key].append(value)
                
                completed_count += 1
                
                # 进度监控
                if completed_count % 50 == 0 or completed_count == batch_size:
                    elapsed = time.time() - start_time
                    speed = completed_count / (elapsed + 1e-6)
                    print(f"   >>> 进度: {completed_count}/{batch_size} | 速度: {speed:.2f} it/s | 耗时: {elapsed:.1f}s")
                
                # 打印调试信息（限制数量）
                data_source = debug_info.get("data_source", "unknown")
                if data_source not in already_print_data_sources:
                    already_print_data_sources[data_source] = 0
                
                if already_print_data_sources[data_source] < self.num_examine:
                    already_print_data_sources[data_source] += 1
                    print(f"[ConcurrentRewardManager] Index {index}:")
                    print(f"  [prompt] {debug_info.get('prompt', 'N/A')}")
                    print(f"  [response] {debug_info.get('response', 'N/A')}")
                    print(f"  [ground_truth] {debug_info.get('ground_truth', 'N/A')}")
                    if score_dict:
                        for key, value in score_dict.items():
                            print(f"  [{key}] {value}")
                    else:
                        print(f"  [score] {reward}")
            
            # 填充reward_tensor
            for i in range(batch_size):
                if i in results:
                    reward, valid_len, _ = results[i]
                    reward_tensor[i, valid_len - 1] = reward
            
            total_time = time.time() - start_time
            print(f"[ConcurrentRewardManager] Batch完成. 总耗时: {total_time:.2f}s. 平均速度: {batch_size/total_time:.2f} it/s\n")
            
            if return_dict:
                return {
                    "reward_tensor": reward_tensor,
                    "reward_extra_info": dict(reward_extra_info),
                }
            else:
                return reward_tensor


if __name__ == "__main__":
    # 简单自测
    data_source = "test"
    solution_str = "<think>test</think>\n{\"action\": \"\", \"content\": \"保底133一天是按小时算还是按天算的\"}"
    # solution_str = "<think>test</think>\n{\"action\": \"\", \"content\": \"收到谢谢\"}"
    ground_truth = "This is a test."
    extra_info = {
        "messages": [
            {"role": "system", "content": "你是一名普通求职者。"},
            {"role": "assistant", "content": "{\"action\": \"\", \"content\": \"一天三小时，一个月2000到5000元月薪嘛\"}"},
            {"role": "user", "content": "是的，兼职每天3小时的话，月收入大约在2K到5K之间。这个工作时间灵活，非常适合想要额外收入的朋友。"},
        ],
        "original_dialogue": "",
        "ori_click_flag": 0,
    }
    print(get_total_reward(data_source, solution_str, ground_truth, extra_info))
