#encoding=utf-8
import numpy as np
import pandas as pd
import json
from typing import List, Dict, Tuple
from tqdm import tqdm
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import os
import requests
import http_utils
import time
import random
import copy

# 设置API环境变量
os.environ["api_key"] = ""
os.environ["api_base"] = ""

# 导入现有的评测函数
from target_evaluation import (
    DialogueIntentComparator,
    kl_js_clean
)
from diversity_judge import uqtd_simcse

class DialogueEvaluator:
    """完整的对话评测系统"""
    
    def __init__(self):
        self.comparator = DialogueIntentComparator()
        self.intent_categories = [
            "信息咨询", "有意向", "对岗位有顾虑", "对自己有顾虑", 
            "拒绝", "无关节点", "成功转化", "发送简历或联系方式", 
            "有意向但因操作失败"
        ]
        self.api_key = os.environ.get("api_key")
        self.api_base = os.environ.get("api_base")
    
    def load_json_pairs(self, raw_file: str, gen_file: str) -> List[Dict]:
        """加载原始对话和生成对话的JSON文件并配对"""
        print(f"加载文件: {raw_file} 和 {gen_file}")
        
        with open(raw_file, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        with open(gen_file, 'r', encoding='utf-8') as f:
            gen_data = json.load(f)
        
        pairs = []
        total = min(len(raw_data), len(gen_data))
        
        for idx in range(total):
            raw_dialogues = self._extract_simulator_dialogues(raw_data[idx]['messages'])
            gen_dialogues = self._extract_simulator_dialogues(gen_data[idx]['messages'])
            
            if len(raw_dialogues) > 0 and len(gen_dialogues) > 0:
                pairs.append({
                    'pair_id': idx,
                    'raw': raw_dialogues,
                    'generated': gen_dialogues
                })
        
        print(f"成功配对 {len(pairs)} 组对话")
        return pairs
    
    def _extract_simulator_dialogues(self, messages: List[Dict]) -> List[str]:
        """从messages中提取Simulator或User的对话（兼容两种格式）"""
        dialogues = []
        for msg in messages:
            # 兼容两种格式：'Simulator'（旧格式）和'User'（flat格式）
            if msg['role'] == 'Simulator' or msg['role'] == 'User':
                content = msg.get('content', '')
                action = msg.get('action', None)
                
                if content and action:
                    dialogues.append(content + action)
                elif content:
                    dialogues.append(content)
                elif action:
                    dialogues.append(action)
        
        return dialogues
    
    def intention_classification(self, chat_content: str) -> str:
        """意图分类调用LLM函数"""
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
        url = f'{self.api_base}/chat/completions'
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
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
                response_json = json.loads(response.text.strip())
                
                # 速率限制处理
                if "error" in response_json and response_json["error"].get("type") == "rate_limit_exceeded":
                    # 指数退避：1s, 2s, 4s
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
                
                return judgement
            except Exception as e:
                last_error = e
                # 如果不是速率限制或已达到最大重试，跳出
                if attempt == 2:
                    break
        print(f"意图分类出错: {last_error}")
        return "出错"
    
    def style_score(self, ori_content: List[str], sim_content: List[str]) -> str:
        """计算风格相似度得分"""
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
        prompt = PROMPT_TEMPLATE.format(text1=sim_content, text2=ori_content)
        url = f'{self.api_base}/chat/completions'
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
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
                
                return judgement
            except Exception as e:
                last_error = e
                if attempt == 2:
                    break
        print(f"风格评分出错: {last_error}")
        return "出错"
    
    def evaluate_single_pair(self, pair: Dict, use_llm: bool = True) -> Dict:
        """
        评测单对数据
        返回包含所有指标的字典
        """
        result = {
            'pair_id': pair['pair_id'],
        }
        
        try:
            # 1. 意图分类 (如果use_llm=False则跳过，节省时间)
            if use_llm:
                # 并行处理raw和gen的意图分类（限制并发为8，在速度和限流之间折中）
                all_dialogues = pair['raw'] + pair['generated']
                with ThreadPoolExecutor(max_workers=min(12, len(all_dialogues))) as executor:
                    intent_futures = {executor.submit(self.intention_classification, d): idx 
                                     for idx, d in enumerate(all_dialogues)}
                    intents = [None] * len(all_dialogues)
                    for future in as_completed(intent_futures):
                        idx = intent_futures[future]
                        try:
                            intents[idx] = future.result()
                        except Exception as e:
                            intents[idx] = "出错"
                    
                    raw_intents = intents[:len(pair['raw'])]
                    gen_intents = intents[len(pair['raw']):]
                
                result['raw_intents'] = raw_intents
                result['gen_intents'] = gen_intents
                
                # 4. 意图链同构性
                intent_consistency = self.comparator.are_intents_consistent(raw_intents, gen_intents)
                result['intent_chain_consistent'] = intent_consistency
            else:
                result['raw_intents'] = []
                result['gen_intents'] = []
                result['intent_chain_consistent'] = True
            
            # 2. 风格一致性 (如果use_llm=False则跳过)
            if use_llm:
                style_score_val = self.style_score(pair['raw'], pair['generated'])
                try:
                    result['style_score'] = float(style_score_val)
                except:
                    result['style_score'] = 0.0
            else:
                result['style_score'] = 0.8
            
            # 3. 转化结果一致度
            conversion_consistency = self._check_conversion_consistency(pair['raw'], pair['generated'])
            result['conversion_consistent'] = conversion_consistency
            
            # 5. 重复问题检测
            repeat_questions = self._check_repeat_questions(pair['generated'])
            result['has_repeat_questions'] = repeat_questions
            
            # 6. 多次发送简历检测
            multi_resume = self._check_multi_resume(pair['generated'])
            result['has_multi_resume'] = multi_resume
            
            # 计算综合评分
            result['overall_score'] = self._compute_overall_score(result)
            
        except Exception as e:
            print(f"评测 pair {pair['pair_id']} 时出错: {e}")
            result['overall_score'] = 0.0
            result['error'] = str(e)
        
        return result
    
    def _check_conversion_consistency(self, raw: List[str], gen: List[str]) -> bool:
        """检查转化结果是否一致"""
        raw_converted = any("[行为]C点击企微卡片" in d for d in raw)
        gen_converted = any("[行为]C点击企微卡片" in d for d in gen)
        return raw_converted == gen_converted
    
    def _check_repeat_questions(self, dialogues: List[str]) -> bool:
        """检查是否有重复问问题"""
        questions = [d for d in dialogues if '？' in d or '?' in d]
        return len(questions) != len(set(questions))
    
    def _check_multi_resume(self, dialogues: List[str]) -> bool:
        """检查是否多次发送简历"""
        resume_count = sum(1 for d in dialogues if "[行为]发送附件简历" in d)
        return resume_count > 1
    
    def _compute_overall_score(self, result: Dict) -> float:
        """计算综合评分 (0-100分)"""
        score = 0.0
        
        # 风格一致性 (30分)
        score += result.get('style_score', 0.0) * 30
        
        # 转化结果一致 (25分)
        if result.get('conversion_consistent', False):
            score += 25
        
        # 意图链同构 (25分)
        if result.get('intent_chain_consistent', False):
            score += 25
        
        # 无重复问题 (10分)
        if not result.get('has_repeat_questions', False):
            score += 10
        
        # 无多次简历 (10分)
        if not result.get('has_multi_resume', False):
            score += 10
        
        return score
    
    def evaluate_batch_concurrency(self, pairs: List[Dict], max_workers: int = 12, use_llm: bool = True) -> List[Dict]:
        """并发评测多组数据"""
        results = []
        lock = Lock()
        
        # 控制线程池大小，统一限制为最多8个线程，在速度和限流之间折中
        effective_workers = min(max_workers, 12, len(pairs)) if pairs else 0
        
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            futures = {executor.submit(self.evaluate_single_pair, pair, use_llm): pair for pair in pairs}
            
            with tqdm(total=len(futures), desc="评测进度") as pbar:
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        with lock:
                            results.append(result)
                    except Exception as e:
                        print(f"评测出错: {e}")
                    finally:
                        pbar.update(1)
        
        # 按pair_id排序
        results.sort(key=lambda x: x['pair_id'])
        return results
    
    def compute_global_metrics(self, all_results: List[Dict]) -> Dict:
        """
        计算全局指标：
        1. 意图转移分布差异 (KL和JS散度)
        2. 意图类内表达多样性 (SimCSE + 信息熵)
        """
        print("\n计算全局指标...")
        
        # 收集所有意图数据，按意图类别分类
        raw_intent_dict = defaultdict(list)
        gen_intent_dict = defaultdict(list)
        
        for result in all_results:
            raw_dialogues = result.get('raw_dialogues', [])
            gen_dialogues = result.get('gen_dialogues', [])
            raw_intents = result.get('raw_intents', [])
            gen_intents = result.get('gen_intents', [])
            
            # 按意图分类收集对话
            for dia, intent in zip(raw_dialogues, raw_intents):
                if intent and intent != "成功转化":
                    if dia not in raw_intent_dict[intent]:
                        raw_intent_dict[intent].append(dia)
            
            for dia, intent in zip(gen_dialogues, gen_intents):
                if intent and intent != "成功转化":
                    if dia not in gen_intent_dict[intent]:
                        gen_intent_dict[intent].append(dia)
        
        global_metrics = {}
        
        # 1. 计算意图转移矩阵和KL/JS散度
        raw_transition_matrix = self._build_transition_matrix(all_results, 'raw_intents')
        gen_transition_matrix = self._build_transition_matrix(all_results, 'gen_intents')
        
        kl_div, js_div = kl_js_clean(raw_transition_matrix, gen_transition_matrix)
        global_metrics['kl_divergence'] = kl_div
        global_metrics['js_divergence'] = js_div
        
        print(f"KL散度: {kl_div:.4f}, JS散度: {js_div:.4f}")
        
        # 2. 计算各意图类别的表达多样性 (UQTD)
        diversity_scores = {}
        
        for intent in self.intent_categories:
            if intent == "成功转化":
                continue
            
            raw_samples = raw_intent_dict.get(intent, [])
            gen_samples = gen_intent_dict.get(intent, [])
            
            if len(raw_samples) >= 2:
                try:
                    raw_diversity = uqtd_simcse(raw_samples)
                    diversity_scores[f'{intent}_raw_diversity'] = raw_diversity
                    print(f"{intent} (原始) UQTD: {raw_diversity:.3f}")
                except Exception as e:
                    print(f"计算 {intent} 原始多样性时出错: {e}")
            
            if len(gen_samples) >= 2:
                try:
                    gen_diversity = uqtd_simcse(gen_samples)
                    diversity_scores[f'{intent}_gen_diversity'] = gen_diversity
                    print(f"{intent} (生成) UQTD: {gen_diversity:.3f}")
                except Exception as e:
                    print(f"计算 {intent} 生成多样性时出错: {e}")
        
        global_metrics['diversity_scores'] = diversity_scores
        
        return global_metrics
    
    def _build_transition_matrix(self, results: List[Dict], intent_key: str) -> np.ndarray:
        """构建意图转移矩阵"""
        n_intents = len(self.intent_categories)
        matrix = np.zeros((n_intents, n_intents))
        
        intent_to_idx = {intent: idx for idx, intent in enumerate(self.intent_categories)}
        
        for result in results:
            intents = result.get(intent_key, [])
            for i in range(len(intents) - 1):
                from_intent = intents[i]
                to_intent = intents[i + 1]
                
                if from_intent in intent_to_idx and to_intent in intent_to_idx:
                    from_idx = intent_to_idx[from_intent]
                    to_idx = intent_to_idx[to_intent]
                    matrix[from_idx][to_idx] += 1
        
        return matrix
    
    def compute_global_error(self, results: List[Dict], reference_results: List[Dict]) -> float:
        """
        计算候选数据集与参考数据集的全局指标误差
        返回: 综合误差值（KL散度 + JS散度 + 多样性差异的加权和）
        """
        # 计算候选数据的全局指标
        cand_metrics = self._compute_global_metrics_fast(results)
        # 计算参考数据的全局指标
        ref_metrics = self._compute_global_metrics_fast(reference_results)
        
        # 计算误差
        error = 0.0
        
        # 1. KL和JS散度误差（权重0.4）
        kl_error = abs(cand_metrics.get('kl_divergence', 0) - ref_metrics.get('kl_divergence', 0))
        js_error = abs(cand_metrics.get('js_divergence', 0) - ref_metrics.get('js_divergence', 0))
        error += 0.2 * kl_error + 0.2 * js_error
        
        # 2. 多样性误差（权重0.6）
        diversity_error = 0.0
        diversity_count = 0
        
        for intent in self.intent_categories:
            if intent == "成功转化":
                continue
            
            raw_key = f'{intent}_raw_diversity'
            gen_key = f'{intent}_gen_diversity'
            
            cand_raw = cand_metrics['diversity_scores'].get(raw_key)
            ref_raw = ref_metrics['diversity_scores'].get(raw_key)
            cand_gen = cand_metrics['diversity_scores'].get(gen_key)
            ref_gen = ref_metrics['diversity_scores'].get(gen_key)
            
            if cand_raw is not None and ref_raw is not None:
                diversity_error += abs(cand_raw - ref_raw)
                diversity_count += 1
            if cand_gen is not None and ref_gen is not None:
                diversity_error += abs(cand_gen - ref_gen)
                diversity_count += 1
        
        if diversity_count > 0:
            error += 0.6 * (diversity_error / diversity_count)
        
        return error
    
    def _compute_global_metrics_fast(self, results: List[Dict]) -> Dict:
        """
        快速计算全局指标（用于迭代优化）
        """
        # 收集所有意图数据
        raw_intent_dict = defaultdict(list)
        gen_intent_dict = defaultdict(list)
        
        for result in results:
            raw_dialogues = result.get('raw_dialogues', [])
            gen_dialogues = result.get('gen_dialogues', [])
            raw_intents = result.get('raw_intents', [])
            gen_intents = result.get('gen_intents', [])
            
            for dia, intent in zip(raw_dialogues, raw_intents):
                if intent and intent != "成功转化":
                    if dia not in raw_intent_dict[intent]:
                        raw_intent_dict[intent].append(dia)
            
            for dia, intent in zip(gen_dialogues, gen_intents):
                if intent and intent != "成功转化":
                    if dia not in gen_intent_dict[intent]:
                        gen_intent_dict[intent].append(dia)
        
        metrics = {}
        
        # 计算意图转移矩阵和KL/JS散度
        raw_transition_matrix = self._build_transition_matrix(results, 'raw_intents')
        gen_transition_matrix = self._build_transition_matrix(results, 'gen_intents')
        
        kl_div, js_div = kl_js_clean(raw_transition_matrix, gen_transition_matrix)
        metrics['kl_divergence'] = kl_div if not np.isnan(kl_div) else 0.0
        metrics['js_divergence'] = js_div if not np.isnan(js_div) else 0.0
        
        # 计算多样性
        diversity_scores = {}
        for intent in self.intent_categories:
            if intent == "成功转化":
                continue
            
            raw_samples = raw_intent_dict.get(intent, [])
            gen_samples = gen_intent_dict.get(intent, [])
            
            if len(raw_samples) >= 2:
                try:
                    raw_diversity = uqtd_simcse(raw_samples)
                    diversity_scores[f'{intent}_raw_diversity'] = raw_diversity
                except:
                    pass
            
            if len(gen_samples) >= 2:
                try:
                    gen_diversity = uqtd_simcse(gen_samples)
                    diversity_scores[f'{intent}_gen_diversity'] = gen_diversity
                except:
                    pass
        
        metrics['diversity_scores'] = diversity_scores
        return metrics
    
    def monte_carlo_selection(self, candidates: List[Dict], reference: List[Dict], 
                             target_size: int = 1000, iterations: int = 100) -> List[Dict]:
        """
        蒙特卡洛方法筛选数据
        
        Args:
            candidates: 候选数据集
            reference: 参考数据集（原始完整数据）
            target_size: 目标筛选数量
            iterations: 迭代次数
        
        Returns:
            误差最小的数据集
        """
        print(f"\n开始蒙特卡洛筛选，从 {len(candidates)} 条中选 {target_size} 条，迭代 {iterations} 次...")
        
        best_selection = None
        best_error = float('inf')
        
        for i in tqdm(range(iterations), desc="蒙特卡洛迭代"):
            # 随机抽取target_size条数据
            selected = random.sample(candidates, target_size)
            
            # 计算与参考数据的误差
            error = self.compute_global_error(selected, reference)
            
            if error < best_error:
                best_error = error
                best_selection = selected
                print(f"\n第 {i+1} 轮：找到更优解，误差 = {error:.6f}")
        
        print(f"\n蒙特卡洛筛选完成，最佳误差: {best_error:.6f}")
        return best_selection
    
    def greedy_selection(self, candidates: List[Dict], reference: List[Dict], 
                        target_size: int = 1000) -> List[Dict]:
        """
        贪心算法筛选数据
        
        Args:
            candidates: 候选数据集
            reference: 参考数据集（原始完整数据）
            target_size: 目标筛选数量
        
        Returns:
            筛选后的数据集
        """
        print(f"\n开始贪心算法筛选，从 {len(candidates)} 条中选 {target_size} 条...")
        
        current_data = copy.deepcopy(candidates)
        remove_count = len(candidates) - target_size
        
        # 计算初始全局误差
        baseline_error = self.compute_global_error(current_data, reference)
        print(f"初始误差: {baseline_error:.6f}")
        
        # 每次删除一批数据
        batch_size = 100  # 每批删除100条，提高效率
        
        for batch in tqdm(range(0, remove_count, batch_size), desc="贪心删除"):
            actual_batch = min(batch_size, remove_count - batch)
            if actual_batch <= 0:
                break
            
            # 计算删除每条数据后的误差增量
            delta_errors = []
            
            for idx in range(len(current_data)):
                # 临时移除该数据
                temp_data = current_data[:idx] + current_data[idx+1:]
                error = self.compute_global_error(temp_data, reference)
                delta_errors.append((idx, error))
            
            # 按误差排序，删除误差最大的数据（即删除后误差反而变小的）
            delta_errors.sort(key=lambda x: x[1])
            
            # 删除前actual_batch个
            indices_to_remove = sorted([x[0] for x in delta_errors[:actual_batch]], reverse=True)
            for idx in indices_to_remove:
                current_data.pop(idx)
            
            # 输出当前误差
            current_error = self.compute_global_error(current_data, reference)
            print(f"\n已删除 {batch + actual_batch} 条，剩余 {len(current_data)} 条，当前误差: {current_error:.6f}")
        
        print(f"\n贪心筛选完成，最终误差: {self.compute_global_error(current_data, reference):.6f}")
        return current_data


def _process_file_pair_stage1(evaluator, data_dir, raw_file, gen_file):
    """处理单个文件对的阶段一评测（快速筛选）"""
    raw_path = os.path.join(data_dir, raw_file)
    gen_path = os.path.join(data_dir, gen_file)
    
    # 加载数据
    pairs = evaluator.load_json_pairs(raw_path, gen_path)
    
    # 快速评测（不使用LLM），并发统一限制为8
    results = evaluator.evaluate_batch_concurrency(pairs, max_workers=12, use_llm=False)
    
    # 添加文件来源信息
    for r in results:
        r['source_file'] = gen_file
        # 保存对话内容用于后续全局指标计算
        pair = None
        for p in pairs:
            if p['pair_id'] == r['pair_id']:
                pair = p
                break
        
        if pair:
            r['raw_dialogues'] = pair['raw']
            r['gen_dialogues'] = pair['generated']
        else:
            r['raw_dialogues'] = []
            r['gen_dialogues'] = []
    
    return results


def main():
    """主函数：评测所有数据并选出top 1000"""
    
    # 配置文件路径
    data_dir = "d:/工作文档/simulator论文/ours-1/data"
    output_dir = "d:/工作文档/simulator论文/ours-1/output"
    os.makedirs(output_dir, exist_ok=True)
    
    # 定义文件对
    file_pairs = [
        ("merged_all-1127-dialogue-raw.json", "merged_all-1127-dialogue-with-system.json"),
        ("merged_all-1203-dialogue-raw-flat.json", "merged_all-1203-dialogue-flat-with-system.json"),
        ("merged_all-1204-dialogue-raw-flat.json", "merged_all-1204-dialogue-flat-with-system.json"),
        ("merged_all-1206-dialogue-raw-flat.json", "merged_all-1206-dialogue-flat-with-system.json"),
    ]
    
    evaluator = DialogueEvaluator()
    all_results = []
    
    # ========================================
    # 阶段一：快速筛选（不使用LLM）- 并行处理多个文件
    # ========================================
    print("=" * 50)
    print("阶段一：快速筛选（并行处理）")
    print("=" * 50)
    
    # 并行处理所有文件对
    with ThreadPoolExecutor(max_workers=min(12, len(file_pairs))) as executor:
        futures = {executor.submit(_process_file_pair_stage1, evaluator, data_dir, raw_file, gen_file): (raw_file, gen_file) 
                   for raw_file, gen_file in file_pairs}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="处理文件"):
            try:
                results = future.result()
                all_results.extend(results)
            except Exception as e:
                raw_file, gen_file = futures[future]
                print(f"处理文件对 {raw_file} 和 {gen_file} 时出错: {e}")
    
    print(f"\n总共评测了 {len(all_results)} 组对话")
    
    # 按评分排序并选择top candidates
    all_results.sort(key=lambda x: x['overall_score'], reverse=True)
    top_candidates = all_results[:5000]  # 选更多候选，用于后续精确评测
    
    print(f"\n选出 {len(top_candidates)} 个候选进入精确评测")
    
    # ========================================
    # 阶段二：精确评测（使用LLM）- 并行处理
    # ========================================
    print("\n" + "=" * 50)
    print("阶段二：精确评测（并行处理）")
    print("=" * 50)
    
    # 重新加载候选数据并用LLM评测
    candidate_pairs_by_file = defaultdict(list)
    for result in top_candidates:
        candidate_pairs_by_file[result['source_file']].append(result['pair_id'])
    
    def _process_file_pair_stage2(evaluator, data_dir, raw_file, gen_file, candidate_ids):
        """处理单个文件对的阶段二评测（精确评测）"""
        gen_path = os.path.join(data_dir, gen_file)
        raw_path = os.path.join(data_dir, raw_file)
        
        # 重新加载这些候选对话
        pairs = evaluator.load_json_pairs(raw_path, gen_path)
        selected_pairs = [p for p in pairs if p['pair_id'] in candidate_ids]
        
        if not selected_pairs:
            return []
        
        # 用LLM精确评测，并发统一限制为8
        results = evaluator.evaluate_batch_concurrency(selected_pairs, max_workers=12, use_llm=True)
        
        for r in results:
            r['source_file'] = gen_file
            # 保存对话内容
            pair = None
            for p in selected_pairs:
                if p['pair_id'] == r['pair_id']:
                    pair = p
                    break
        
            if pair:
                r['raw_dialogues'] = pair['raw']
                r['gen_dialogues'] = pair['generated']
            else:
                r['raw_dialogues'] = []
                r['gen_dialogues'] = []
        
        return results
    
    refined_results = []
    # 并行处理所有包含候选的文件
    files_to_process = [(raw_file, gen_file) for raw_file, gen_file in file_pairs 
                       if gen_file in candidate_pairs_by_file]
    
    if files_to_process:
        with ThreadPoolExecutor(max_workers=min(12, len(files_to_process))) as executor:
            futures = {executor.submit(_process_file_pair_stage2, evaluator, data_dir, raw_file, gen_file, 
                                      set(candidate_pairs_by_file[gen_file])): (raw_file, gen_file)
                      for raw_file, gen_file in files_to_process}
            
            for future in tqdm(as_completed(futures), total=len(futures), desc="精确评测文件"):
                try:
                    results = future.result()
                    refined_results.extend(results)
                except Exception as e:
                    raw_file, gen_file = futures[future]
                    print(f"精确评测文件对 {raw_file} 和 {gen_file} 时出错: {e}")
    
    print(f"\n精确评测完成，共 {len(refined_results)} 组")
    
    # ========================================
    # 阶段三：计算真实数据的全局指标（作为参考基准）- 并行处理
    # ========================================
    print("\n" + "=" * 50)
    print("阶段三：计算真实数据参考指标（并行处理）")
    print("=" * 50)
    
    # 加载所有原始raw数据用于计算真实参考全局指标
    print("加载真实原始数据并计算意图...")
    
    def _process_raw_file(evaluator, data_dir, raw_file):
        """处理单个raw文件"""
        raw_path = os.path.join(data_dir, raw_file)
        
        # 只加载raw数据
        with open(raw_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        # 构造raw数据的pairs（raw和raw配对，因为我们只需要raw的意图）
        raw_pairs = []
        for idx in range(len(raw_data)):
            raw_dialogues = evaluator._extract_simulator_dialogues(raw_data[idx]['messages'])
            if len(raw_dialogues) > 0:
                raw_pairs.append({
                    'pair_id': idx,
                    'raw': raw_dialogues,
                    'generated': raw_dialogues  # 这里用raw自己，因为我们只需要计算raw的意图
                })
        
        # 对raw数据进行意图分类，并发统一限制为8
        results = evaluator.evaluate_batch_concurrency(raw_pairs, max_workers=12, use_llm=True)
        
        for r in results:
            # 修复索引问题：直接通过pair_id查找对应的pair
            pair = None
            for p in raw_pairs:
                if p['pair_id'] == r['pair_id']:
                    pair = p
                    break
            
            if pair:
                r['raw_dialogues'] = pair['raw']
                r['gen_dialogues'] = pair['raw']  # 保持一致
            else:
                r['raw_dialogues'] = []
                r['gen_dialogues'] = []
        
        return results
    
    raw_reference_results = []
    # 并行处理所有raw文件
    with ThreadPoolExecutor(max_workers=min(12, len(file_pairs))) as executor:
        futures = {executor.submit(_process_raw_file, evaluator, data_dir, raw_file): raw_file 
                  for raw_file, gen_file in file_pairs}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="处理raw文件"):
            try:
                results = future.result()
                raw_reference_results.extend(results)
            except Exception as e:
                raw_file = futures[future]
                print(f"处理raw文件 {raw_file} 时出错: {e}")
    
    print(f"\n真实原始数据共 {len(raw_reference_results)} 组")
    print("计算真实数据的全局指标作为参考基准...")
    
    # 计算真实数据的全局指标作为参考
    reference_metrics = evaluator._compute_global_metrics_fast(raw_reference_results)
    print(f"参考KL散度: {reference_metrics['kl_divergence']:.6f}")
    print(f"参考JS散度: {reference_metrics['js_divergence']:.6f}")
    print(f"参考多样性指标数: {len(reference_metrics['diversity_scores'])}")
    
    # ========================================
    # 阶段四：使用全局指标筛选最终top 1000
    # ========================================
    print("\n" + "=" * 50)
    print("阶段四：基于真实数据指标进行筛选")
    print("=" * 50)
    
    # 用户可选择使用蒙特卡洛或贪心算法
    selection_method = "monte_carlo"  # 可选: "monte_carlo" 或 "greedy"
    
    if selection_method == "monte_carlo":
        # 蒙特卡洛筛选（以真实数据为参考）
        print("使用蒙特卡洛方法，以真实原始数据的全局指标为参考基准")
        top_1000 = evaluator.monte_carlo_selection(
            candidates=refined_results,
            reference=raw_reference_results,  # 使用真实raw数据作为参考
            target_size=1000,
            iterations=200  # 可调整迭代次数
        )
    else:
        # 贪心算法筛选（以真实数据为参考）
        print("使用贪心算法，以真实原始数据的全局指标为参考基准")
        top_1000 = evaluator.greedy_selection(
            candidates=refined_results,
            reference=raw_reference_results,  # 使用真实raw数据作为参考
            target_size=1000
        )
    
    print(f"\n最终选出 {len(top_1000)} 组最佳对话")
    print(f"单对平均得分: {np.mean([r['overall_score'] for r in top_1000]):.2f}")
    
    # 保存结果（优先保证后续JSON能正常生成）
    results_df = pd.DataFrame(top_1000)
    results_path = os.path.join(output_dir, "top_1000_results.xlsx")
    try:
        # 如果本地没有安装 xlsxwriter 会报错，这里捕获后继续后面的 JSON 保存
        results_df.to_excel(results_path, index=False, engine='xlsxwriter')
        print(f"\n结果已保存到: {results_path}")
    except ModuleNotFoundError:
        # 退而求其次，保存为 CSV，避免中断整个流程
        csv_path = os.path.join(output_dir, "top_1000_results.csv")
        results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\n未检测到 xlsxwriter，已改为保存 CSV 文件到: {csv_path}")
    
    # 计算全局指标
    global_metrics = evaluator.compute_global_metrics(top_1000)
    
    # 保存全局指标
    metrics_path = os.path.join(output_dir, "global_metrics.json")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(global_metrics, f, ensure_ascii=False, indent=2)
    print(f"全局指标已保存到: {metrics_path}")
    
    # 提取top 1000的生成对话，保存为新的JSON
    print("\n提取top 1000对话...")
    top_1000_messages = []
    
    # 创建一个映射来跟踪每个源文件的pair_id
    source_file_data = {}
    
    for result in top_1000:
        source_file = result['source_file']
        pair_id = result['pair_id']
        
        # 如果还没有加载该源文件，则加载它
        if source_file not in source_file_data:
            gen_path = os.path.join(data_dir, source_file)
            with open(gen_path, 'r', encoding='utf-8') as f:
                source_file_data[source_file] = json.load(f)
        
        # 获取对应的对话数据
        gen_data = source_file_data[source_file]
        
        # 确保pair_id在有效范围内
        if 0 <= pair_id < len(gen_data):
            top_1000_messages.append(gen_data[pair_id])
        else:
            print(f"警告: pair_id {pair_id} 超出范围，源文件: {source_file}")
    
    # 保存top 1000的message
    top_messages_path = os.path.join(output_dir, "top_1000_messages.json")
    with open(top_messages_path, 'w', encoding='utf-8') as f:
        json.dump(top_1000_messages, f, ensure_ascii=False, indent=2)
    print(f"Top 1000 messages已保存到: {top_messages_path}")
    
    print("\n评测完成！")


if __name__ == '__main__':
    main()
