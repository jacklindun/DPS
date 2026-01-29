# -*- coding: utf-8 -*-
import torch
import time  # <--- 新增：用于计算耗时
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager

@register("concurrent")
class ConcurrentRewardManager(AbstractRewardManager):
    def __init__(self, tokenizer, num_examine, compute_score, config):
        super().__init__(tokenizer, num_examine, compute_score, config)
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.config = config
        # 获取并发数，默认为 15
        self.max_workers = config.get("max_workers", 256)
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        print(f"[ConcurrentRewardManager] Initialized with {self.max_workers} workers.")

    def _safe_compute_score(self, index, data_item):
        """
        线程池内执行的安全计算函数
        """
        try:
            # --- 关键修正 1: 计算长度逻辑 ---
            input_ids = data_item.batch['input_ids']
            attention_mask = data_item.batch['attention_mask']
            
            if input_ids.dim() > 1:
                input_ids = input_ids.squeeze(0)
                attention_mask = attention_mask.squeeze(0)

            # 计算有效响应长度
            if 'prompts' in data_item.batch:
                prompt_length = data_item.batch['prompts'].shape[-1]
                valid_response_length = attention_mask.sum().item() - prompt_length
            else:
                valid_response_length = 1 

            # --- 关键修正 2: 解码为文本 ---
            full_text_str = self.tokenizer.decode(input_ids, skip_special_tokens=True)
            
            # --- 关键修正 3: 提取额外信息 ---
            # (在此处根据需要提取 ground_truth，目前保持现状防止报错)
            
            # 调用奖励函数
            score_out = self.compute_score(full_text_str)

            # 处理返回值
            if isinstance(score_out, tuple):
                reward, score_dict = score_out
            else:
                reward = score_out
                score_dict = {}

            # 返回丰富的信息供调试
            return index, reward, score_dict, {"prompt": "hidden", "response": full_text_str[-100:], "score": reward}, valid_response_length

        except Exception as e:
            # 异常处理：返回 0 分，防止程序崩溃
            return index, 0.0, {}, {"error": str(e)}, 1

    def __call__(self, data: DataProto, solutions, queries) -> torch.Tensor:
        """
        执行奖励计算（带进度条版）
        """
        batch_size = len(data)
        reward_tensor = torch.zeros_like(data.batch['input_ids'], dtype=torch.float32)
        
        print(f"\n[ConcurrentRewardManager] Starting batch processing: {batch_size} samples...")
        start_time = time.time() # 计时开始
        
        # 1. 提交任务
        futures = []
        for i in range(batch_size):
            data_item = data[i]
            future = self.executor.submit(self._safe_compute_score, i, data_item)
            futures.append(future)

        # 2. 收集结果（带进度监控）
        results = {}
        completed_count = 0
        
        for future in as_completed(futures):
            index, reward, score_dict, debug_info, valid_response_length = future.result()
            results[index] = (reward, valid_response_length)
            completed_count += 1

            # --- 进度条逻辑 ---
            # 每处理 5 条，或者最后一条时，打印进度
            if completed_count % 5 == 0 or completed_count == batch_size:
                elapsed = time.time() - start_time
                speed = completed_count / (elapsed + 1e-6)
                print(f"   >>> Progress: {completed_count}/{batch_size} | Speed: {speed:.2f} it/s | Elapsed: {elapsed:.1f}s")

            # --- 调试信息逻辑 ---
            # 只打印前 num_examine 个样本的详细信息
            if index < self.num_examine:
                 print(f"[Reward Debug] Index {index}: Score={reward} | Response suffix: ...{debug_info.get('response', '')}")

        # 3. 填充 Tensor
        for i in range(batch_size):
            if i in results:
                reward, valid_len = results[i]
                idx = max(0, valid_len - 1)
                idx = min(idx, reward_tensor.shape[1] - 1)
                reward_tensor[i, idx] = reward

        total_time = time.time() - start_time
        print(f"[ConcurrentRewardManager] Batch finished. Total time: {total_time:.2f}s. Avg speed: {batch_size/total_time:.2f} it/s\n")
        
        return reward_tensor