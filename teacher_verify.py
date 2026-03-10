#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Teacher Model Effectiveness Verification
分析teacher model添加信息的有效性
通过比较teacher prompt和student prompt在gold SID上的概率分布变化
"""

import torch
import torch.nn.functional as F
import csv
import numpy as np
from scipy.stats import entropy
import json
from typing import Any, Dict, List, Tuple
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

class TeacherEffectivenessAnalyzer:
    def __init__(self, model_path: str, tokenizer_path: str, device: str = "cuda"):
        """初始化分析器
        
        Args:
            model_path: 模型路径
            tokenizer_path: tokenizer路径
            device: 运行设备
        """
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            device_map="auto",
        )
        self.model_device = next(self.model.parameters()).device
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        # 确保tokenizer有pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model.eval()
        print(f"Model loaded on {self.model_device}")
    
    def extract_prompt_templates(self, log_file: str) -> Tuple[str, str]:
        """从日志文件中提取teacher和student的prompt模板
        
        Args:
            log_file: 日志文件路径
            
        Returns:
            tuple: (teacher_prompt_template, student_prompt_template)
        """
        # 这里需要根据实际的日志格式来解析
        # 假设日志中包含teacher和student的prompt模板
        teacher_template = ""
        student_template = ""
        
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            for line in lines:
                if "teacher prompt" in line.lower():
                    teacher_template = line.split(":", 1)[1].strip()
                elif "student prompt" in line.lower():
                    student_template = line.split(":", 1)[1].strip()
                    
        except Exception as e:
            print(f"Error reading log file: {e}")
            # 提供默认模板
            teacher_template = "Given user history: {history}\nTeacher reasoning: {reasoning}\nRecommend next item:"
            student_template = "Given user history: {history}\nRecommend next item:"
        
        return teacher_template, student_template
    
    def generate_prompts(self, history: str, gold_sid: str, reasoning: str = "") -> Tuple[str, str]:
        """生成teacher和student的prompt
        
        Args:
            history: 用户历史记录
            gold_sid: 正确的SID
            reasoning: teacher的推理信息
            
        Returns:
            tuple: (teacher_prompt, student_prompt)
        """
        teacher_prompt = f"Given user history: {history}\nTeacher reasoning: {reasoning}\nRecommend next item: {gold_sid}"
        student_prompt = f"Given user history: {history}\nRecommend next item: {gold_sid}"
        
        return teacher_prompt, student_prompt

    def _messages_to_text(self, messages: List[Dict[str, Any]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            add_gen = True
            if len(messages) > 0 and str(messages[-1].get("role", "")) == "assistant" and str(messages[-1].get("content", "")) == "":
                add_gen = False
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_gen)

        parts: List[str] = []
        for m in messages:
            role = str(m.get("role", "user")).strip()
            content = str(m.get("content", ""))
            parts.append(f"{role}:\n{content}")
        return "\n\n".join(parts) + "\n\nassistant:\n"

    def gold_sid_logprob(self, messages: List[Dict[str, Any]], gold_sid: str, max_length: int = 2048) -> Dict[str, float]:
        prompt_text = self._messages_to_text(messages)
        ctx_ids = self.tokenizer(prompt_text, add_special_tokens=False).input_ids
        tgt_ids = self.tokenizer(gold_sid, add_special_tokens=False).input_ids

        if len(tgt_ids) == 0:
            return {"sum_logprob": float("-inf"), "avg_logprob": float("-inf"), "token_count": 0}

        if len(ctx_ids) == 0:
            bos = self.tokenizer.bos_token_id
            if bos is not None:
                ctx_ids = [bos]

        keep = max_length - len(tgt_ids)
        if keep < 2:
            raise ValueError(f"max_length太小：max_length={max_length}, gold_sid_token_len={len(tgt_ids)}")
        if len(ctx_ids) > keep:
            ctx_ids = ctx_ids[-keep:]

        input_ids = torch.tensor([ctx_ids + tgt_ids], device=self.model_device)
        with torch.no_grad():
            logits = self.model(input_ids=input_ids).logits[0]
        logp = F.log_softmax(logits, dim=-1)

        start = len(ctx_ids) - 1
        positions = torch.arange(start, start + len(tgt_ids), device=input_ids.device)
        tgt = torch.tensor(tgt_ids, device=input_ids.device)
        token_logp = logp[positions, tgt]

        sum_logp = float(token_logp.sum().item())
        avg_logp = sum_logp / len(tgt_ids)
        return {"sum_logprob": sum_logp, "avg_logprob": avg_logp, "token_count": float(len(tgt_ids))}

    def compare_on_gold_sid(self, student_messages: List[Dict[str, Any]], teacher_messages: List[Dict[str, Any]], gold_sid: str, max_length: int = 2048) -> Dict[str, float]:
        s = self.gold_sid_logprob(student_messages, gold_sid, max_length=max_length)
        t = self.gold_sid_logprob(teacher_messages, gold_sid, max_length=max_length)
        return {
            "student_sum_logprob": s["sum_logprob"],
            "teacher_sum_logprob": t["sum_logprob"],
            "delta_sum_logprob": t["sum_logprob"] - s["sum_logprob"],
            "student_avg_logprob": s["avg_logprob"],
            "teacher_avg_logprob": t["avg_logprob"],
            "delta_avg_logprob": t["avg_logprob"] - s["avg_logprob"],
            "token_count": s["token_count"],
        }
    
    def get_probability_distribution(self, prompt: str, target_token: str) -> Dict:
        """获取模型在target token上的概率分布
        
        Args:
            prompt: 输入prompt
            target_token: 目标token
            
        Returns:
            dict: 包含概率分布信息的字典
        """
        import re
        
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.model_device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0, -1, :]  # 最后一个位置的logits
            probs = F.softmax(logits, dim=-1)
        
        # 获取target token的概率
        target_id = self.tokenizer.convert_tokens_to_ids(target_token)
        
        # 检查是否是SID token并处理
        if target_id is None and re.match(r'<[abc]_\d+>', target_token):
            print(f"SID token '{target_token}' not in vocabulary, using alternative approach")
            
            # 方法1: 检查token是否被分解编码
            target_encoding = self.tokenizer(target_token, add_special_tokens=False)
            if len(target_encoding['input_ids']) > 0:
                # Token被分解为多个子token，取第一个子token的概率
                first_subtoken_id = target_encoding['input_ids'][0]
                if first_subtoken_id < probs.shape[0]:
                    target_prob = probs[first_subtoken_id].item()
                    print(f"Using first subtoken ID {first_subtoken_id} for probability")
                else:
                    target_prob = 0.0
            else:
                target_prob = 0.0
        elif target_id is not None and target_id < probs.shape[0]:
            target_prob = probs[target_id].item()
        else:
            print(f"Warning: Target token '{target_token}' (ID: {target_id}) not accessible")
            target_prob = 0.0
        
        # 获取top-k概率
        topk_probs, topk_indices = torch.topk(probs, 10)
        topk_tokens = [self.tokenizer.decode([idx]) for idx in topk_indices.cpu().numpy()]
        topk_probs = topk_probs.cpu().numpy()
        
        # 将概率分布转换为numpy数组
        probs_numpy = probs.cpu().numpy()
        
        return {
            'target_prob': target_prob,
            'target_token': target_token,
            'target_id': target_id,
            'topk_tokens': topk_tokens,
            'topk_probs': topk_probs,
            'entropy': entropy(probs_numpy),
            'full_probs': probs_numpy
        }
    
    def compare_distributions(self, teacher_prompt: str, student_prompt: str, gold_sid: str) -> Dict:
        """比较teacher和student的概率分布
        
        Args:
            teacher_prompt: teacher prompt
            student_prompt: student prompt
            gold_sid: 正确的SID
            
        Returns:
            dict: 比较结果
        """
        teacher_stats = self.get_probability_distribution(teacher_prompt, gold_sid)
        student_stats = self.get_probability_distribution(student_prompt, gold_sid)
        
        # 计算KL散度
        kl_div = entropy(teacher_stats['full_probs'], student_stats['full_probs'])
        
        # 计算概率提升
        prob_increase = teacher_stats['target_prob'] - student_stats['target_prob']
        prob_ratio = teacher_stats['target_prob'] / student_stats['target_prob'] if student_stats['target_prob'] > 0 else float('inf')
        
        return {
            'teacher_stats': teacher_stats,
            'student_stats': student_stats,
            'probability_increase': prob_increase,
            'probability_ratio': prob_ratio,
            'kl_divergence': kl_div,
            'entropy_reduction': student_stats['entropy'] - teacher_stats['entropy'],
            'is_effective': prob_increase > 0 and kl_div > 0.1
        }
    
    def analyze_batch(self, data_samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """批量分析多个样本
        
        Args:
            data_samples: 数据样本列表，每个样本包含history, gold_sid, reasoning
            
        Returns:
            list[dict]: 分析结果
        """
        results: List[Dict[str, Any]] = []
        
        for sample in tqdm(data_samples, desc="Analyzing samples"):
            teacher_prompt, student_prompt = self.generate_prompts(
                sample['history'], sample['gold_sid'], sample.get('reasoning', '')
            )
            
            result = self.compare_distributions(teacher_prompt, student_prompt, sample['gold_sid'])
            result['sample'] = sample
            results.append(result)
        
        return results
    
    def visualize_results(self, results: List[Dict[str, Any]], output_path: str = "teacher_effectiveness_analysis.png"):
        """可视化分析结果
        
        Args:
            results: 分析结果列表
            output_path: 输出图像路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        prob_increases = [r["probability_increase"] for r in results]
        kl_divs = [r["kl_divergence"] for r in results]
        is_effective = [r["is_effective"] for r in results]

        # 1. 概率提升分布
        axes[0, 0].hist(prob_increases, bins=30, alpha=0.7, color='skyblue')
        axes[0, 0].axvline(0, color='red', linestyle='--', alpha=0.7)
        axes[0, 0].set_xlabel('Probability Increase')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Probability Increases')

        # 2. KL散度分布
        axes[0, 1].hist(kl_divs, bins=30, alpha=0.7, color='lightgreen')
        axes[0, 1].set_xlabel('KL Divergence')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of KL Divergence')

        # 3. 概率提升 vs KL散度
        axes[1, 0].scatter(prob_increases, kl_divs, alpha=0.6)
        axes[1, 0].set_xlabel('Probability Increase')
        axes[1, 0].set_ylabel('KL Divergence')
        axes[1, 0].set_title('Probability Increase vs KL Divergence')

        # 4. 有效性统计
        effective_count = sum(is_effective)
        ineffective_count = len(is_effective) - effective_count
        axes[1, 1].bar(['Effective', 'Ineffective'], [effective_count, ineffective_count],
                      color=['green', 'red'], alpha=0.7)
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('Teacher Information Effectiveness')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"Visualization saved to {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--max_examples", type=int, default=200)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--output_csv", type=str, default="teacher_verify_results.csv")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    from datasets import load_from_disk

    analyzer = TeacherEffectivenessAnalyzer(args.model_path, args.tokenizer_path, args.device)
    ds = load_from_disk(args.dataset_path)
    if hasattr(ds, "keys") and "train" in ds:
        ds = ds["train"]

    n = min(args.max_examples, len(ds))
    rows: List[Dict[str, Any]] = []
    deltas: List[float] = []

    for i in tqdm(range(n), desc="teacher_verify"):
        ex = ds[i]
        student_messages = ex["prompt"]
        teacher_messages = ex.get("teacher_prompt")
        gold_sid = ex["gold_sid"]
        item_id = ex.get("item_id", "")
        if teacher_messages is None:
            continue

        r = analyzer.compare_on_gold_sid(student_messages, teacher_messages, gold_sid, max_length=args.max_length)
        r.update({"index": i, "item_id": item_id, "gold_sid": gold_sid})
        rows.append(r)
        deltas.append(float(r["delta_avg_logprob"]))

    fieldnames = [
        "index",
        "item_id",
        "gold_sid",
        "token_count",
        "student_sum_logprob",
        "teacher_sum_logprob",
        "delta_sum_logprob",
        "student_avg_logprob",
        "teacher_avg_logprob",
        "delta_avg_logprob",
    ]

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    if len(deltas) == 0:
        print("No valid examples.")
        return

    mean_delta = sum(deltas) / len(deltas)
    pos_ratio = sum(1 for d in deltas if d > 0) / len(deltas)
    print(f"examples={len(deltas)} mean_delta_avg_logprob={mean_delta:.6f} pos_ratio={pos_ratio:.4f} output={args.output_csv}")

if __name__ == "__main__":
    main()