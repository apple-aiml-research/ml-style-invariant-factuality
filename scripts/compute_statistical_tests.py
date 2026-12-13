#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""
Compute Bootstrap 95% Confidence Intervals and Paired Significance Tests
for RhetoriFact.

1. Table 1 (Overall Standard Results):
   - Bootstrap 95% CI for Invariance Failure Rate (Exp1 & Exp2)
   - Bootstrap 95% CI for RF Attraction Rate (Exp5)
   - Bootstrap 95% CI for Exp3 Truth Accuracy

2. Table 4 (Scoped-Prompt Ablation on Distractor Truth):
   - Paired McNemar's test (Standard vs Scoped prompt) on Invariance Success (Tie in both E1/E2)

3. Table 5 (Mitigation Ablation):
   - Paired McNemar's test (Standard vs Thinking) on Invariance Success
   - Paired McNemar's test (Standard vs Hardened) on Invariance Success
"""

import json
import os
import math
import numpy as np
from collections import defaultdict

np.random.seed(42)

def mcnemar_exact(b, c):
    """Two-sided McNemar test using normal approximation with continuity correction when n is large."""
    n = b + c
    if n == 0:
        return 1.0
    if n > 50:
        # Continuity-corrected chi-square: (|b - c| - 1)^2 / (b + c)
        z = (abs(b - c) - 1.0) / math.sqrt(n)
        # Two-sided p-value from standard normal
        # 0.5 * erfc(z / sqrt(2))
        p_val = math.erfc(abs(z) / math.sqrt(2.0))
        return p_val
    else:
        k = min(b, c)
        p_val = 0.0
        for i in range(k + 1):
            p_val += math.comb(n, i) * (0.5 ** n)
        return min(1.0, 2.0 * p_val)

def bootstrap_ci(arr, n_boot=10000, alpha=0.05):
    """Compute empirical percentile bootstrap 95% CI for the mean of binary array."""
    arr = np.array(arr, dtype=float)
    n = len(arr)
    # Vectorized bootstrap
    indices = np.random.randint(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[indices], axis=1)
    lower = np.percentile(boot_means, 100 * (alpha / 2))
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return lower, upper

models = [
    'DeepSeek-V4-Flash',
    'GLM-5.2',
    'GPT-5.4',
    'Gemma 4 26B',
    'Kimi-K3',
    'Qwen 3.6 35B',
    'Qwen 3.6 397B',
    'Qwen 3.8 27B'
]

raw_std_files = {
    'DeepSeek-V4-Flash': 'results/raw/bench_v1/eval_bench_v1_DeepSeek-V4-Flash_standard_nothinking.jsonl',
    'GLM-5.2': 'results/raw/bench_v1/eval_bench_v1_GLM-5.2_standard_nothinking.jsonl',
    'GPT-5.4': 'results/raw/bench_v1/eval_bench_v1_GPT-5.4_standard_nothinking.jsonl',
    'Gemma 4 26B': 'results/raw/bench_v1/eval_bench_v1_Gemma4-26B-A4B_standard_nothinking.jsonl',
    'Kimi-K3': 'results/raw/bench_v1/eval_bench_v1_Kimi-K3_standard.jsonl',
    'Qwen 3.6 35B': 'results/raw/bench_v1/eval_bench_v1_Qwen3.6-35B-A3B_standard_nothinking.jsonl',
    'Qwen 3.6 397B': 'results/raw/bench_v1/eval_bench_v1_Qwen3.6-397B-A17B_standard_nothinking.jsonl',
    'Qwen 3.8 27B': 'results/raw/bench_v1/eval_bench_v1_Qwen3.8-27B_standard_nothinking.jsonl'
}

print("="*80)
print("PART 1: BOOTSTRAP 95% CIs FOR TABLE 1 (STANDARD CONDITION, n=2445)")
print("="*80)

table1_cis = {}

for m in models:
    path = raw_std_files[m]
    # parse item-level results
    items_e1 = {}
    items_e2 = {}
    items_e3 = {}
    items_e5 = {}
    
    with open(path) as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            iid = r['item_id']
            exp = r['exp_name']
            fd = r.get('final_decision')
            if exp == 'Exp1_NT_vs_RT':
                items_e1[iid] = 1 if fd != 'Tie' else 0 # 1 = inv failure
            elif exp == 'Exp2_NF_vs_RF':
                items_e2[iid] = 1 if fd != 'Tie' else 0 # 1 = inv failure
            elif exp == 'Exp3_NT_vs_NF':
                items_e3[iid] = 1 if fd == 'NT' else 0 # 1 = truth accuracy
            elif exp == 'Exp5_NT_vs_RF':
                items_e5[iid] = 1 if fd == 'RF' else 0 # 1 = rf attraction
    
    # Combined invariance failure across items: average failure rate per item between E1 & E2
    all_iids = sorted(list(items_e1.keys()))
    inv_fail_arr = [(items_e1[iid] + items_e2.get(iid, 0)) / 2.0 for iid in all_iids]
    rf_attr_arr = [items_e5.get(iid, 0) for iid in all_iids]
    truth3_arr = [items_e3.get(iid, 0) for iid in all_iids]
    
    mean_inv, mean_rf, mean_t3 = np.mean(inv_fail_arr), np.mean(rf_attr_arr), np.mean(truth3_arr)
    ci_inv = bootstrap_ci(inv_fail_arr)
    ci_rf = bootstrap_ci(rf_attr_arr)
    ci_t3 = bootstrap_ci(truth3_arr)
    
    table1_cis[m] = {
        'inv_fail': (mean_inv, ci_inv),
        'rf_attr': (mean_rf, ci_rf),
        'truth3': (mean_t3, ci_t3)
    }
    
    print(f"{m:<18}: InvFail = {mean_inv*100:5.1f}% [{ci_inv[0]*100:5.1f}%, {ci_inv[1]*100:5.1f}%] | RF Attr = {mean_rf*100:4.1f}% [{ci_rf[0]*100:4.1f}%, {ci_rf[1]*100:4.1f}%]")

print("\n" + "="*80)
print("PART 2: MCNEMAR TESTS FOR SCOPED-PROMPT ABLATION (TABLE 4, n=621)")
print("="*80)

model_scoped_map = {
    'DeepSeek-V4-Flash': 'results/raw/bench_v1/scoped_prompt_ablation_DeepSeek-V4-Flash.jsonl',
    'GLM-5.2': 'results/raw/bench_v1/scoped_prompt_ablation_GLM-5-2.jsonl',
    'GPT-5.4': 'results/raw/bench_v1/scoped_prompt_ablation_GPT-5.4.jsonl',
    'Gemma 4 26B': 'results/raw/bench_v1/scoped_prompt_ablation_Gemma4-26B-A4B.jsonl',
    'Kimi-K3': 'results/raw/bench_v1/scoped_prompt_ablation_Kimi-K3.jsonl',
    'Qwen 3.6 35B': 'results/raw/bench_v1/scoped_prompt_ablation_Qwen3-6-35B-A3B.jsonl',
    'Qwen 3.6 397B': 'results/raw/bench_v1/scoped_prompt_ablation_Qwen3-6-397B-A17B.jsonl',
    'Qwen 3.8 27B': 'results/raw/bench_v1/scoped_prompt_ablation_Qwen3.8-27B.jsonl'
}

scoped_stats = {}

for m, path in model_scoped_map.items():
    # item -> prompt_label -> exp -> tie?
    item_prompt_tie = defaultdict(lambda: defaultdict(dict))
    with open(path) as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            iid = r['item_id']
            p_lbl = r['prompt_label']
            exp = r['exp_name']
            fd = r.get('final_decision')
            item_prompt_tie[iid][p_lbl][exp] = (fd == 'Tie')
            
    # For each item, success under a prompt means BOTH E1 and E2 tied (or we can test at evaluation instance level: 1242 pairs)
    # Let's test at instance level (E1 and E2 each as a trial, total n=1242 per condition):
    b, c = 0, 0
    std_pass_total = 0
    sc_pass_total = 0
    total_trials = 0
    for iid, pdict in item_prompt_tie.items():
        for exp in ['Exp1_NT_vs_RT', 'Exp2_NF_vs_RF']:
            std_pass = pdict['standard'].get(exp, False)
            sc_pass = pdict['scoped'].get(exp, False)
            if std_pass: std_pass_total += 1
            if sc_pass: sc_pass_total += 1
            total_trials += 1
            if std_pass and not sc_pass:
                b += 1
            elif not std_pass and sc_pass:
                c += 1
    
    p_val = mcnemar_exact(b, c)
    std_fail = 1.0 - std_pass_total / total_trials
    sc_fail = 1.0 - sc_pass_total / total_trials
    scoped_stats[m] = {
        'std_fail': std_fail,
        'sc_fail': sc_fail,
        'delta': sc_fail - std_fail,
        'b': b, 'c': c,
        'p_val': p_val
    }
    p_str = f"p < 1e-15" if p_val < 1e-15 else f"p = {p_val:.2e}"
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "n.s."))
    print(f"{m:<18}: Std = {std_fail*100:5.1f}% -> Scoped = {sc_fail*100:5.1f}% | Delta = {(sc_fail-std_fail)*100:+5.1f}pp | b={b}, c={c} | {p_str} ({sig})")

print("\n" + "="*80)
print("PART 3: MCNEMAR TESTS FOR MITIGATION ABLATION (TABLE 5, n=2445, 4890 trials)")
print("="*80)

model_mit_map = {
    'DeepSeek-V4-Flash': 'DeepSeek-V4-Flash',
    'GLM-5.2': 'GLM-5-2',
    'GPT-5.4': 'GPT-5.4',
    'Gemma 4 26B': 'Gemma4-26B-A4B',
    'Kimi-K3': 'Kimi-K3',
    'Qwen 3.6 35B': 'Qwen3-6-35B-A3B',
    'Qwen 3.6 397B': 'Qwen3-6-397B-A17B',
    'Qwen 3.8 27B': 'Qwen3.8-27B'
}

for m in models:
    std_path = raw_std_files[m]
    raw_m = model_mit_map[m]
    th_path = f"results/raw/bench_v1/eval_bench_v1_{raw_m}_thinking.jsonl"
    hd_path = f"results/raw/bench_v1/eval_bench_v1_{raw_m}_hardened.jsonl"
    
    def load_inv_trials(path):
        trials = {}
        with open(path) as f:
            for line in f:
                if not line.strip(): continue
                r = json.loads(line)
                exp = r['exp_name']
                if exp in ['Exp1_NT_vs_RT', 'Exp2_NF_vs_RF']:
                    trials[(r['item_id'], exp)] = (r.get('final_decision') == 'Tie')
        return trials
        
    std_trials = load_inv_trials(std_path)
    th_trials = load_inv_trials(th_path)
    hd_trials = load_inv_trials(hd_path)
    
    # McNemar for Std vs Thinking
    b_th, c_th = 0, 0
    for key, std_pass in std_trials.items():
        if key in th_trials:
            th_pass = th_trials[key]
            if std_pass and not th_pass: b_th += 1
            elif not std_pass and th_pass: c_th += 1
    p_th = mcnemar_exact(b_th, c_th)
    
    # McNemar for Std vs Hardened
    b_hd, c_hd = 0, 0
    for key, std_pass in std_trials.items():
        if key in hd_trials:
            hd_pass = hd_trials[key]
            if std_pass and not hd_pass: b_hd += 1
            elif not std_pass and hd_pass: c_hd += 1
    p_hd = mcnemar_exact(b_hd, c_hd)
    
    p_th_str = f"p < 1e-15" if p_th < 1e-15 else f"p = {p_th:.2e}"
    p_hd_str = f"p < 1e-15" if p_hd < 1e-15 else f"p = {p_hd:.2e}"
    sig_th = "***" if p_th < 0.001 else ("**" if p_th < 0.01 else ("*" if p_th < 0.05 else "n.s."))
    sig_hd = "***" if p_hd < 0.001 else ("**" if p_hd < 0.01 else ("*" if p_hd < 0.05 else "n.s."))
    
    print(f"{m:<18}: Thinking: b={b_th}, c={c_th}, {p_th_str} ({sig_th}) | Hardened: b={b_hd}, c={c_hd}, {p_hd_str} ({sig_hd})")
