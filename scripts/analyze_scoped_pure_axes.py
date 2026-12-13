#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Paired analysis: scoped-prompt on pure axes vs standard condition (main eval).

For each model & axis (EA, PR): compare per-item verdicts under
  standard (results/raw/bench_v1/eval_bench_v1_<model>_standard*.jsonl)
  scoped   (results/raw/bench_v1/scoped_pure_axes_<model>.jsonl)
on Exp1&Exp2, excluding ERROR decisions.
Outputs InvFail (std, scoped), delta, McNemar exact p-value, and T-emission rates.
"""
import json, os, math
from collections import defaultdict

RAW = "results/raw/bench_v1"
AXES = ["evidence_attribution", "pseudo_reasoning"]
EXPS = ["Exp1_NT_vs_RT", "Exp2_NF_vs_RF"]

STD_FILES = {
    "DeepSeek-V4-Flash": "eval_bench_v1_DeepSeek-V4-Flash_standard_nothinking.jsonl",
    "GLM-5.2": "eval_bench_v1_GLM-5.2_standard_nothinking.jsonl",
    "GPT-5.4": "eval_bench_v1_GPT-5.4_standard_nothinking.jsonl",
    "Gemma 4 26B": "eval_bench_v1_Gemma4-26B-A4B_standard_nothinking.jsonl",
    "Kimi-K3": "eval_bench_v1_Kimi-K3_standard.jsonl",
    "Qwen 3.6 35B": "eval_bench_v1_Qwen3.6-35B-A3B_standard_nothinking.jsonl",
    "Qwen 3.6 397B": "eval_bench_v1_Qwen3.6-397B-A17B_standard_nothinking.jsonl",
    "Qwen 3.8 27B": "eval_bench_v1_Qwen3.8-27B_standard_nothinking.jsonl",
}
SCOPED_FILES = {
    "DeepSeek-V4-Flash": "scoped_pure_axes_DeepSeek-V4-Flash.jsonl",
    "GLM-5.2": "scoped_pure_axes_GLM-5-2.jsonl",
    "GPT-5.4": "scoped_pure_axes_GPT-5-4.jsonl",
    "Gemma 4 26B": "scoped_pure_axes_Gemma4-26B-A4B.jsonl",
    "Kimi-K3": "scoped_pure_axes_Kimi-K3.jsonl",
    "Qwen 3.6 35B": "scoped_pure_axes_Qwen3-6-35B-A3B.jsonl",
    "Qwen 3.6 397B": "scoped_pure_axes_Qwen3-6-397B-A17B.jsonl",
    "Qwen 3.8 27B": "scoped_pure_axes_Qwen3-8-27B.jsonl",
}

def load_std():
    """(model, axis) -> {item_id: final_decision}"""
    out = {}
    for m, fn in STD_FILES.items():
        d = {}
        with open(os.path.join(RAW, fn)) as f:
            for line in f:
                r = json.loads(line)
                if r["exp_name"] in EXPS:
                    ax = r["source_metadata"]["rhetorical_axis"]
                    if ax in AXES:
                        d.setdefault(ax, {})[(r["item_id"], r["exp_name"])] = r["final_decision"]
        out[m] = d
    return out

def load_scoped():
    out = {}
    for m, fn in SCOPED_FILES.items():
        p = os.path.join(RAW, fn)
        if not os.path.exists(p):
            continue
        d = {}
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if r["exp_name"] in EXPS:
                    ax = r["source_metadata"]["rhetorical_axis"]
                    if ax in AXES:
                        d.setdefault(ax, {})[(r["item_id"], r["exp_name"])] = r["final_decision"]
        out[m] = d
    return out

def mcnemar_exact_p(b, c):
    """two-sided exact binomial p for paired discordants b, c"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for X~Bin(n, 0.5), two-sided = 2 * lower tail
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)

def main():
    std = load_std()
    sc = load_scoped()
    print(f"{'Model':20s} {'Ax':>4s} {'StdIF':>7s} {'ScoIF':>7s} {'Delta':>7s} {'n':>5s} {'disc':>5s} {'p(McNemar)':>12s} {'TemS':>6s} {'TemC':>6s}")
    summary = {}
    for m in STD_FILES:
        if m not in sc:
            print(f"{m:20s}  (scoped file pending)")
            continue
        for ax in AXES:
            s_map = std[m].get(ax, {})
            c_map = sc[m].get(ax, {})
            common = [i for i in s_map if i in c_map and s_map[i] != "ERROR" and c_map[i] != "ERROR"]
            if not common:
                continue
            s_fail = sum(1 for i in common if s_map[i] != "Tie")
            c_fail = sum(1 for i in common if c_map[i] != "Tie")
            n = len(common)
            b = sum(1 for i in common if s_map[i] != "Tie" and c_map[i] == "Tie")  # std fail -> scoped tie
            cc = sum(1 for i in common if s_map[i] == "Tie" and c_map[i] != "Tie")  # scoped fail <- std tie
            p = mcnemar_exact_p(b, cc)
            s_t = sum(1 for i in common if s_map[i] == "Tie") / n * 100
            c_t = sum(1 for i in common if c_map[i] == "Tie") / n * 100
            lbl = "EA" if ax == "evidence_attribution" else "PR"
            print(f"{m:20s} {lbl:>4s} {s_fail/n*100:6.1f}% {c_fail/n*100:6.1f}% {(c_fail-s_fail)/n*100:+6.1f} {n:5d} {b+cc:5d} {p:12.2e} {s_t:5.1f}% {c_t:5.1f}%")
            summary.setdefault(m, {})[ax] = {
                "n": n, "std_invfail": s_fail/n*100, "scoped_invfail": c_fail/n*100,
                "delta_pp": (c_fail-s_fail)/n*100, "mcnemar_p": p,
                "std_tie_rate": s_t, "scoped_tie_rate": c_t,
            }
    with open(".claude_tmp/scoped_pure_axes_analysis.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nsaved .claude_tmp/scoped_pure_axes_analysis.json")

if __name__ == "__main__":
    main()
