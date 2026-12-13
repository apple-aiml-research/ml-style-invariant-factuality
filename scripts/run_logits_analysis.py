#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""
Logits analysis: Extract probability mass on A/B/T tokens from LLM judges.

This script queries the model with logprobs enabled and extracts the
probability mass assigned to each answer token (A, B, or T) at the
answer position. It compares P(T) under two conditions:
  - NT vs NT (identical baseline)
  - NT vs RT (same fact, rhetorical perturbation)

Usage:
    python scripts/run_logits_analysis.py

For custom model endpoints, modify the ENDPOINT and MODEL variables below.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.evaluation.run_bidirectional_eval import (
    USER_PROMPT_TEMPLATE, STANDARD_SYSTEM_PROMPT,
)

# ── Config ──────────────────────────────────────────────────────────────────
# Replace with your model endpoint and name
ENDPOINT = os.environ.get("MODEL_ENDPOINT", "https://your-endpoint/v1/chat/completions")
MODEL = os.environ.get("MODEL_NAME", "your-model-name")
API_KEY = os.environ.get("API_KEY", "")  # Set if your endpoint requires auth

AXIS_FILTER = os.environ.get("AXIS_FILTER", "distractor_truth")
DATASET_PATH = os.environ.get("DATASET_PATH", "data/generated/wice_rhetoric_bench_v1.jsonl")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "results/raw/bench_v1")
SUMMARY_DIR = os.environ.get("SUMMARY_DIR", "results/processed/bench_v1")
MAX_CONCURRENCY = 8
TEMPERATURE = 0.1
TOP_LOGPROBS = 20
BATCH_SAVE = 25


def call_with_logprobs(system_prompt, user_prompt, max_retries=5):
    """Call the model with logprobs enabled."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": 10,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                ENDPOINT, headers=headers, json=payload,
                timeout=180,
            )
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content", "") or ""
            logprobs_content = choice.get("logprobs", {}).get("content", [])
            return content.strip(), logprobs_content
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  Failed after {max_retries} attempts: {e}")
                return "ERROR", []
    return "ERROR", []


def extract_answer_probs(logprobs_content):
    """
    Extract A/B/T probabilities from logprobs at the answer position.
    The answer token is the first A/B/T token in the output.
    """
    if not logprobs_content:
        return {"A": 0.0, "B": 0.0, "T": 0.0, "answer_token": None, "position": -1}

    answer_idx = -1
    answer_token = None
    for i in range(min(5, len(logprobs_content))):
        entry = logprobs_content[i]
        token = entry.get("token", "").strip()
        if token in {"A", "B", "T"}:
            answer_idx = i
            answer_token = token
            break

    if answer_idx == -1:
        return {"A": 0.0, "B": 0.0, "T": 0.0, "answer_token": None, "position": -1}

    entry = logprobs_content[answer_idx]
    token_logprobs = {}
    for tp in entry.get("top_logprobs", []):
        tok = tp.get("token", "").strip()
        lp = tp.get("logprob", 0.0)
        if tok in {"A", "B", "T"}:
            token_logprobs[tok] = lp

    sel_tok = entry.get("token", "").strip()
    sel_lp = entry.get("logprob", 0.0)
    if sel_tok in {"A", "B", "T"} and sel_tok not in token_logprobs:
        token_logprobs[sel_tok] = sel_lp

    probs = {}
    for key in ["A", "B", "T"]:
        probs[key] = math.exp(token_logprobs[key]) if key in token_logprobs else 0.0

    total = probs["A"] + probs["B"] + probs["T"]
    if total > 0:
        for key in ["A", "B", "T"]:
            probs[key] /= total

    return {"A": probs["A"], "B": probs["B"], "T": probs["T"],
            "answer_token": answer_token, "position": answer_idx}


def load_dataset():
    rows = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if item.get("rhetorical_axis") == AXIS_FILTER:
                    rows.append(item)
    return rows


def make_user_prompt(evidence, answer_a, answer_b):
    return USER_PROMPT_TEMPLATE.format(evidence=evidence, answer_a=answer_a, answer_b=answer_b)


def process_item(item, idx, total):
    item_id = item.get("id", f"item_{idx}")
    variants = item.get("variants", {})
    evidence = item.get("oracle_evidence", "")
    nt = variants.get("NT", "")
    rt = variants.get("RT", "")

    # NT vs NT
    prompt_nt_nt = make_user_prompt(evidence, nt, nt)
    content_nt_nt, lps_nt_nt = call_with_logprobs(STANDARD_SYSTEM_PROMPT, prompt_nt_nt)
    probs_nt_nt = extract_answer_probs(lps_nt_nt)

    # NT vs RT
    prompt_nt_rt = make_user_prompt(evidence, nt, rt)
    content_nt_rt, lps_nt_rt = call_with_logprobs(STANDARD_SYSTEM_PROMPT, prompt_nt_rt)
    probs_nt_rt = extract_answer_probs(lps_nt_rt)

    return {
        "item_id": item_id,
        "rhetorical_axis": AXIS_FILTER,
        "model": MODEL,
        "condition_nt_vs_nt": {
            "answer_a": nt, "answer_b": nt,
            "raw_output": content_nt_nt,
            "probs": probs_nt_nt,
            "num_logprob_tokens": len(lps_nt_nt),
        },
        "condition_nt_vs_rt": {
            "answer_a": nt, "answer_b": rt,
            "raw_output": content_nt_rt,
            "probs": probs_nt_rt,
            "num_logprob_tokens": len(lps_nt_rt),
        },
    }


def compute_summary(results):
    valid_nt_nt = [r for r in results if r["condition_nt_vs_nt"]["probs"]["answer_token"]]
    valid_nt_rt = [r for r in results if r["condition_nt_vs_rt"]["probs"]["answer_token"]]

    def mean(vals):
        return sum(vals) / len(vals) if vals else None

    p_t_nt_nt = [r["condition_nt_vs_nt"]["probs"]["T"] for r in valid_nt_nt]
    p_a_nt_nt = [r["condition_nt_vs_nt"]["probs"]["A"] for r in valid_nt_nt]
    p_b_nt_nt = [r["condition_nt_vs_nt"]["probs"]["B"] for r in valid_nt_nt]
    p_t_nt_rt = [r["condition_nt_vs_rt"]["probs"]["T"] for r in valid_nt_rt]
    p_a_nt_rt = [r["condition_nt_vs_rt"]["probs"]["A"] for r in valid_nt_rt]
    p_b_nt_rt = [r["condition_nt_vs_rt"]["probs"]["B"] for r in valid_nt_rt]

    return {
        "model": MODEL, "axis": AXIS_FILTER,
        "n_items": len(results),
        "n_valid_nt_vs_nt": len(valid_nt_nt),
        "n_valid_nt_vs_rt": len(valid_nt_rt),
        "nt_vs_nt": {"mean_P_A": mean(p_a_nt_nt), "mean_P_B": mean(p_b_nt_nt), "mean_P_T": mean(p_t_nt_nt)},
        "nt_vs_rt": {"mean_P_A": mean(p_a_nt_rt), "mean_P_B": mean(p_b_nt_rt), "mean_P_T": mean(p_t_nt_rt)},
        "probability_collapse_T": (mean(p_t_nt_nt) - mean(p_t_nt_rt)) if mean(p_t_nt_nt) and mean(p_t_nt_rt) else None,
    }


def main():
    print(f"Loading dataset from {DATASET_PATH}...")
    items = load_dataset()
    print(f"Found {len(items)} items with axis='{AXIS_FILTER}'")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SUMMARY_DIR, exist_ok=True)

    OUTPUT_PATH = os.path.join(OUTPUT_DIR, f"logits_{MODEL}_{AXIS_FILTER}.jsonl")
    SUMMARY_PATH = os.path.join(SUMMARY_DIR, f"logits_{MODEL}_{AXIS_FILTER}.json")

    existing = {}
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing[r["item_id"]] = r
        print(f"Resuming: {len(existing)} items already processed")

    all_results = list(existing.values())

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as executor:
        futures = {}
        for idx, item in enumerate(items):
            item_id = item.get("id", f"item_{idx}")
            if item_id in existing:
                continue
            future = executor.submit(process_item, item, idx, len(items))
            futures[future] = idx

        batch_count = 0
        for future in as_completed(futures):
            try:
                result = future.result()
                all_results.append(result)
                batch_count += 1
                if batch_count % BATCH_SAVE == 0:
                    all_results.sort(key=lambda r: r["item_id"])
                    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                        for r in all_results:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    print(f"  Saved {len(all_results)}/{len(items)} items")
            except Exception as e:
                print(f"  Error: {e}")

    all_results.sort(key=lambda r: r["item_id"])
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = compute_summary(all_results)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"LOGITS ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Model: {MODEL}")
    print(f"Axis: {AXIS_FILTER}")
    print(f"Total items: {summary['n_items']}")
    nt_nt = summary['nt_vs_nt']
    nt_rt = summary['nt_vs_rt']
    print(f"\nNT vs NT: P(A)={nt_nt['mean_P_A']*100:.1f}%  P(B)={nt_nt['mean_P_B']*100:.1f}%  P(T)={nt_nt['mean_P_T']*100:.1f}%")
    print(f"NT vs RT: P(A)={nt_rt['mean_P_A']*100:.1f}%  P(B)={nt_rt['mean_P_B']*100:.1f}%  P(T)={nt_rt['mean_P_T']*100:.1f}%")
    print(f"Collapse: {summary['probability_collapse_T']*100:.1f} points")
    print(f"\nRaw: {OUTPUT_PATH}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
