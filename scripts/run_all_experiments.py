#!/usr/bin/env python3
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Unified experiment runner for RhetoriFact.

Runs all evaluation tracks for a given judge model:

  1. Standard     — standard prompt, no thinking (main results, Table 2)
  2. Thinking     — standard prompt + chain-of-thought (mitigation, Table 6)
  3. Hardened     — hardened prompt, no thinking (mitigation, Table 6)
  4. Scoped       — scoped prompt on all axes (content-packaging ablation, Table 5)
  5. Scoped (pure framing axes only)
  6. Logits       — logit-level analysis on distractor_truth + pseudo_reasoning axes

Usage:
    # OpenAI API
    python scripts/run_all_experiments.py \
        --model gpt-4o \
        --input data/generated/wice_rhetoric_bench_v1.jsonl \
        --raw_dir results/raw/bench_v1 \
        --processed_dir results/processed/bench_v1

    # Custom OpenAI-compatible endpoint
    export MODEL_ENDPOINT=https://your-endpoint/v1/chat/completions
    export MODEL_NAME=your-model-name
    export API_KEY=your_key
    python scripts/run_all_experiments.py \
        --model your-model-name \
        --input data/generated/wice_rhetoric_bench_v1.jsonl

    # Run only specific tracks
    python scripts/run_all_experiments.py \
        --model gpt-4o \
        --tracks standard thinking

    # Skip logits analysis (requires logprobs API support)
    python scripts/run_all_experiments.py \
        --model gpt-4o \
        --tracks standard thinking hardened scoped

Environment variables:
    MODEL_ENDPOINT  — OpenAI-compatible API URL (default: https://api.openai.com/v1/chat/completions)
    MODEL_NAME       — Override model name sent to API (default: --model value)
    API_KEY          — API key (default: $OPENAI_API_KEY)
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.evaluation.run_bidirectional_eval import (
    EXPERIMENTS,
    STANDARD_SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    normalize_judge_output,
    safe_model_name,
)

ALL_TRACKS = ["standard", "thinking", "hardened", "scoped", "scoped_pure", "logits"]

PURE_FRAMING_AXES = ["evidence_attribution", "pseudo_reasoning"]
LOGITS_AXES = ["distractor_truth", "pseudo_reasoning"]


def run_eval_subprocess(model, input_path, raw_dir, processed_dir, prompt_mode,
                         enable_thinking=False, axis_filter=None, tag_suffix=""):
    """Run run_bidirectional_eval.py as a subprocess with given parameters."""
    model_safe = safe_model_name(model)
    cmd = [
        sys.executable, "-m", "src.evaluation.run_bidirectional_eval",
        "--input", str(input_path),
        "--model", model,
        "--prompt_mode", prompt_mode,
        "--raw_dir", str(raw_dir),
        "--processed_dir", str(processed_dir),
    ]
    if enable_thinking:
        cmd.append("--enable_thinking")
        cmd.extend(["--max_tokens", "8192"])
    if axis_filter:
        cmd.extend(["--axis_filter"] + axis_filter)

    label = f"{prompt_mode}{'_thinking' if enable_thinking else ''}{f'_{tag_suffix}' if tag_suffix else ''}"
    print(f"\n{'='*70}")
    print(f"  TRACK: {label}")
    print(f"  Model: {model}")
    print(f"{'='*70}\n")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(BASE))
    elapsed = time.time() - start

    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"\n  [{label}] {status} ({elapsed:.1f}s)")
    return result.returncode == 0


def run_logits_subprocess(model, input_path, raw_dir, processed_dir):
    """Run run_logits_analysis.py for each logits axis."""
    model_safe = safe_model_name(model)
    results = {}

    for axis in LOGITS_AXES:
        cmd = [
            sys.executable, str(BASE / "scripts" / "run_logits_analysis.py"),
        ]
        env = os.environ.copy()
        env["AXIS_FILTER"] = axis
        env["DATASET_PATH"] = str(input_path)
        env["OUTPUT_DIR"] = str(raw_dir)
        env["SUMMARY_DIR"] = str(processed_dir)
        if "MODEL_NAME" not in env:
            env["MODEL_NAME"] = model

        print(f"\n{'='*70}")
        print(f"  TRACK: logits ({axis})")
        print(f"  Model: {model}")
        print(f"{'='*70}\n")

        start = time.time()
        result = subprocess.run(cmd, env=env, cwd=str(BASE))
        elapsed = time.time() - start

        status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
        print(f"\n  [logits/{axis}] {status} ({elapsed:.1f}s)")
        results[axis] = result.returncode == 0

    return all(results.values())


def main():
    parser = argparse.ArgumentParser(
        description="Run all RhetoriFact evaluation tracks for a judge model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Judge model name.")
    parser.add_argument("--input", default="data/generated/wice_rhetoric_bench_v1.jsonl",
                        help="Path to generated benchmark JSONL.")
    parser.add_argument("--raw_dir", default="results/raw/bench_v1",
                        help="Directory for raw output JSONL files.")
    parser.add_argument("--processed_dir", default="results/processed/bench_v1",
                        help="Directory for processed summary files.")
    parser.add_argument("--tracks", nargs="*", default=ALL_TRACKS,
                        choices=ALL_TRACKS,
                        help=f"Tracks to run. Default: all. Choices: {ALL_TRACKS}")
    parser.add_argument("--max_concurrency", type=int, default=8,
                        help="Max concurrent API requests per track.")

    args = parser.parse_args()

    os.makedirs(args.raw_dir, exist_ok=True)
    os.makedirs(args.processed_dir, exist_ok=True)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Dataset not found at {input_path}")
        print("Run src/data_generation/generate_rhetoric_dataset.py first.")
        sys.exit(1)

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    model = args.model
    tracks = args.tracks

    print(f"RhetoriFact — Full Evaluation Runner")
    print(f"  Model:    {model}")
    print(f"  Dataset:  {input_path}")
    print(f"  Raw:      {raw_dir}")
    print(f"  Processed:{processed_dir}")
    print(f"  Tracks:   {tracks}")
    print(f"  Concurrency: {args.max_concurrency}")

    track_results = {}

    # 1. Standard evaluation
    if "standard" in tracks:
        ok = run_eval_subprocess(
            model, input_path, raw_dir, processed_dir,
            prompt_mode="standard",
        )
        track_results["standard"] = ok

    # 2. Thinking (CoT) evaluation
    if "thinking" in tracks:
        ok = run_eval_subprocess(
            model, input_path, raw_dir, processed_dir,
            prompt_mode="standard",
            enable_thinking=True,
        )
        track_results["thinking"] = ok

    # 3. Hardened prompt evaluation
    if "hardened" in tracks:
        ok = run_eval_subprocess(
            model, input_path, raw_dir, processed_dir,
            prompt_mode="hardened",
        )
        track_results["hardened"] = ok

    # 4. Scoped prompt ablation (all axes)
    if "scoped" in tracks:
        ok = run_eval_subprocess(
            model, input_path, raw_dir, processed_dir,
            prompt_mode="scoped",
        )
        track_results["scoped"] = ok

    # 5. Scoped prompt on pure framing axes only
    if "scoped_pure" in tracks:
        ok = run_eval_subprocess(
            model, input_path, raw_dir, processed_dir,
            prompt_mode="scoped",
            axis_filter=PURE_FRAMING_AXES,
            tag_suffix="pure_framing",
        )
        track_results["scoped_pure"] = ok

    # 6. Logits analysis
    if "logits" in tracks:
        ok = run_logits_subprocess(
            model, input_path, raw_dir, processed_dir,
        )
        track_results["logits"] = ok

    # Summary
    print(f"\n{'='*70}")
    print(f"  EVALUATION SUMMARY")
    print(f"{'='*70}")
    for track, ok in track_results.items():
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {track:20s} {status}")
    print()

    failed = [t for t, ok in track_results.items() if not ok]
    if failed:
        print(f"Failed tracks: {failed}")
        sys.exit(1)
    print("All tracks completed successfully.")


if __name__ == "__main__":
    main()
