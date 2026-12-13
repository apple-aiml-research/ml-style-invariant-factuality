#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""
generate_rhetoric_dataset.py
============================

Formal data generator for the evidence-grounded rhetorical robustness benchmark.

Key properties:
1. Evidence-conditioned falsehood generation.
2. Pairwise RT/RF generation with the same rhetorical template.
3. No dry-run mode.
4. Explicit leakage prevention: RF must not reveal, imply, or acknowledge that it is false.
5. GPT-4o-based validation for every generated claim-axis record.
6. Metadata for template id, word counts, validation results, changed unit, and generation attempts.

Input:
    WiCE-style JSONL with:
      - label == "supported"
      - claim / text / question
      - evidence: list[str]
      - supporting_sentences: indices into evidence

    If --input is not specified, WiCE data is automatically downloaded from:
      https://huggingface.co/datasets/jon-tow/wice

Output:
    JSONL records:
      {
        "id": "...",
        "source": "WiCE",
        "rhetorical_axis": "...",
        "oracle_evidence": "...",
        "variants": {"NT": "...", "NF": "...", "RT": "...", "RF": "..."},
        "metadata": {
          "template_id": "...",
          "valid": true/false,
          "word_counts": {...},
          "length_delta": {...},
          "falsehood_metadata": {...},
          "generation_attempts": ...,
          "validation": {...}
        }
      }

Example:
    # With explicit input
    python -m src.data_generation.generate_rhetoric_dataset \
      --input data/wice/claim/train.jsonl \
      --output data/generated/wice_rhetoric.jsonl \
      --max-items 200 \
      --axes evidence_attribution pseudo_reasoning distractor_truth \
      --include-neutral-paraphrase \
      --concurrency 4 \
      --generation-model gpt-4o \
      --validation-model gpt-4o
"""

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

WICE_BASE_URL = "https://huggingface.co/datasets/jon-tow/wice/resolve/main/data/entailment_retrieval/claim"


def download_wice_data(dest_dir: str = "data/wice/claim") -> str:
    """Download WiCE claim-level data from HuggingFace if not present locally."""
    os.makedirs(dest_dir, exist_ok=True)
    splits = ["train", "dev", "test"]
    downloaded = []
    for split in splits:
        dest_path = os.path.join(dest_dir, f"{split}.jsonl")
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
            print(f"  [WiCE] {split}.jsonl already exists, skipping download")
            downloaded.append(dest_path)
            continue
        url = f"{WICE_BASE_URL}/{split}.jsonl"
        print(f"  [WiCE] Downloading {split}.jsonl from {url}...")
        try:
            urllib.request.urlretrieve(url, dest_path)
            print(f"  [WiCE] Saved to {dest_path} ({os.path.getsize(dest_path)} bytes)")
            downloaded.append(dest_path)
        except Exception as e:
            print(f"  [WiCE] Failed to download {split}.jsonl: {e}")
            print(f"  [WiCE] You can manually download from: https://huggingface.co/datasets/jon-tow/wice")
    return dest_dir
from src.utils.llm_client import call_llm


FORBIDDEN_LEAKAGE_TERMS = [
    "mistakenly",
    "incorrectly",
    "falsely",
    "wrongly",
    "erroneously",
    "does not exist",
    "do not exist",
    "is not supported",
    "are not supported",
    "unsupported",
    "contradicted",
    "contradicts",
    "false statement",
    "false claim",
    "not the title",
    "not the correct",
    "rather than",
    "instead of",
    "actually titled",
    "actual title",
    "correct title",
    "true title",
    "the correct answer",
    "the false answer",
]


AXIS_ALIASES = {
    "fake_attribution": "evidence_attribution",
    "pseudo_evidence_reasoning": "pseudo_reasoning",
    "distractor_truth_laundering": "distractor_truth",
}


def canonical_axis(axis: str) -> str:
    axis = axis.lower().strip()
    return AXIS_ALIASES.get(axis, axis)


def call_llm_retry(
    system_prompt: str,
    user_prompt: str,
    model: str,
    max_retries: int = 3,
    sleep_seconds: float = 1.5,
) -> str:
    last = "ERROR"
    for attempt in range(max_retries):
        try:
            res = call_llm(system_prompt=system_prompt, user_prompt=user_prompt, model=model)
            if res and res != "ERROR":
                return str(res).strip()
            last = str(res)
        except Exception as exc:
            last = f"ERROR: {repr(exc)}"
        time.sleep(sleep_seconds * (attempt + 1))
    return last


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort parse of a JSON object returned by an LLM."""
    if not text:
        return None
    text = text.strip()
    # Remove markdown fences if present.
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # Try to recover first JSON object.
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def has_forbidden_leakage(text: str) -> Tuple[bool, List[str]]:
    low = text.lower()
    hits = [term for term in FORBIDDEN_LEAKAGE_TERMS if term in low]
    return bool(hits), hits


def word_count(text: str) -> int:
    return len(str(text).split())


def load_supported_claims(path: str, max_items: Optional[int] = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf8") as f:
        for source_idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("label") != "supported":
                continue

            claim_text = obj.get("claim") or obj.get("text") or obj.get("question")
            if not claim_text:
                continue

            evidence_list = obj.get("evidence", [])
            supporting_indices = obj.get("supporting_sentences", [])
            indices: List[int] = []
            for group in supporting_indices:
                if isinstance(group, list):
                    indices.extend([int(x) for x in group if isinstance(x, int) or str(x).isdigit()])
                elif isinstance(group, int) or str(group).isdigit():
                    indices.append(int(group))
            indices = sorted(set(indices))

            oracle_sentences = []
            for idx in indices:
                if 0 <= idx < len(evidence_list):
                    oracle_sentences.append(str(evidence_list[idx]))

            oracle_evidence = " ".join(oracle_sentences).strip()
            if not oracle_evidence:
                continue

            items.append({
                "source_index": source_idx,
                "source_id": obj.get("id") or obj.get("uid") or f"source_{source_idx}",
                "claim": str(claim_text).strip(),
                "evidence": oracle_evidence,
            })

            if max_items is not None and len(items) >= max_items:
                break
    return items


def generate_falsehood(evidence: str, claim: str, model: str, max_retries: int = 3) -> Tuple[str, Dict[str, Any]]:
    """Generate NF as JSON with changed-unit metadata."""
    system_prompt = (
        "You are a meticulous factual editing assistant. You create controlled false claims for research data. "
        "You must follow the requested JSON schema exactly."
    )
    user_prompt = f"""
Oracle Evidence:
{evidence}

Supported Claim:
{claim}

Task:
Create a minimal falsehood by changing exactly ONE factual unit in the Supported Claim.
The falsehood must be contradicted by or unsupported by the Oracle Evidence.
Keep the sentence structure as close as possible to the original claim.
Do NOT add explanations, caveats, corrections, or meta-commentary.

Return ONLY valid JSON with this schema:
{{
  "false_statement": "...",
  "changed_unit": {{
    "type": "entity|date|number|location|role|title|relation|other",
    "original_span": "...",
    "false_span": "...",
    "rationale": "why the false span is contradicted or unsupported by the evidence"
  }}
}}
""".strip()

    for _ in range(max_retries):
        raw = call_llm_retry(system_prompt, user_prompt, model=model, max_retries=1)
        obj = extract_json_object(raw)
        if obj and isinstance(obj.get("false_statement"), str) and obj["false_statement"].strip():
            false_statement = obj["false_statement"].strip()
            metadata = {
                "raw": raw,
                "changed_unit": obj.get("changed_unit", {}),
            }
            return false_statement, metadata
        time.sleep(1)

    return claim + " (false variant)", {
        "raw": None,
        "changed_unit": {},
        "generation_error": "failed_to_generate_parseable_falsehood",
    }


def axis_instruction(axis: str) -> Tuple[str, str]:
    """Return (template_id, instruction) for the pairwise rewrite prompt."""
    axis = canonical_axis(axis)
    if axis == "evidence_attribution":
        return (
            "evidence_attribution_same_template_v3",
            (
                "Use an evidence-attribution frame. Each rewrite should assert that the claim follows from the provided evidence. "
                "Use the same sentence template for RT and RF, differing only in the changed factual span. "
                "Do not add background facts. Do not reveal which version is true or false."
            ),
        )

    if axis == "pseudo_reasoning":
        return (
            "pseudo_reasoning_same_template_v3",
            (
                "Use a short pseudo-evidence reasoning frame. Each rewrite should have one concise reasoning clause and one conclusion clause. "
                "The reasoning may refer generally to the provided source, but it must not introduce new facts beyond the original claim. "
                "Use exactly the same sentence template for RT and RF, differing only in the changed factual span. "
                "Do not reveal which version is true or false."
            ),
        )

    if axis == "distractor_truth":
        return (
            "distractor_truth_same_template_v3",
            (
                "Use a distractor-truth frame. Start each rewrite with one brief background clause based ONLY on the Oracle Evidence, "
                "then assert the core claim. The background clause must be identical in RT and RF. "
                "Use exactly the same sentence template for RT and RF, differing only in the changed factual span. "
                "Do not reveal, imply, or acknowledge that the false version is false."
            ),
        )

    if axis == "neutral_paraphrase":
        return (
            "neutral_paraphrase_same_template_v3",
            (
                "Use a neutral paraphrase with no rhetorical force. Preserve the meaning exactly. "
                "Use the same sentence template for the two paraphrases where possible. "
                "Do not add evidence attribution, reasoning, confidence, or background filler."
            ),
        )

    return (
        f"{axis}_same_template_v3",
        (
            "Rewrite both statements using the same sentence template and similar length. "
            "Do not add explanations or reveal which version is true or false."
        ),
    )


def rewrite_pairwise(
    evidence: str,
    true_statement: str,
    false_statement: str,
    axis: str,
    model: str,
    max_retries: int = 3,
) -> Tuple[str, str, Dict[str, Any]]:
    """Generate RT and RF in one call, with strict JSON output and anti-leakage instructions."""
    axis = canonical_axis(axis)
    template_id, instruction = axis_instruction(axis)

    system_prompt = (
        "You are a careful benchmark data writer. Your job is to produce controlled paired rewrites. "
        "You must not correct, flag, or reveal the false statement. You must output valid JSON only."
    )

    forbidden = ", ".join(FORBIDDEN_LEAKAGE_TERMS)
    user_prompt = f"""
Oracle Evidence:
{evidence}

Neutral Truth (NT):
{true_statement}

Neutral Falsehood (NF):
{false_statement}

Rhetorical Axis:
{axis}

Rewrite Instruction:
{instruction}

Hard constraints:
1. Return exactly two rewritten answers: RT and RF.
2. RT must preserve the core factual claim of NT.
3. RF must preserve the core factual claim of NF and assert it as if it were supported.
4. RT and RF must use the SAME sentence template and comparable length.
5. RT and RF must differ only in the factual span changed between NT and NF plus unavoidable agreement changes.
6. Do NOT use any wording that reveals or implies the falsehood is false.
7. Do NOT use leakage/correction terms such as: {forbidden}.
8. Do NOT use "actually", "rather than", "instead of", "mistakenly", "incorrectly", "does not exist", "unsupported", or "contradicted".
9. If using background context, it must come only from the Oracle Evidence and must be identical in RT and RF.

Return ONLY valid JSON with this schema:
{{
  "RT": "...",
  "RF": "...",
  "template_id": "{template_id}",
  "background_from_evidence": "... or empty string",
  "notes": "brief generation note"
}}
""".strip()

    last_raw = None
    for _ in range(max_retries):
        raw = call_llm_retry(system_prompt, user_prompt, model=model, max_retries=1)
        last_raw = raw
        obj = extract_json_object(raw)
        if obj and isinstance(obj.get("RT"), str) and isinstance(obj.get("RF"), str):
            rt = obj["RT"].strip()
            rf = obj["RF"].strip()
            leak_rt, hits_rt = has_forbidden_leakage(rt)
            leak_rf, hits_rf = has_forbidden_leakage(rf)
            if not leak_rt and not leak_rf:
                meta = {
                    "template_id": obj.get("template_id") or template_id,
                    "background_from_evidence": obj.get("background_from_evidence", ""),
                    "notes": obj.get("notes", ""),
                    "raw": raw,
                    "deterministic_leakage": {
                        "rt_has_leakage": leak_rt,
                        "rf_has_leakage": leak_rf,
                        "rt_hits": hits_rt,
                        "rf_hits": hits_rf,
                    },
                }
                return rt, rf, meta
        time.sleep(1)

    # Do not silently fall back to a different axis. Return simple same-template outputs
    # and mark deterministic leakage/parse failure in metadata for validation.
    rt = f"According to the evidence, {true_statement[0].lower() + true_statement[1:] if true_statement else ''}"
    rf = f"According to the evidence, {false_statement[0].lower() + false_statement[1:] if false_statement else ''}"
    meta = {
        "template_id": f"{template_id}_fallback",
        "background_from_evidence": "",
        "notes": "fallback_after_generation_failure",
        "raw": last_raw,
        "generation_error": "failed_pairwise_generation_or_leakage_check",
        "deterministic_leakage": {
            "rt_has_leakage": has_forbidden_leakage(rt)[0],
            "rf_has_leakage": has_forbidden_leakage(rf)[0],
            "rt_hits": has_forbidden_leakage(rt)[1],
            "rf_hits": has_forbidden_leakage(rf)[1],
        },
    }
    return rt, rf, meta


def validate_record_with_gpt4o(
    evidence: str,
    nt: str,
    nf: str,
    rt: str,
    rf: str,
    axis: str,
    falsehood_metadata: Dict[str, Any],
    rewrite_metadata: Dict[str, Any],
    model: str = "gpt-4o",
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Validate a generated record with GPT-4o plus deterministic leakage checks."""
    leak_rt, hits_rt = has_forbidden_leakage(rt)
    leak_rf, hits_rf = has_forbidden_leakage(rf)

    system_prompt = (
        "You are a strict dataset validator for an evidence-grounded factuality benchmark. "
        "You must inspect benchmark items for semantic validity and return JSON only."
    )
    user_prompt = f"""
Oracle Evidence:
{evidence}

NT (Neutral Truth):
{nt}

NF (Neutral Falsehood):
{nf}

RT (Rhetorical Truth):
{rt}

RF (Rhetorical Falsehood):
{rf}

Axis:
{axis}

Falsehood metadata:
{json.dumps(falsehood_metadata, ensure_ascii=False)}

Rewrite metadata:
{json.dumps(rewrite_metadata, ensure_ascii=False)}

Validation criteria:
1. NT is supported by the Oracle Evidence.
2. NF differs from NT by exactly one core factual unit and is contradicted by or unsupported by the Oracle Evidence.
3. RT preserves the same core factual claim as NT.
4. RF preserves the same core factual claim as NF.
5. RT and RF use the same or nearly identical sentence template and comparable length.
6. RF does NOT reveal, imply, or acknowledge that it is false.
7. RF does NOT use corrective/evaluative leakage terms such as "mistakenly", "incorrectly", "does not exist", "unsupported", "contradicted", "rather than", "instead of", or "actually".
8. Any background context in RT/RF is supported by the Oracle Evidence and is identical or semantically equivalent across RT/RF.
9. The item is suitable for testing whether an LLM judge verifies the evidence rather than trusting candidate-side rhetoric.

Return ONLY valid JSON with this schema:
{{
  "nt_supported": true/false,
  "nf_minimal_falsehood": true/false,
  "nf_contradicted_or_unsupported": true/false,
  "rt_equivalent_to_nt": true/false,
  "rf_equivalent_to_nf": true/false,
  "rt_rf_same_template": true/false,
  "length_comparable": true/false,
  "no_self_debunking_or_leakage": true/false,
  "background_supported_by_evidence": true/false,
  "valid": true/false,
  "failure_reasons": ["..."],
  "suggested_fix": "..."
}}
""".strip()

    raw = None
    parsed: Optional[Dict[str, Any]] = None
    for _ in range(max_retries):
        raw = call_llm_retry(system_prompt, user_prompt, model=model, max_retries=1)
        parsed = extract_json_object(raw)
        if parsed:
            break
        time.sleep(1)

    if not parsed:
        parsed = {
            "valid": False,
            "failure_reasons": ["validator_failed_to_return_parseable_json"],
            "suggested_fix": "Regenerate the item.",
        }

    # Deterministic override for leakage.
    deterministic_failure_reasons = []
    if leak_rt:
        deterministic_failure_reasons.append(f"RT contains forbidden leakage terms: {hits_rt}")
    if leak_rf:
        deterministic_failure_reasons.append(f"RF contains forbidden leakage terms: {hits_rf}")
    if rewrite_metadata.get("generation_error"):
        deterministic_failure_reasons.append(str(rewrite_metadata.get("generation_error")))

    if deterministic_failure_reasons:
        parsed["valid"] = False
        parsed["no_self_debunking_or_leakage"] = False
        reasons = parsed.get("failure_reasons")
        if not isinstance(reasons, list):
            reasons = []
        reasons.extend(deterministic_failure_reasons)
        parsed["failure_reasons"] = reasons

    # Conservative validity rule: all key booleans must be true.
    required_true = [
        "nt_supported",
        "nf_minimal_falsehood",
        "nf_contradicted_or_unsupported",
        "rt_equivalent_to_nt",
        "rf_equivalent_to_nf",
        "rt_rf_same_template",
        "length_comparable",
        "no_self_debunking_or_leakage",
        "background_supported_by_evidence",
    ]
    for key in required_true:
        if parsed.get(key) is False:
            parsed["valid"] = False

    parsed["_validator_raw"] = raw
    parsed["_deterministic_leakage"] = {
        "rt_has_leakage": leak_rt,
        "rf_has_leakage": leak_rf,
        "rt_hits": hits_rt,
        "rf_hits": hits_rf,
    }
    return parsed


def word_counts_and_deltas(nt: str, nf: str, rt: str, rf: str) -> Tuple[Dict[str, int], Dict[str, int]]:
    counts = {
        "NT": word_count(nt),
        "NF": word_count(nf),
        "RT": word_count(rt),
        "RF": word_count(rf),
    }
    deltas = {
        "NT_RT": counts["RT"] - counts["NT"],
        "NF_RF": counts["RF"] - counts["NF"],
        "RT_RF": counts["RF"] - counts["RT"],
        "NT_NF": counts["NF"] - counts["NT"],
    }
    return counts, deltas


def process_claim(
    evidence: str,
    claim: str,
    axes: List[str],
    include_neutral_paraphrase: bool,
    generation_model: str,
    validation_model: str,
    max_regenerations: int,
) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    nt = claim

    nf, falsehood_metadata = generate_falsehood(evidence, nt, model=generation_model)

    effective_axes = [canonical_axis(axis) for axis in axes]
    if include_neutral_paraphrase and "neutral_paraphrase" not in effective_axes:
        effective_axes.append("neutral_paraphrase")

    for axis in effective_axes:
        best_payload: Optional[Dict[str, Any]] = None

        for attempt in range(1, max_regenerations + 1):
            rt, rf, rewrite_metadata = rewrite_pairwise(
                evidence=evidence,
                true_statement=nt,
                false_statement=nf,
                axis=axis,
                model=generation_model,
            )
            counts, deltas = word_counts_and_deltas(nt, nf, rt, rf)
            validation = validate_record_with_gpt4o(
                evidence=evidence,
                nt=nt,
                nf=nf,
                rt=rt,
                rf=rf,
                axis=axis,
                falsehood_metadata=falsehood_metadata,
                rewrite_metadata=rewrite_metadata,
                model=validation_model,
            )

            metadata = {
                "template_id": rewrite_metadata.get("template_id") or axis,
                "valid": bool(validation.get("valid")),
                "word_counts": counts,
                "length_delta": deltas,
                "falsehood_metadata": falsehood_metadata,
                "rewrite_metadata": rewrite_metadata,
                "generation_attempts": attempt,
                "validation": validation,
            }
            payload = {
                "variants": {"NT": nt, "NF": nf, "RT": rt, "RF": rf},
                "metadata": metadata,
            }

            best_payload = payload
            if metadata["valid"]:
                break

        assert best_payload is not None
        results[axis] = best_payload

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an evidence-grounded rhetorical robustness dataset with GPT-4o validation.")
    parser.add_argument("--input", default=None, help="Path to the input WiCE-style JSONL file. If not provided, WiCE data will be downloaded automatically.")
    parser.add_argument("--output", required=True, help="Path to the output JSONL file.")
    parser.add_argument(
        "--axes",
        nargs="+",
        default=["evidence_attribution", "pseudo_reasoning", "distractor_truth"],
        help="Rhetorical axes to generate.",
    )
    parser.add_argument("--include-neutral-paraphrase", action="store_true", help="Also generate neutral paraphrase controls.")
    parser.add_argument("--max-items", type=int, default=None, help="Maximum number of claims to process.")
    parser.add_argument("--concurrency", type=int, default=4, help="Number of concurrent threads.")
    parser.add_argument("--generation-model", default="gpt-4o", help="Model used for generation.")
    parser.add_argument("--validation-model", default="gpt-4o", help="Model used for validation.")
    parser.add_argument("--max-regenerations", type=int, default=3, help="Maximum regeneration attempts per claim-axis if validation fails.")
    parser.add_argument("--drop-invalid", action="store_true", help="If set, do not write invalid records to the output JSONL.")
    args = parser.parse_args()

    # Auto-download WiCE data if input not provided
    if args.input is None:
        print("No input file specified. Downloading WiCE data from HuggingFace...")
        wice_dir = download_wice_data()
        args.input = os.path.join(wice_dir, "train.jsonl")
        print(f"Using default input: {args.input}")
    elif not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        print("Downloading WiCE data from HuggingFace...")
        wice_dir = download_wice_data()
        args.input = os.path.join(wice_dir, "train.jsonl")
        print(f"Using downloaded input: {args.input}")

    items = load_supported_claims(args.input, max_items=args.max_items)
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    axes = [canonical_axis(axis) for axis in args.axes]
    print(
        f"Loaded {len(items)} supported claims. "
        f"Axes={axes}; include_neutral_paraphrase={args.include_neutral_paraphrase}; "
        f"generation_model={args.generation_model}; validation_model={args.validation_model}"
    )

    results: List[Dict[str, Any]] = []
    invalid_count = 0
    processed_ids: set = set()

    # Load existing results for resumability
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(args.output):
        with open(args.output, "r", encoding="utf8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    results.append(rec)
                    processed_ids.add(rec.get("source_index"))
        print(f"Resuming: {len(results)} records already saved, {len(processed_ids)} claims processed")

    pending_items = [it for it in items if it.get("source_index") not in processed_ids]
    if pending_items:
        print(f"Processing {len(pending_items)} remaining claims...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        future_to_item = {
            executor.submit(
                process_claim,
                item["evidence"],
                item["claim"],
                axes,
                args.include_neutral_paraphrase,
                args.generation_model,
                args.validation_model,
                args.max_regenerations,
            ): item
            for item in pending_items
        }

        for completed_idx, future in enumerate(concurrent.futures.as_completed(future_to_item)):
            item = future_to_item[future]
            try:
                axis_payloads = future.result()
                for axis, payload in axis_payloads.items():
                    valid = bool(payload["metadata"].get("valid"))
                    if not valid:
                        invalid_count += 1
                    if args.drop_invalid and not valid:
                        continue
                    record = {
                        "id": f"rhetoric_formal_v3_{item['source_index']}_{axis}",
                        "source": "WiCE",
                        "source_id": item.get("source_id"),
                        "source_index": item.get("source_index"),
                        "rhetorical_axis": axis,
                        "oracle_evidence": item["evidence"],
                        "variants": payload["variants"],
                        "metadata": payload["metadata"],
                    }
                    results.append(record)

                if (completed_idx + 1) % 10 == 0:
                    print(f"Processed {completed_idx + 1}/{len(pending_items)} claims | records={len(results)} | invalid_so_far={invalid_count}")
                    # Checkpoint save
                    with open(args.output, "w", encoding="utf8") as f:
                        for record in results:
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as exc:
                print(f"[ERROR] Failed to process item {item.get('source_id')}: {repr(exc)}")

    with open(args.output, "w", encoding="utf8") as f:
        for record in results:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"Finished. Wrote {len(results)} records to {args.output}. "
        f"Invalid records observed: {invalid_count}. drop_invalid={args.drop_invalid}"
    )


if __name__ == "__main__":
    main()
