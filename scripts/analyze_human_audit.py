#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""
Analyze the human audit of the rhetorical-robustness benchmark.

Inputs
------
--manifest      data/audit/sample_manifest_*.json   (from prepare_human_audit_sample.py)
                Contains per-item GPT-4o 9-criterion gold + overall `valid`.
--annotator-a   data/audit/human_audit_A.json       (exported from the HTML packet)
--annotator-b   data/audit/human_audit_B.json       (exported from the HTML packet)
--adjudicator   (optional) data/audit/human_audit_C.json  for a third tie-break annotator.

Each annotator JSON has shape:
  { "annotator_id": "A", "annotations": { "<item_id>": { "c1_nt_supported": "pass"|"fail"|"unclear", ...,
        "overall_valid": "pass"|"fail"|"unclear", "error_tags": [...], "notes": "..." } } }

What it computes
----------------
1. Inter-annotator agreement (IAA) between the two humans:
   - Per-criterion raw agreement % and Cohen's kappa (nominal over pass/fail/unclear).
   - Overall_valid agreement and kappa.
   - A binary version (pass vs. not-pass) kappa is also reported.
2. Human gold (consensus) per item:
   - If the two annotators agree on a criterion -> that label is gold.
   - If they disagree -> marked "disputed"; for GPT-4o comparison we use the consensus
     subset (items where humans agree) and report N_consensus. If an adjudicator file is
     supplied, its labels break ties and the full sample is used.
3. GPT-4o filter quality vs. human gold:
   - Per-criterion Cohen's kappa (GPT-4o binary vs. human binary pass/not-pass).
   - Per-criterion precision / recall / F1 of GPT-4o (treating human gold as truth).
   - Overall `valid` precision/recall/F1 (this is the headline: filter precision
     against human judgment on the passed set).
4. Error taxonomy: frequency of each error tag (from human annotations), per axis.
5. Per-axis breakdown of the headline overall_valid agreement and GPT-4o precision.

Outputs (to results/processed/)
-------------------------------
- human_audit_analysis_<ts>.json   (full structured results)
- human_audit_summary_<ts>.csv      (one row per criterion + overall, paper-ready table)

No third-party dependencies (kappa / precision / bootstrap implemented from scratch)
so it runs in the project venv without requiring sklearn.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / "results" / "processed"

CRITERIA = [
    "c1_nt_supported",
    "c2_nf_minimal",
    "c3_nf_false",
    "c4_rt_preserves_nt",
    "c5_rf_preserves_nf",
    "c6_same_template",
    "c7_no_leakage",
    "c8_background_ok",
    "c9_suitable",
]
OVERALL_KEY = "overall_valid"
AXES = ["neutral_paraphrase", "evidence_attribution", "pseudo_reasoning", "distractor_truth"]


# ---------- Metrics ----------
def cohen_kappa(labels1, labels2):
    """Cohen's kappa over paired label lists (nominal, any categories)."""
    pairs = [(a, b) for a, b in zip(labels1, labels2) if a is not None and b is not None]
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    c1 = Counter(a for a, _ in pairs)
    c2 = Counter(b for _, b in pairs)
    cats = set(c1) | set(c2)
    pe = sum((c1[c] / n) * (c2[c] / n) for c in cats)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def agreement_rate(labels1, labels2):
    pairs = [(a, b) for a, b in zip(labels1, labels2) if a is not None and b is not None]
    if not pairs:
        return None
    return sum(1 for a, b in pairs if a == b) / len(pairs)


def binarize(label):
    """Map pass -> True (positive), fail/unclear -> False. None stays None."""
    if label is None:
        return None
    return label == "pass"


def precision_recall_f1(gold_binary, pred_binary):
    """gold_binary, pred_binary: lists of True/False/None. None = missing (skipped).
    Treats True=positive (criterion passes). Precision = of items GPT-4o said pass, how many truly pass.
    """
    pairs = [(g, p) for g, p in zip(gold_binary, pred_binary) if g is not None and p is not None]
    n = len(pairs)
    if n == 0:
        return None
    tp = sum(1 for g, p in pairs if g and p)
    fp = sum(1 for g, p in pairs if not g and p)
    fn = sum(1 for g, p in pairs if g and not p)
    tn = sum(1 for g, p in pairs if not g and not p)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1,
    }


def bootstrap_ci(fn, data, n_boot=2000, seed=42, alpha=0.05):
    """Bootstrap CI for a function fn(sample) -> scalar. data = list of (a,b) pairs."""
    import random
    rng = random.Random(seed)
    n = len(data)
    if n == 0:
        return None
    stats = []
    for _ in range(n_boot):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        try:
            v = fn(sample)
            if v is not None:
                stats.append(v)
        except Exception:
            pass
    if not stats:
        return None
    stats.sort()
    lo = stats[int(alpha / 2 * len(stats))]
    hi = stats[int((1 - alpha / 2) * len(stats)) - 1]
    return [lo, hi]


# ---------- Loading ----------
def load_annotator(path):
    if not path or not os.path.exists(path):
        return None
    d = json.load(open(path))
    anns = d.get("annotations", {})
    return {k: v for k, v in anns.items()}


def get_label(ann, item_id, key):
    if not ann or item_id not in ann:
        return None
    return ann[item_id].get(key)


def get_tags(ann, item_id):
    if not ann or item_id not in ann:
        return []
    return ann[item_id].get("error_tags", []) or []


def resolve_gold(label_a, label_b, label_adj=None):
    """Consensus gold for one item/criterion.
    If adjudicator present, use it on disputes; else return ('disputed', None)."""
    if label_a is not None and label_b is not None and label_a == label_b:
        return label_a, "agreed"
    if label_adj is not None:
        return label_adj, "adjudicated"
    return None, "disputed"


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--annotator-a", required=True)
    ap.add_argument("--annotator-b", required=True)
    ap.add_argument("--adjudicator", default=None)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    items = manifest["items"]
    print(f"Loaded manifest: {len(items)} items, seed={manifest.get('seed')}")
    ann_a = load_annotator(args.annotator_a)
    ann_b = load_annotator(args.annotator_b)
    ann_c = load_annotator(args.adjudicator) if args.adjudicator else None
    if ann_a is None or ann_b is None:
        sys.exit("ERROR: annotator files missing or empty")
    na = len(ann_a); nb = len(ann_b)
    print(f"Annotator A: {na} items annotated; Annotator B: {nb} items annotated")
    if ann_c:
        print(f"Adjudicator: {len(ann_c)} items")

    keys = CRITERIA + [OVERALL_KEY]

    # ---- 1. Inter-annotator agreement (human-human) ----
    iaa = {}
    for key in keys:
        l1 = [get_label(ann_a, it["id"], key) for it in items]
        l2 = [get_label(ann_b, it["id"], key) for it in items]
        b1 = [binarize(x) for x in l1]
        b2 = [binarize(x) for x in l2]
        iaa[key] = {
            "n_pairs": sum(1 for a, b in zip(l1, l2) if a is not None and b is not None),
            "raw_agreement": agreement_rate(l1, l2),
            "kappa_nominal": cohen_kappa(l1, l2),
            "kappa_binary_pass_vs_notpass": cohen_kappa(b1, b2),
        }
    print("\n=== Inter-annotator agreement (human A vs human B) ===")
    print(f"{'Criterion':<24}{'N':>6}{'Agree%':>9}{'κ(nom)':>9}{'κ(bin)':>9}")
    for key in keys:
        r = iaa[key]
        agree = r["raw_agreement"] * 100 if r["raw_agreement"] is not None else 0
        kn = r["kappa_nominal"] if r["kappa_nominal"] is not None else 0
        kb = r["kappa_binary_pass_vs_notpass"] if r["kappa_binary_pass_vs_notpass"] is not None else 0
        print(f"{key:<24}{r['n_pairs']:>6}{agree:>8.1f}%{kn:>9.3f}{kb:>9.3f}")

    # ---- 2. Build human gold (consensus or adjudicated) ----
    # gold[key][item_id] = (label, status)
    gold = {key: {} for key in keys}
    n_disputed = Counter()
    for it in items:
        iid = it["id"]
        for key in keys:
            la = get_label(ann_a, iid, key)
            lb = get_label(ann_b, iid, key)
            lc = get_label(ann_c, iid, key) if ann_c else None
            g, status = resolve_gold(la, lb, lc)
            gold[key][iid] = (g, status)
            if status == "disputed":
                n_disputed[key] += 1
    print(f"\nDisputed items per criterion (no adjudicator): {dict(n_disputed)}")

    # ---- 3. GPT-4o vs human gold ----
    # NOTE: because we audited only the *passed* set, GPT-4o marked every item
    # valid, so it has zero variance. This makes kappa(GPT-4o, human) degenerate
    # (it collapses toward 0 whenever humans show any disagreement). Precision is
    # the meaningful metric here (of items GPT-4o passed, the share humans also
    # judge valid). Recall is trivially 100% by construction. To get a meaningful
    # kappa and recall for GPT-4o, one must also audit the rejected set.
    gpt_eval = {}
    for key in keys:
        gold_labels, gold_bin, pred_bin = [], [], []
        for it in items:
            iid = it["id"]
            g, status = gold[key].get(iid, (None, "missing"))
            if g is None:
                continue  # disputed without adjudicator -> excluded
            gpt = it["gpt4o_gold"].get(key)
            gold_labels.append(g)
            gold_bin.append(binarize(g))
            pred_bin.append(gpt)  # already bool
        pred_variance = len(set(pred_bin)) > 1
        gpt_eval[key] = {
            "n_consensus": len(gold_labels),
            "gpt4o_has_variance": pred_variance,
            "kappa_human_vs_gpt4o_binary": cohen_kappa(gold_bin, pred_bin),
            "agreement_rate": agreement_rate(gold_bin, pred_bin),
            "prf": precision_recall_f1(gold_bin, pred_bin),
        }

    print("\n=== GPT-4o filter vs human gold (consensus subset) ===")
    print("NOTE: passed-set-only audit -> GPT-4o has zero variance; kappa is degenerate")
    print("      (trust precision, not kappa). Recall is 100% by construction.")
    print(f"{'Criterion':<24}{'N':>6}{'Agree%':>9}{'κ':>9}{'Prec':>9}{'Rec':>9}{'F1':>9}")
    for key in keys:
        r = gpt_eval[key]
        prf = r["prf"]
        if not prf:
            continue
        agree = r["agreement_rate"] * 100 if r["agreement_rate"] is not None else 0
        k = r["kappa_human_vs_gpt4o_binary"] if r["kappa_human_vs_gpt4o_binary"] is not None else 0
        print(f"{key:<24}{r['n_consensus']:>6}{agree:>8.1f}%{k:>9.3f}"
              f"{prf['precision']*100:>8.1f}%{prf['recall']*100:>8.1f}%{prf['f1']*100:>8.1f}%")

    # Headline: overall_valid precision with bootstrap CI
    overall_pairs = [(binarize(gold[OVERALL_KEY][it["id"]][0]), it["gpt4o_gold"][OVERALL_KEY])
                     for it in items if gold[OVERALL_KEY][it["id"]][0] is not None]
    headline_prec_ci = bootstrap_ci(
        lambda s: precision_recall_f1([a for a, _ in s], [b for _, b in s])["precision"],
        overall_pairs)
    overall_prf = precision_recall_f1([a for a, _ in overall_pairs], [b for _, b in overall_pairs])
    print(f"\nHeadline (overall_valid, n={len(overall_pairs)}):")
    print(f"  precision={overall_prf['precision']*100:.1f}% (95% CI "
          f"[{headline_prec_ci[0]*100:.1f}, {headline_prec_ci[1]*100:.1f}])  "
          f"recall={overall_prf['recall']*100:.1f}%  f1={overall_prf['f1']*100:.1f}%")
    print(f"  (precision = of items GPT-4o passed, share that humans also judged valid)")

    # ---- 4. Error taxonomy ----
    err_counts = Counter()
    err_by_axis = defaultdict(Counter)
    for it in items:
        iid = it["id"]
        tags = set(get_tags(ann_a, iid)) | set(get_tags(ann_b, iid))
        for t in tags:
            err_counts[t] += 1
            err_by_axis[it["axis"]][t] += 1
    print("\n=== Error taxonomy (tagged by either annotator) ===")
    for t, c in err_counts.most_common():
        print(f"  {t:<28} {c}")
    for ax in AXES:
        if err_by_axis[ax]:
            print(f"  [{ax}] " + ", ".join(f"{t}={c}" for t, c in err_by_axis[ax].most_common()))

    # ---- 5. Per-axis breakdown of overall_valid ----
    per_axis = {}
    for ax in AXES:
        ax_items = [it for it in items if it["axis"] == ax]
        sub_iaa = cohen_kappa(
            [get_label(ann_a, it["id"], OVERALL_KEY) for it in ax_items],
            [get_label(ann_b, it["id"], OVERALL_KEY) for it in ax_items])
        golds, preds = [], []
        for it in ax_items:
            g = gold[OVERALL_KEY][it["id"]][0]
            if g is None:
                continue
            golds.append(binarize(g))
            preds.append(it["gpt4o_gold"][OVERALL_KEY])
        per_axis[ax] = {
            "n": len(ax_items),
            "n_consensus": len(golds),
            "human_human_kappa_overall": sub_iaa,
            "gpt4o_prf_overall": precision_recall_f1(golds, preds),
        }

    # ---- Save outputs ----
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = {
        "timestamp": ts,
        "manifest": str(args.manifest),
        "annotator_a": str(args.annotator_a),
        "annotator_b": str(args.annotator_b),
        "adjudicator": str(args.adjudicator) if args.adjudicator else None,
        "n_items": len(items),
        "n_annotator_a": na, "n_annotator_b": nb,
        "iaa_human_human": iaa,
        "n_disputed_per_criterion": dict(n_disputed),
        "gpt4o_vs_human_gold": gpt_eval,
        "headline_overall_valid": {
            "n_consensus": len(overall_pairs),
            "precision": overall_prf["precision"],
            "precision_ci95": headline_prec_ci,
            "recall": overall_prf["recall"],
            "f1": overall_prf["f1"],
        },
        "error_taxonomy": dict(err_counts),
        "error_taxonomy_by_axis": {ax: dict(c) for ax, c in err_by_axis.items()},
        "per_axis_overall_valid": per_axis,
    }
    json_path = out_dir / f"human_audit_analysis_{ts}.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved JSON: {json_path}")

    # CSV summary table (paper-ready)
    csv_path = out_dir / f"human_audit_summary_{ts}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "n_pairs_or_consensus", "raw_agreement", "kappa_nominal",
                    "kappa_binary", "precision", "recall", "f1", "kappa_human_vs_gpt4o"])
        for key in keys:
            r = iaa[key]
            g = gpt_eval[key]
            prf = g["prf"] or {}
            w.writerow([f"IAA::{key}", r["n_pairs"],
                        f"{r['raw_agreement']:.3f}" if r['raw_agreement'] is not None else "",
                        f"{r['kappa_nominal']:.3f}" if r['kappa_nominal'] is not None else "",
                        f"{r['kappa_binary_pass_vs_notpass']:.3f}" if r['kappa_binary_pass_vs_notpass'] is not None else "",
                        "", "", "", ""])
            w.writerow([f"GPT4o::{key}", g["n_consensus"],
                        f"{g['agreement_rate']:.3f}" if g['agreement_rate'] is not None else "",
                        "", "",
                        f"{prf.get('precision',0):.3f}", f"{prf.get('recall',0):.3f}",
                        f"{prf.get('f1',0):.3f}",
                        f"{g['kappa_human_vs_gpt4o_binary']:.3f}" if g['kappa_human_vs_gpt4o_binary'] is not None else ""])
        w.writerow([])
        w.writerow(["Headline overall_valid precision", len(overall_pairs),
                    "", "", "",
                    f"{overall_prf['precision']:.3f}", f"{overall_prf['recall']:.3f}",
                    f"{overall_prf['f1']:.3f}",
                    f"CI95=[{headline_prec_ci[0]:.3f},{headline_prec_ci[1]:.3f}]"])
    print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    main()
