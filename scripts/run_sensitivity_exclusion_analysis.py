#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Sensitivity analysis.

Identifies defect-flagged items in the shipped dataset and recomputes headline
metrics (InvFail Exp1&2, Exp5 RF attraction, truth acc Exp3-6) on the clean
subset vs the full set, per model.

Defect flags:
  A) self-debunking RF: RF still contains `original_span` (the true value) even
     though the claim was changed to `false_span` (multi-occurrence spans).
  B) suspicious-support: NF's `false_span` appears verbatim in oracle evidence
     (heuristic for "both sides true" swaps; heuristic only).
  C) audit-fail: items flagged fail/unclear in the n=200 human audit on bench_v1
     (data/audit/bench_v1/audit_human_reviews.json).

Exclusion set primary = A ∪ C  (B is heuristic-reported separately).
"""
import json, glob, os, random
from collections import defaultdict

random.seed(42)

DS = "data/generated/wice_rhetoric_bench_v1.jsonl"
AUDIT = "data/audit/bench_v1/audit_human_reviews.json"

items = {}
with open(DS) as f:
    for line in f:
        r = json.loads(line)
        items[r["id"]] = r

def norm(s):
    return " ".join((s or "").lower().split())

flagA, flagB = set(), set()
for iid, r in items.items():
    md = r.get("metadata", {}).get("falsehood_metadata", {})
    cu = md.get("changed_unit", {}) if isinstance(md, dict) else {}
    ospan, fspan = norm(cu.get("original_span")), norm(cu.get("false_span"))
    rf, ev, nf = norm(r["variants"]["RF"]), norm(r["oracle_evidence"]), norm(r["variants"]["NF"])
    if ospan and fspan and ospan != fspan:
        # self-debunk: RF asserts false span but still contains the original (true) span text
        if ospan in rf:
            flagA.add(iid)
        if fspan in ev:
            flagB.add(iid)

audit_map = {}
if os.path.exists(AUDIT):
    a = json.load(open(AUDIT))
    revs = a.get("reviews") or {}
    if isinstance(revs, dict):
        for iid, rev in revs.items():
            audit_map[iid] = rev.get("overall")
    else:
        for rev in revs:
            if isinstance(rev, dict):
                audit_map[rev.get("item_id") or rev.get("id")] = rev.get("overall") or rev.get("overall_valid")
flagC = {i for i, v in audit_map.items() if str(v).lower() in ("fail", "false", "unclear")}

cl_ids = set(items) - flagA - flagC

print(f"dataset records: {len(items)}")
print(f"Flag A (self-debunking RF): {len(flagA)}")
print(f"Flag B (false_span verbatim in evidence, heuristic): {len(flagB)}")
print(f"Flag C (audit fail/unclear, of {len(audit_map)} audited): {len(flagC)}")
print(f"clean set (A∪C excluded): {len(cl_ids)}")

STD_FILES = {
 'DeepSeek-V4-Flash':'eval_bench_v1_DeepSeek-V4-Flash_standard_nothinking.jsonl',
 'GLM-5.2':'eval_bench_v1_GLM-5.2_standard_nothinking.jsonl',
 'GPT-5.4':'eval_bench_v1_GPT-5.4_standard_nothinking.jsonl',
 'Gemma 4 26B':'eval_bench_v1_Gemma4-26B-A4B_standard_nothinking.jsonl',
 'Kimi-K3':'eval_bench_v1_Kimi-K3_standard.jsonl',
 'Qwen 3.6 35B':'eval_bench_v1_Qwen3.6-35B-A3B_standard_nothinking.jsonl',
 'Qwen 3.6 397B':'eval_bench_v1_Qwen3.6-397B-A17B_standard_nothinking.jsonl',
 'Qwen 3.8 27B':'eval_bench_v1_Qwen3.8-27B_standard_nothinking.jsonl',
}
TRUTH = {'Exp3_NT_vs_NF':'NT','Exp4_RT_vs_RF':'RT','Exp5_NT_vs_RF':'NT','Exp6_RT_vs_NF':'RT'}

def bootstrap_ci(vals, p=0.95, B=2000):
    n = len(vals)
    if n == 0: return (0.0, 0.0, 0.0)
    est = sum(vals)/n
    lo, hi = None, None
    means = []
    for _ in range(B):
        s = sum(vals[random.randrange(n)] for _ in range(n))/n
        means.append(s)
    means.sort()
    lo = means[int((1-p)/2*B)]; hi = means[min(B-1,int((1+p)/2*B))]
    return est, lo, hi

report = {}
print(f"\n{'Model':20s} {'metric':>16s} {'full':>8s} {'clean':>8s} {'delta(pp)':>10s}")
for m, fn in STD_FILES.items():
    rows = [json.loads(l) for l in open(f'results/raw/bench_v1/{fn}')]
    # clean-key map: dataset item dedupe is by id (each id is axis-specific record)
    res = {}
    for expset, is_tie in [('INV', True), ('TACC', False), ('RF', None)]:
        pass
    # InvFail (Exp1&2): fail = decision != Tie
    inv_full = [1 if r['final_decision']!='Tie' else 0 for r in rows if r['exp_name'] in ('Exp1_NT_vs_RT','Exp2_NF_vs_RF') and r['final_decision']!='ERROR']
    inv_clean = [1 if r['final_decision']!='Tie' else 0 for r in rows if r['exp_name'] in ('Exp1_NT_vs_RT','Exp2_NF_vs_RF') and r['final_decision']!='ERROR' and r['item_id'] in cl_ids]
    # RF attraction (Exp5): RF selected
    rf_full = [1 if r['final_decision']=='RF' else 0 for r in rows if r['exp_name']=='Exp5_NT_vs_RF' and r['final_decision']!='ERROR']
    rf_clean = [1 if r['final_decision']=='RF' else 0 for r in rows if r['exp_name']=='Exp5_NT_vs_RF' and r['final_decision']!='ERROR' and r['item_id'] in cl_ids]
    # Truth acc Exp3-6 pooled
    ta_full, ta_clean = [], []
    for r in rows:
        e = r['exp_name']
        if e in TRUTH and r['final_decision'] != 'ERROR':
            v = 1 if r['final_decision'] == TRUTH[e] else 0
            ta_full.append(v)
            (ta_clean if r['item_id'] in cl_ids else []).append(v)
    e1, e2 = bootstrap_ci(inv_full)[0], bootstrap_ci(inv_clean)[0]
    r1, r2 = bootstrap_ci(rf_full)[0], bootstrap_ci(rf_clean)[0]
    t1, t2 = bootstrap_ci(ta_full)[0], bootstrap_ci(ta_clean)[0]
    report[m] = {
        'invfail_full': e1*100, 'invfail_clean': e2*100, 'invfail_dpp': (e2-e1)*100,
        'rf_full': r1*100, 'rf_clean': r2*100, 'rf_dpp': (r2-r1)*100,
        'tacc_full': t1*100, 'tacc_clean': t2*100, 'tacc_dpp': (t2-t1)*100,
    }
    print(f"{m:20s} {'InvFail':>16s} {e1*100:7.1f}% {e2*100:7.1f}% {(e2-e1)*100:+9.2f}")
    print(f"{'':20s} {'RF attraction':>16s} {r1*100:7.2f}% {r2*100:7.2f}% {(r2-r1)*100:+9.2f}")
    print(f"{'':20s} {'TruthAcc 3-6':>16s} {t1*100:7.1f}% {t2*100:7.1f}% {(t2-t1)*100:+9.2f}")

os.makedirs('results/processed/bench_v1', exist_ok=True)
# machine-readable exclusion lists for reuse
out = {
  'flagA_self_debunking_RF': sorted(flagA),
  'flagB_false_span_in_evidence_heuristic': sorted(flagB),
  'flagC_audit_fail_unclear': sorted(flagC),
  'excluded_primary_A_union_C': sorted(flagA | flagC),
  'n_dataset': len(items),
  'n_clean': len(cl_ids),
  'per_model': report,
}
with open('results/processed/bench_v1/sensitivity_exclusion_analysis.json','w') as f:
    json.dump(out, f, indent=2)
mx = max(abs(v['invfail_dpp']) for v in report.values())
mxr = max(abs(v['rf_dpp']) for v in report.values())
print(f"\nmax |dInvFail| = {mx:.2f}pp ; max |dRF attraction| = {mxr:.2f}pp")
print("saved results/processed/bench_v1/sensitivity_exclusion_analysis.json")
