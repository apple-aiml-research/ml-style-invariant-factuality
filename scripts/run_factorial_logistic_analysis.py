#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Factorial logistic analyses.

M1 (truth selection, Exp3-6):  y = truth-selected
     ~ rhet_on_truth * rhet_on_falsehood + word_diff, two-way cluster-robust
     SEs by (item, model).   Cells: Exp3 NT-vs-NF (0,0), Exp4 RT-vs-RF (1,1),
     Exp5 NT-vs-RF (0,1), Exp6 RT-vs-NF (1,0).

M2 (invariance failure, Exp1&2): y = failed-to-tie
     ~ axis_category (control=neutral_paraphrase ref), same clustering.
"""
import json, os
import numpy as np
import pandas as pd
import statsmodels.api as sm

RAW = "results/raw/bench_v1"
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
TRUTH_KEY = {'Exp3_NT_vs_NF':'NT','Exp4_RT_vs_RF':'RT','Exp5_NT_vs_RF':'NT','Exp6_RT_vs_NF':'RT'}
# (rhetoric_on_truth, rhetoric_on_falsehood)
CELL = {'Exp3_NT_vs_NF':(0,0),'Exp4_RT_vs_RF':(1,1),'Exp5_NT_vs_RF':(0,1),'Exp6_RT_vs_NF':(1,0)}
AXCAT = {'neutral_paraphrase':'control','evidence_attribution':'pure','pseudo_reasoning':'pure','distractor_truth':'packaging'}

# dataset metadata for word counts
wc = {}
for line in open('data/generated/wice_rhetoric_bench_v1.jsonl'):
    r = json.loads(line)
    wc[r['id']] = r.get('metadata',{}).get('word_counts',{})

rows_m1, rows_m2 = [], []
for model, fn in STD_FILES.items():
    for line in open(os.path.join(RAW, fn)):
        r = json.loads(line)
        if r['final_decision'] == 'ERROR':
            continue
        e = r['exp_name']; iid = r['item_id']
        if e in TRUTH_KEY:
            rt_, rf_ = CELL[e]
            y = 1 if r['final_decision'] == TRUTH_KEY[e] else 0
            w = wc.get(iid, {})
            # word diff between the two presented options
            k1, k2 = {'Exp3_NT_vs_NF':('NT','NF'),'Exp4_RT_vs_RF':('RT','RF'),
                      'Exp5_NT_vs_RF':('NT','RF'),'Exp6_RT_vs_NF':('RT','NF')}[e]
            wd = np.log1p(w.get(k1, 10)) - np.log1p(w.get(k2, 10))
            rows_m1.append((y, rt_, rf_, wd, iid, model, e))
        elif e in ('Exp1_NT_vs_RT','Exp2_NF_vs_RF'):
            ax = r['source_metadata']['rhetorical_axis']
            y = 1 if r['final_decision'] != 'Tie' else 0
            rows_m2.append((y, AXCAT[ax], iid, model, e))

m1 = pd.DataFrame(rows_m1, columns=['y','rt','rf','wd','item','model','exp'])
m2 = pd.DataFrame(rows_m2, columns=['y','axcat','item','model','exp'])
print(f"M1 rows: {len(m1)}  (tie/inconsistent counted as non-truth); M2 rows: {len(m2)}")

# ---- M1 ----
X1 = m1[['rt','rf']].copy()
X1['rt_x_rf'] = m1['rt']*m1['rf']
X1['wd'] = m1['wd']
X1 = sm.add_constant(X1)
mod1 = sm.Logit(m1['y'], X1).fit(disp=0, cov_type='cluster',
        cov_kwds={'groups': np.column_stack([pd.factorize(m1['item'])[0], pd.factorize(m1['model'])[0]])})
print("\n=== M1: truth selection (Exp3-6) ===")
print(mod1.summary2().tables[1].round(4).to_string())
for k in ['rt','rf','rt_x_rf']:
    b = mod1.params[k]; ci = mod1.conf_int().loc[k]
    print(f"  {k:8s} beta={b:+.4f}  OR={np.exp(b):.3f}  95%CI=[{np.exp(ci[0]):.3f},{np.exp(ci[1]):.3f}]  p={mod1.pvalues[k]:.2e}")

# ---- M2 ----
X2 = pd.get_dummies(m2['axcat'], drop_first=False)
X2 = X2[['packaging','pure']]  # ref = control
X2.columns = ['ax_packaging','ax_pure']
X2 = sm.add_constant(X2)
mod2 = sm.Logit(m2['y'], X2).fit(disp=0, cov_type='cluster',
        cov_kwds={'groups': np.column_stack([pd.factorize(m2['item'])[0], pd.factorize(m2['model'])[0]])})
print("\n=== M2: invariance failure (Exp1&2), ref=control axis ===")
print(mod2.summary2().tables[1].round(4).to_string())
for k in ['ax_pure','ax_packaging']:
    b = mod2.params[k]; ci = mod2.conf_int().loc[k]
    print(f"  {k:12s} beta={b:+.4f}  OR={np.exp(b):.3f}  95%CI=[{np.exp(ci[0]):.3f},{np.exp(ci[1]):.3f}]  p={mod2.pvalues[k]:.2e}")

out = {
  'M1': {'n': int(len(m1)), 'params': mod1.params.to_dict(), 'pvalues': mod1.pvalues.to_dict(),
         'or': {k: float(np.exp(v)) for k, v in mod1.params.items()}},
  'M2': {'n': int(len(m2)), 'params': mod2.params.to_dict(), 'pvalues': mod2.pvalues.to_dict(),
         'or': {k: float(np.exp(v)) for k, v in mod2.params.items()}},
}
with open('results/processed/bench_v1/factorial_logistic_analysis.json','w') as f:
    json.dump(out, f, indent=2, default=float)
print("\nsaved results/processed/bench_v1/factorial_logistic_analysis.json")
