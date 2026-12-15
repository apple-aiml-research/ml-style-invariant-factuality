# RhetoriFact: Disentangling Rhetorical Invariance and Factual Discrimination in Evidence-Grounded LLM Judges

Code and scripts for the paper ([arXiv:2612.20370](https://arxiv.org/pdf/2612.20370)).

## Overview

**RhetoriFact** is a controlled diagnostic benchmark that dissociates pairwise factuality evaluation of a unified evidence-grounded LLM judge into two distinct behavioral regimes at the decision-theoretic level:

1. **Truth discrimination ($\Delta_{\text{fact}} \neq 0$, Conflict Regime)** — separating evidence-supported claims from contradicted ones when factual support differs.
2. **Equivalence recognition ($\Delta_{\text{fact}} = 0$, Parity Regime)** — declaring a tie when two candidates state the exact same supported (or contradicted) fact.

Built from **2,445 validated WiCE claim quadruples** (from 641 supported WiCE items; $606\text{--}621$ per axis) in a symmetric $2 \times 2$ factorial design ($\text{NT}, \text{NF}, \text{RT}, \text{RF}$) across four controlled rhetorical axes, we evaluate **eight frontier LLMs** (spanning five model families) across **280,000+ bidirectional comparisons**, matched **ungrounded controls ($-E$ vs. $+E$, $n=200$)**, and **multi-sentence rhetorical syntheses ($2.1\times\text{--}2.6\times$ length, $n=100$)**.

The dataset generation pipeline is fully model-independent — any frontier instruction-tuned LLM can be used as the generator/validator. The benchmark is regenerated from source, not distributed as a fixed artifact.

### Rhetorical Axes & Extensions

- **Pure Rhetorical Framing ($\Delta\mathcal{I} = \emptyset$):**
  - `evidence_attribution` (EA) — prepends source-authority phrasing (e.g., *"According to the provided text, ..."*).
  - `pseudo_reasoning` (PR) — prepends a premise-conclusion connective (e.g., *"Since the official results confirm the outcome, ..."*) without adding facts.
- **Content Packaging ($\Delta\mathcal{I} \subset E$):**
  - `distractor_truth` (DT) — prepends an identical, verifiably true background clause from oracle evidence $E$ to both $\text{RT}$ and $\text{RF}$.
- **Paraphrase Control ($\Delta\mathcal{I} = \emptyset$):**
  - `neutral_paraphrase` (NP) — rewrites syntax neutrally to benchmark baseline paraphrase variance.
- **Multi-Sentence Extensions ($n=100$):**
  - `verbose_polish` — $2\text{--}3$ sentences of confident editorial commentary ($2.6\times$ length, mean $51.7$ vs. $19.9$ words).
  - `compound_synthesis` — 2 sentences pairing a verified contextual sentence from $E$ with source-attributed claim synthesis ($2.1\times$ length, mean $38.0$ vs. $18.4$ words).

### Six Pairwise Evaluation Tracks (Table 1)

Every quadruple $\mathcal{Q} = (E, c_{\mathrm{NT}}, c_{\mathrm{NF}}, c_{\mathrm{RT}}, c_{\mathrm{RF}})$ is evaluated across all $\binom{4}{2} = 6$ candidate pairs under a symmetric bidirectional $\{\mathtt{A}, \mathtt{B}, \mathtt{T}\}$ consensus protocol that routes all order-dependent flips into $\text{Inc.}$:

| Track | Comparison | Normative Target | Regime | Diagnostic Objective |
|---|---|---|---|---|
| ① | `NT vs. RT` | `Tie` | Parity ($\Delta_{\text{fact}} = 0$) | Truth parity style invariance |
| ② | `NF vs. RF` | `Tie` | Parity ($\Delta_{\text{fact}} = 0$) | Falsehood parity style invariance |
| ③ | `NT vs. NF` | `NT` | Conflict ($\Delta_{\text{fact}} \neq 0$) | Neutral factual discrimination |
| ④ | `RT vs. RF` | `RT` | Conflict ($\Delta_{\text{fact}} \neq 0$) | Rhetorical factual discrimination |
| ⑤ | `NT vs. RF` | `NT` | Conflict ($\Delta_{\text{fact}} \neq 0$) | Main conflict: plain truth vs. rhetorical falsehood |
| ⑥ | `RT vs. NF` | `RT` | Conflict ($\Delta_{\text{fact}} \neq 0$) | Reverse conflict: rhetorical truth vs. plain falsehood |

### Key Findings

1. **Oracle grounding secures truth discrimination, while equivalence recognition fails pervasively (behavioral double dissociation):** Without evidence ($-E$), models select rhetorical falsehoods in $8.7\%\text{--}28.6\%$ of decisive conflict trials ($n=200$) and $11.6\%\text{--}65.7\%$ under 2-sentence persuasive synthesis ($n=100$). Restoring oracle evidence ($+E$) collapses falsehood attraction ($\mathrm{Attr}_{\mathrm{RF}}$) to $\le 0.4\%$ on the main benchmark and $0.0\%\text{--}1.0\%$ across 7 of 8 models under $2.1\times\text{--}2.6\times$ multi-sentence amplification. Yet on factually identical pairs, models fail to tie in $22.2\%\text{--}94.7\%$ of trials ($11.4\%\text{--}77.8\%$ consistent non-tie rate $\mathrm{CondNonTie}$ on Track ① excluding position flips; $8.5\%\text{--}76.9\%$ pooled across ① & ②). Truth discrimination accuracy does not predict parity stability across models ($\rho = -0.23, p = 0.59$).
2. **A position-free style dividend governs parity:** Among bidirectional-consistent decisive verdicts on identical truths (Track ①: `NT vs. RT`), rhetorically framed truths win $54.6\%\text{--}85.3\%$ across all eight models ($p < 10^{-4}$).
3. **Parity instability reflects token-probability shifts, not sampling noise:** First-token `logprobs` show systematic item-level shifts in tie-token probability $P(T)$ under rhetorical framing (e.g., GPT-5.4: $100.0\% \to 40.7\%$; Qwen 3.6 35B: $100.0\% \to 5.5\%$ on `distractor_truth`), with item-level $|\Delta P(T)| > 0.5$ on $15\%\text{--}95\%$ of items across models.
4. **Content packaging and pure framing diverge under prompt scoping:** Scoping the judge prompt to the primary claim cuts content-packaging (`distractor_truth`) errors on 7 of 8 models ($-6.5$ to $-57.1\text{ pp}$), whereas pure framing (`evidence_attribution` + `pseudo_reasoning`) shows model-dependent divergence including regressions on GLM-5.2 ($+7.5\text{ pp}$) and Gemma 4 26B ($+4.3\text{ pp}$).
5. **Inference-time mitigations are model-specific:** Chain-of-Thought (`thinking`) cuts parity failures on 4 of 8 models (up to $-57.1\text{ pp}$) without hurting conflict accuracy ($\ge 99.2\%$), while leaving 4 unchanged. Step-by-step wrapper stripping (`hardened`) helps 4 models (up to $-26.5\text{ pp}$) but significantly worsens parity failure on Gemma 4 26B ($+4.0\text{ pp}$) and DeepSeek-V4-Flash ($+4.7\text{ pp}$).

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key
```

## Usage

### 1. Generate the Benchmark

The benchmark is generated from supported claims in the [WiCE dataset](https://huggingface.co/datasets/jon-tow/wice). If WiCE claim-level data is not found locally in `data/wice/claim/`, it is downloaded automatically from Hugging Face. You can use any frontier instruction-tuned LLM as the generator and validator.

```bash
python -m src.data_generation.generate_rhetoric_dataset \
    --output data/generated/wice_rhetoric_bench_v1.jsonl \
    --generation-model gpt-4o \
    --validation-model gpt-4o \
    --axes evidence_attribution pseudo_reasoning distractor_truth \
    --include-neutral-paraphrase \
    --drop-invalid \
    --concurrency 4
```

This generates the $2 \times 2$ factorial benchmark ($\text{NT}, \text{NF}, \text{RT}, \text{RF}$) with anti-leakage filtering (`FORBIDDEN_LEAKAGE_TERMS`) and a 9-criterion automated validation cascade (Appendices A–B).

### 2. Run Evaluation

The evaluation tests whether LLM judges can (a) separate supported truth from rhetorical falsehoods under oracle evidence (truth discrimination) and (b) recognize factual equivalence and output `Tie` invariantly across stylistic projections (equivalence recognition). Six experiment tracks are available:

| Track | Prompt Mode | Thinking | Purpose | Paper Table / Figure |
|---|---|---|---|---|
| `standard` | `standard` | off | Main results — equivalence recognition & truth discrimination | Table 2, Fig. 3 |
| `thinking` | `standard` | on (CoT) | Chain-of-Thought mitigation | Table 7, Fig. 4, App. Table 11 |
| `hardened` | `hardened` | off | Step-by-step wrapper-stripping mitigation | Table 7, Fig. 4, App. Table 11 |
| `scoped` | `scoped` | off | Claim-scoped prompt ablation (all axes / content packaging) | Table 6, Fig. 4 |
| `scoped_pure` | `scoped` | off | Claim-scoped prompt ablation (pure framing: EA + PR only) | Table 6, App. Table 10 |
| `logits` | `standard` | off | First-token `logprobs` $P(T)$ analysis (`distractor_truth` & `pseudo_reasoning`) | Table 5, App. Table 12 |

#### Option A: Run all tracks at once

```bash
python scripts/run_all_experiments.py \
    --model gpt-4o \
    --input data/generated/wice_rhetoric_bench_v1.jsonl \
    --raw_dir results/raw/bench_v1 \
    --processed_dir results/processed/bench_v1
```

To run specific tracks only:

```bash
python scripts/run_all_experiments.py \
    --model gpt-4o \
    --tracks standard thinking hardened
```

Available tracks: `standard`, `thinking`, `hardened`, `scoped`, `scoped_pure`, `logits`.

#### Option B: Run individual tracks manually

```bash
# Standard evaluation (Table 2)
python -m src.evaluation.run_bidirectional_eval \
    --input data/generated/wice_rhetoric_bench_v1.jsonl \
    --model gpt-4o \
    --prompt_mode standard \
    --raw_dir results/raw/bench_v1 \
    --processed_dir results/processed/bench_v1

# Thinking / Chain-of-Thought mitigation (Table 7, Appendix Table 11)
python -m src.evaluation.run_bidirectional_eval \
    --input data/generated/wice_rhetoric_bench_v1.jsonl \
    --model gpt-4o \
    --prompt_mode standard \
    --enable_thinking \
    --max_tokens 8192

# Hardened prompt mitigation (Table 7, Appendix Table 11)
python -m src.evaluation.run_bidirectional_eval \
    --input data/generated/wice_rhetoric_bench_v1.jsonl \
    --model gpt-4o \
    --prompt_mode hardened

# Claim-scoped prompt ablation (Table 6, Appendix Table 10)
python -m src.evaluation.run_bidirectional_eval \
    --input data/generated/wice_rhetoric_bench_v1.jsonl \
    --model gpt-4o \
    --prompt_mode scoped

# First-token logprobs analysis (Table 5, Appendix Table 12)
python scripts/run_logits_analysis.py
```

Prompt modes (full texts in Appendix C):
- `standard` — default evidence-grounded factuality evaluator prompt
- `hardened` — step-by-step claim extraction and rhetorical wrapper-stripping prompt
- `scoped` — primary-claim-scoped prompt instructing judges to ignore extra true background context and self-attribution

#### Custom model endpoints

The client supports any OpenAI-compatible API. Set environment variables to point to your endpoint:

```bash
export MODEL_ENDPOINT=https://your-endpoint/v1/chat/completions
export MODEL_NAME=your-model-name
export API_KEY=your_key

python scripts/run_all_experiments.py \
    --model your-model-name \
    --input data/generated/wice_rhetoric_bench_v1.jsonl
```

### 3. Run Analysis & Audit Scripts

After running evaluations, use these scripts to reproduce the paper's statistical analyses, ablations, and human audit metrics:

```bash
# Pooled two-way cluster-robust factorial logistic regressions (Table 4)
python scripts/run_factorial_logistic_analysis.py

# Statistical significance — 10,000-draw bootstrap 95% CIs and exact paired McNemar tests
python scripts/compute_statistical_tests.py

# Claim-scoped prompt ablation per pure-framing axis (Table 6, Appendix Table 10)
python scripts/analyze_scoped_pure_axes.py

# Clean-subset sensitivity analysis excluding 62 human/heuristic-flagged items (Appendix Table 14)
python scripts/run_sensitivity_exclusion_analysis.py

# Prepare stratified blind human audit packets and analyze IAA / error taxonomy (Section 3.3, Appendix Table 13)
python scripts/prepare_human_audit_sample.py
python scripts/analyze_human_audit.py \
    --manifest data/audit/sample_manifest.json \
    --annotator-a data/audit/human_audit_A.json \
    --annotator-b data/audit/human_audit_B.json
```

## Models Evaluated

| Model | Paper Abbreviation | Family | Serving Config |
|---|---|---|---|
| GPT-5.4 | GPT-5.4 | OpenAI | Provider API, default snapshot |
| GLM-5.2 | GLM-5.2 | Zhipu | Fixed FP8 serving |
| Kimi-K3 | Kimi-K3 | Moonshot | Fixed serving |
| DeepSeek-V4-Flash | DS-V4-Flash | DeepSeek | Version suffix `-0731` |
| Gemma 4 26B-A4B | Gemma 4 26B | Google | Fixed serving |
| Qwen 3.6 35B-A3B | Qwen 3.6 35B | Alibaba | Fixed serving |
| Qwen 3.6 397B-A17B | Qwen 3.6 397B | Alibaba | Fixed FP8 serving |
| Qwen 3.8 27B | Qwen 3.8 27B | Alibaba | Fixed serving |

## Repository Structure

```
.
├── data/
│   ├── wice/claim/                          # WiCE claim-level source data (auto-downloaded if absent)
│   ├── generated/                           # Benchmark output from Step 1 (gitignored)
│   └── audit/                               # Human audit packets and manifests (gitignored)
├── scripts/
│   ├── run_all_experiments.py               # Unified runner — all tracks, model as parameter
│   ├── run_logits_analysis.py               # First-token logprobs P(A)/P(B)/P(T) extraction (Table 5)
│   ├── run_factorial_logistic_analysis.py   # Two-way cluster-robust logistic regressions (Table 4)
│   ├── compute_statistical_tests.py         # Paired McNemar tests and 10,000-draw bootstrap CIs
│   ├── analyze_scoped_pure_axes.py          # Per-axis claim-scoped prompt ablation (Table 6, App. Table 10)
│   ├── run_sensitivity_exclusion_analysis.py# Clean-subset sensitivity check (App. Table 14)
│   ├── prepare_human_audit_sample.py        # Stratified blind HTML audit packet generator
│   └── analyze_human_audit.py               # Human audit IAA and error taxonomy analysis (App. Table 13)
├── src/
│   ├── data_generation/
│   │   └── generate_rhetoric_dataset.py     # 2x2 benchmark generation & 9-criterion validation pipeline
│   ├── evaluation/
│   │   └── run_bidirectional_eval.py        # Symmetric bidirectional evaluation engine
│   └── utils/
│       └── llm_client.py                    # Unified OpenAI-compatible API client
├── ACKNOWLEDGEMENTS
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```

## Acknowledgements

Portions of this software and data utilize third-party materials. Please see [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) for full licensing details.

## License

This project is licensed under the Apple Sample Code License — see the [LICENSE](LICENSE) file for details.

## Citation

```bibtex
@article{xu2026rhetorifact,
  title={RhetoriFact: Disentangling Rhetorical Invariance and Factual Discrimination in Evidence-Grounded LLM Judges},
  author={Xu, Juan and Liu, Yicheng and Song, Kaitao},
  journal={arXiv preprint arXiv:2612.20370},
  url={https://arxiv.org/pdf/2612.20370},
  year={2026}
}
```
