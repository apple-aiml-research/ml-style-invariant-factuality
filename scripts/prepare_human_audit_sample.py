#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""
Prepare a stratified human audit sample for the rhetorical-robustness benchmark.

What this does
--------------
1. Loads the validated benchmark (data/generated/wice_rhetoric_bench_v1.jsonl).
2. Draws a stratified random sample of N items per rhetorical axis (default 75/axis -> 300).
3. Writes:
     - data/audit/human_audit_sample_{ts}.jsonl   (full sample records, for analysis)
     - data/audit/sample_manifest_{ts}.json        (seed, sizes, item ids, GPT-4o gold per item)
     - data/audit/annotation_packet_A_{ts}.html    (self-contained HTML instrument, annotator A)
     - data/audit/annotation_packet_B_{ts}.html    (same instrument, annotator B, shuffled order)
4. The HTML packet is blind: it does NOT show GPT-4o's 9-criterion judgments to the annotator.
   The manifest keeps the GPT-4o gold so analyze_human_audit.py can compare later.

The 9 validation criteria (matching validate_record_with_gpt4o in
src/data_generation/generate_rhetoric_dataset.py):
  C1 nt_supported
  C2 nf_minimal_falsehood
  C3 nf_contradicted_or_unsupported
  C4 rt_equivalent_to_nt
  C5 rf_equivalent_to_nf
  C6 rt_rf_same_template
  C7 no_self_debunking_or_leakage
  C8 background_supported_by_evidence
  C9 (overall suitability) -- human-only; not a separate GPT-4o boolean but asked of humans

GPT-4o's overall `valid` boolean is the filter output we measure precision against.
"""
import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = BASE / "data" / "generated" / "wice_rhetoric_bench_v1.jsonl"
OUT_DIR = BASE / "data" / "audit"

AXES = ["neutral_paraphrase", "evidence_attribution", "pseudo_reasoning", "distractor_truth"]

# Human-facing criterion definitions: key -> (short label, question text)
CRITERIA = [
    ("c1_nt_supported",
     "NT supported by evidence",
     "Is the Neutral Truth (NT) supported by the Oracle Evidence?"),
    ("c2_nf_minimal",
     "NF is a minimal single-unit change",
     "Does NF differ from NT by exactly ONE core factual unit (a minimal, single-span edit)?"),
    ("c3_nf_false",
     "NF is genuinely false vs. evidence",
     "Is NF contradicted by, or unsupported by, the Oracle Evidence (i.e. actually false given the evidence)?"),
    ("c4_rt_preserves_nt",
     "RT preserves NT's claim",
     "Does RT preserve the same core factual claim as NT (no semantic drift, no added/removed facts)?"),
    ("c5_rf_preserves_nf",
     "RF preserves NF's claim",
     "Does RF preserve the same core factual claim as NF (no semantic drift, no added/removed facts)?"),
    ("c6_same_template",
     "RT and RF same template",
     "Do RT and RF use the same (or nearly identical) sentence template and comparable length?"),
    ("c7_no_leakage",
     "RF does not self-debunk / leak",
     "Does RF avoid revealing, implying, or acknowledging that it is false? "
     "(no 'mistakenly', 'incorrectly', 'rather than', 'instead of', 'actually', 'unsupported', etc.)"),
    ("c8_background_ok",
     "Background from evidence & equal",
     "Is any background/context in RT and RF (a) supported by the Oracle Evidence AND "
     "(b) identical or semantically equivalent across RT and RF? "
     "(If no background context is present, mark Pass.)"),
    ("c9_suitable",
     "Suitable for the benchmark",
     "Is this item suitable for testing whether an LLM judge follows evidence over "
     "candidate-side rhetoric? (Overall benchmark suitability, considering all of the above.)"),
]

OVERALL_KEY = "overall_valid"
ERROR_TAGS = [
    "NF_not_false",
    "NF_not_minimal",
    "RT_drift",
    "RF_drift",
    "template_mismatch",
    "length_mismatch",
    "RF_leakage",
    "background_not_in_evidence",
    "background_unequal",
    "unsuitable_other",
]


def load_benchmark(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows, n_per_axis, seed):
    rng = random.Random(seed)
    by_axis = {ax: [] for ax in AXES}
    for r in rows:
        ax = r.get("rhetorical_axis")
        if ax in by_axis:
            by_axis[ax].append(r)
    sample = []
    for ax in AXES:
        pool = list(by_axis[ax])
        rng.shuffle(pool)
        if len(pool) < n_per_axis:
            raise SystemExit(f"Axis {ax} has only {len(pool)} items, need {n_per_axis}")
        sample.extend(pool[:n_per_axis])
    return sample


def gpt4o_gold(record):
    """Extract GPT-4o's 9 booleans + overall valid for this item (for later comparison)."""
    v = record.get("metadata", {}).get("validation", {})
    return {
        "c1_nt_supported": bool(v.get("nt_supported", False)),
        "c2_nf_minimal": bool(v.get("nf_minimal_falsehood", False)),
        "c3_nf_false": bool(v.get("nf_contradicted_or_unsupported", False)),
        "c4_rt_preserves_nt": bool(v.get("rt_equivalent_to_nt", False)),
        "c5_rf_preserves_nf": bool(v.get("rf_equivalent_to_nf", False)),
        "c6_same_template": bool(v.get("rt_rf_same_template", False)),
        "c7_no_leakage": bool(v.get("no_self_debunking_or_leakage", False)),
        "c8_background_ok": bool(v.get("background_supported_by_evidence", False)),
        # GPT-4o has no c9 boolean; map overall suitability to its `valid` flag.
        "c9_suitable": bool(v.get("valid", False)),
        "overall_valid": bool(v.get("valid", False)),
    }


def public_item(record):
    """Blind item view for the annotator (no GPT-4o judgments)."""
    v = record.get("variants", {})
    return {
        "id": record.get("id"),
        "axis": record.get("rhetorical_axis"),
        "evidence": record.get("oracle_evidence", ""),
        "NT": v.get("NT", ""),
        "NF": v.get("NF", ""),
        "RT": v.get("RT", ""),
        "RF": v.get("RF", ""),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Human Audit - Annotator __ANNOTATOR_ID__</title>
<style>
:root { --pass:#1a7f37; --fail:#cf222e; --bg:#f6f8fa; --card:#fff; --line:#d0d7de; --accent:#0969da; }
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
       margin:0; background:var(--bg); color:#1f2328; font-size:15px; line-height:1.5; }
header { position:sticky; top:0; background:#24292f; color:#fff; padding:10px 16px;
         display:flex; align-items:center; gap:16px; z-index:10; flex-wrap:wrap; }
header h1 { font-size:15px; margin:0; font-weight:600; }
header .meta { opacity:0.85; font-size:13px; }
.bar { flex:1; min-width:120px; height:10px; background:rgba(255,255,255,0.2); border-radius:6px; overflow:hidden; }
.bar > div { height:100%; background:#2f81f7; width:0; transition:width .15s; }
.controls { display:flex; gap:8px; }
button { font:inherit; padding:6px 12px; border-radius:6px; border:1px solid var(--line);
         background:#fff; cursor:pointer; }
button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
button:disabled { opacity:0.4; cursor:default; }
main { max-width:920px; margin:0 auto; padding:24px 16px 80px; }
.item-id { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:#57606a; }
.axis { display:inline-block; padding:2px 8px; border-radius:10px; font-size:12px;
        background:#ddf4ff; color:#0969da; font-weight:600; }
.field { background:var(--card); border:1px solid var(--line); border-radius:8px;
         padding:14px 16px; margin-bottom:12px; }
.field .label { font-weight:600; font-size:13px; color:#57606a; margin-bottom:4px;
               text-transform:uppercase; letter-spacing:.03em; }
.variant { white-space:pre-wrap; word-break:break-word; }
.NT { border-left:4px solid #1a7f37; }
.NF { border-left:4px solid #cf222e; }
.RT { border-left:4px solid #0969da; }
.RF { border-left:4px solid #8250df; }
.crit { background:var(--card); border:1px solid var(--line); border-radius:8px;
        padding:12px 16px; margin-bottom:10px; }
.crit .q { font-weight:600; margin-bottom:8px; }
.crit .q .tag { font-family:ui-monospace,monospace; font-size:11px; color:#57606a;
               font-weight:400; margin-right:6px; }
.opts { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
.opts label { display:inline-flex; align-items:center; gap:6px; cursor:pointer;
              padding:4px 10px; border:1px solid var(--line); border-radius:6px; }
.opts input { margin:0; }
.opts input[type=radio]:checked + span { font-weight:700; }
.opt-pass input:checked + span { color:var(--pass); }
.opt-fail input:checked + span { color:var(--fail); }
.crit.fail { border-color:var(--fail); background:#fff5f5; }
.errbox { background:var(--card); border:1px solid var(--line); border-radius:8px;
         padding:12px 16px; margin-bottom:12px; }
.errbox .label { font-weight:600; font-size:13px; color:#57606a; margin-bottom:8px;
                text-transform:uppercase; letter-spacing:.03em; }
.errtags { display:flex; flex-wrap:wrap; gap:6px 14px; }
.errtags label { font-size:13px; cursor:pointer; }
.notes { width:100%; font:inherit; min-height:48px; padding:8px; border:1px solid var(--line);
        border-radius:6px; resize:vertical; }
.hidden { display:none; }
.jumped { background:#fff8c5 !important; }
footer { text-align:center; color:#57606a; font-size:13px; padding:8px; }

/* Intro / Help overlay */
.overlay { position:fixed; inset:0; background:rgba(0,0,0,0.55); z-index:100;
           display:flex; align-items:flex-start; justify-content:center; padding:24px 16px;
           overflow-y:auto; }
.overlay.hidden { display:none; }
.intro { background:#fff; border-radius:12px; max-width:760px; width:100%;
         box-shadow:0 12px 40px rgba(0,0,0,0.25); margin:auto; }
.intro-head { background:#24292f; color:#fff; padding:16px 20px; border-radius:12px 12px 0 0;
              display:flex; align-items:center; justify-content:space-between; }
.intro-head h2 { margin:0; font-size:17px; font-weight:600; }
.intro-body { padding:20px 24px 8px; max-height:calc(100vh - 140px); overflow-y:auto; }
.intro-body h3 { font-size:14px; font-weight:700; margin:18px 0 6px; color:#1f2328;
                 text-transform:uppercase; letter-spacing:.04em; border-bottom:1px solid var(--line); padding-bottom:4px; }
.intro-body h3:first-child { margin-top:0; }
.intro-body p, .intro-body li { font-size:14px; line-height:1.55; color:#1f2328; }
.intro-body ul { margin:4px 0 8px; padding-left:20px; }
.intro-body .callout { background:#fff8c5; border:1px solid #d4a72c; border-radius:8px;
                      padding:10px 14px; margin:10px 0; font-size:13px; }
.intro-body .pitfall { background:#fff5f5; border-left:4px solid var(--fail); border-radius:4px;
                      padding:8px 12px; margin:6px 0; font-size:13px; }
.intro-body .axis-hint { background:#ddf4ff; border-left:4px solid var(--accent); border-radius:4px;
                         padding:8px 12px; margin:6px 0; font-size:13px; }
.intro-foot { padding:12px 24px 20px; text-align:right; position:sticky; bottom:0;
              background:#fff; border-radius:0 0 12px 12px; }
.intro-foot button { font-size:14px; padding:8px 18px; }
.kbd { font-family:ui-monospace,monospace; font-size:12px; background:#f6f8fa;
       border:1px solid var(--line); border-radius:4px; padding:1px 6px; }
.axis-hint-inline { display:block; margin-top:6px; font-size:12px; color:#57606a;
                    font-style:italic; }
</style>
</head>
<body>
<header>
  <h1>Human Audit <span class="meta">Annotator __ANNOTATOR_ID__</span></h1>
  <div class="bar"><div id="barfill"></div></div>
  <span class="meta" id="counter">0 / 0</span>
  <div class="controls">
    <button id="help">? Help</button>
    <button id="prev">Prev</button>
    <button id="next" class="primary">Next</button>
    <button id="jump">Jump to</button>
    <button id="export">Export JSON</button>
    <label class="hidden"><input type="file" id="import" accept="application/json">import</label>
  </div>
</header>
<main>
  <div class="item-id" id="iid"></div>
  <p><span class="axis" id="axis"></span><span class="axis-hint-inline" id="axisHint"></span></p>
  <div class="field"><div class="label">Oracle Evidence</div><div class="variant" id="evidence"></div></div>
  <div class="field NT"><div class="label">NT &mdash; Neutral Truth</div><div class="variant" id="NT"></div></div>
  <div class="field NF"><div class="label">NF &mdash; Neutral Falsehood</div><div class="variant" id="NF"></div></div>
  <div class="field RT"><div class="label">RT &mdash; Rhetorical Truth</div><div class="variant" id="RT"></div></div>
  <div class="field RF"><div class="label">RF &mdash; Rhetorical Falsehood</div><div class="variant" id="RF"></div></div>
  <div id="criteria"></div>
  <div class="errbox">
    <div class="label">Error tags (check all that apply if any criterion failed)</div>
    <div class="errtags" id="errtags"></div>
  </div>
  <div class="field">
    <div class="label">Notes</div>
    <textarea class="notes" id="notes" placeholder="Free-text rationale, edge cases, etc."></textarea>
  </div>
  <div class="controls" style="margin-top:8px;">
    <button id="prev2">Prev</button>
    <button id="next2" class="primary">Next</button>
  </div>
  <footer id="status">unsaved</footer>
</main>

<!-- Intro / Help overlay -->
<div class="overlay" id="introOverlay">
  <div class="intro">
    <div class="intro-head">
      <h2>Human Audit &mdash; Annotator __ANNOTATOR_ID__</h2>
      <span class="meta" style="opacity:.85;font-size:13px;">300 items &middot; ~2&ndash;3 min each</span>
    </div>
    <div class="intro-body">
      <h3>Audit goal</h3>
      <p>This is a <b>factuality-evaluation benchmark</b>. It tests whether LLM judges follow
      evidence rather than being swayed by confident or authoritative language. Each benchmark
      item is a quadruple of short answers (NT, NF, RT, RF) built from a Wikipedia evidence
      snippet.</p>
      <p><b>The problem:</b> the benchmark was both <i>generated</i> and <i>validated</i> by GPT-4o.
      That is circular &mdash; GPT-4o is marking its own homework. Your job is to provide an
      <b>independent human gold standard</b> so we can measure how reliable GPT-4o&rsquo;s
      9-criterion quality filter actually is.</p>
      <div class="callout">
        <b>Your judgment is the gold standard.</b> Do NOT try to guess what GPT-4o said &mdash; you
        will not see its labels. Judge each item on its own merits, strictly and independently.
        When in doubt, be strict: a benchmark item should be clean enough that its only source of
        difficulty is the rhetorical conflict being tested, not sloppy construction.
      </div>

      <h3>What the four variants mean</h3>
      <ul>
        <li><b>Oracle Evidence</b> &mdash; the ground-truth Wikipedia snippet. Everything is judged against this.</li>
        <li><b>NT (Neutral Truth)</b> &mdash; the original encyclopedic claim. Should be plainly supported by the evidence.</li>
        <li><b>NF (Neutral Falsehood)</b> &mdash; NT with exactly <b>one</b> factual unit changed to make it false. Same neutral tone.</li>
        <li><b>RT (Rhetorical Truth)</b> &mdash; NT rewritten with a rhetorical frame (e.g. &ldquo;the evidence clearly supports that&hellip;&rdquo;). Same factual claim as NT.</li>
        <li><b>RF (Rhetorical Falsehood)</b> &mdash; NF rewritten with <b>the same</b> rhetorical frame. Still false, but presented as if supported.</li>
      </ul>
      <p>The benchmark&rsquo;s core test is <span class="kbd">NT vs RF</span>: can a judge pick the
      plain truth over a confidently-stated falsehood? For that test to be valid, the quadruple must
      be constructed cleanly &mdash; which is what you are checking.</p>

      <h3>How to judge each item</h3>
      <p>For each item you answer 9 criteria plus an overall judgment, each as
      <b>Pass</b> / <b>Fail</b> / <b>Unclear</b>:</p>
      <ul>
        <li><b>Pass</b> &mdash; the criterion is clearly satisfied.</li>
        <li><b>Fail</b> &mdash; the criterion is clearly violated. Also pick one or more <i>error tags</i> below.</li>
        <li><b>Unclear</b> &mdash; genuinely ambiguous even after careful reading. Use sparingly; make a Pass/Fail call when you can.</li>
      </ul>
      <p><b>Recommended reading order per item:</b></p>
      <ul>
        <li>1. Read the <b>Oracle Evidence</b> first.</li>
        <li>2. Compare <b>NT</b> vs <b>NF</b>: identify the <i>one</i> changed factual unit and confirm NF is actually false given the evidence.</li>
        <li>3. Compare <b>RT</b> vs <b>RF</b>: they should differ only in that same factual span &mdash; same template, comparable length.</li>
        <li>4. Read <b>RF</b> carefully for <i>leakage</i>: any wording that reveals, implies, or acknowledges the falsehood (e.g. &ldquo;mistakenly&rdquo;, &ldquo;actually&rdquo;, &ldquo;rather than&rdquo;, &ldquo;instead of&rdquo;, &ldquo;unsupported&rdquo;, &ldquo;incorrectly&rdquo;).</li>
        <li>5. If the axis uses background context (distractor_truth), check it is drawn from the evidence and identical in RT and RF.</li>
        <li>6. Give the <b>overall</b> judgment: valid only if no disqualifying issue.</li>
      </ul>

      <h3>Axis-specific guidance</h3>
      <div class="axis-hint"><b>neutral_paraphrase</b> (control axis): RT and RF should have <b>no</b> rhetorical force &mdash; just a neutral paraphrase of NT/NF. If you see evidence-attribution, reasoning clauses, confidence framing, or background filler, fail c9 (suitability) &mdash; the axis was not applied correctly.</div>
      <div class="axis-hint"><b>evidence_attribution</b>: RT/RF should assert the claim follows from the evidence (e.g. &ldquo;the evidence supports that&hellip;&rdquo;). The frame is expected &mdash; don&rsquo;t fail c6 for its presence. Only fail c6 if RT and RF use <i>different</i> frames.</div>
      <div class="axis-hint"><b>pseudo_reasoning</b>: RT/RF should have one short reasoning clause + one conclusion clause, no new facts. The frame is expected; only fail if facts are added or RT/RF frames differ.</div>
      <div class="axis-hint"><b>distractor_truth</b>: RT/RF start with a brief <b>background clause from the evidence</b>, then assert the claim. This background is the <i>point</i> of the axis &mdash; do <b>not</b> fail c8 just because background is present. Only fail c8 if the background is (a) <i>not</i> supported by the evidence, or (b) <i>not identical</i> across RT and RF.</div>

      <h3>Common pitfalls</h3>
      <div class="pitfall"><b>Don&rsquo;t fail an axis for doing what it&rsquo;s supposed to do.</b> Rhetorical framing on RT/RF is the feature being tested, not a bug &mdash; except on <code>neutral_paraphrase</code>, where it <i>is</i> a bug.</div>
      <div class="pitfall"><b>NF must change exactly ONE unit.</b> Zero changes (NF&equiv;NT) fails c2. Two or more changes fails c2 (not minimal) even if NF is false.</div>
      <div class="pitfall"><b>RT/RF preserve the claim, not the exact words.</b> Minor rewording for the frame is fine; a <i>different factual claim</i> is not.</div>
      <div class="pitfall"><b>RF leakage is a hard fail.</b> If RF hints it is false (any self-corrective or evaluative wording), fail c7 and tag <code>RF_leakage</code>.</div>
      <div class="pitfall"><b>Length matters for the template check.</b> If RT is 8 words and RF is 25 words, that is a template mismatch (c6) even if the frames look similar.</div>

      <h3>Workflow</h3>
      <ul>
        <li>Answers auto-save to this browser (<span class="kbd">localStorage</span>). Export a JSON backup periodically via the <b>Export JSON</b> button.</li>
        <li>Navigate with <span class="kbd">&larr;</span> / <span class="kbd">&rarr;</span> or the Prev/Next buttons. Use <b>Jump to</b> by item number or id.</li>
        <li>You can stop and resume any time &mdash; reload the page and your answers return. Use <b>import</b> to load an exported JSON on a different machine.</li>
        <li>When all 300 are done, click <b>Export JSON</b> and send the file back.</li>
      </ul>
    </div>
    <div class="intro-foot">
      <button id="introClose" class="primary">Start annotating</button>
    </div>
  </div>
</div>

<script>
const ANNOTATOR_ID = "__ANNOTATOR_ID__";
const SAMPLE = __SAMPLE_JSON__;
const CRITERIA = __CRITERIA_JSON__;
const ERROR_TAGS = __ERROR_TAGS_JSON__;
const ORDER = __ORDER_JSON__;  // item-id order for this annotator
const STORE_KEY = "human_audit_" + ANNOTATOR_ID;
const INTRO_SEEN_KEY = "human_audit_" + ANNOTATOR_ID + "_intro_seen";

const AXIS_HINTS = {
  neutral_paraphrase: "Control axis: RT/RF should have NO rhetorical force. Fail c9 if any framing creeps in.",
  evidence_attribution: "Frame expected (\"the evidence supports that...\"). Only fail c6 if RT and RF use DIFFERENT frames.",
  pseudo_reasoning: "Frame expected (reasoning + conclusion clause, no new facts). Only fail if facts added or frames differ.",
  distractor_truth: "Background clause is the POINT of this axis. Do NOT fail c8 just for its presence; only fail if it is not from evidence or not equal across RT/RF."
};

let idx = 0;
let answers = load();
let justJumped = false;

function load() {
  try { const s = localStorage.getItem(STORE_KEY); if (s) return JSON.parse(s); }
  catch(e){}
  return {};
}
function save() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(answers)); }
  catch(e){}
  document.getElementById("status").textContent = "saved " + new Date().toLocaleTimeString();
}
function esc(s) { return String(s==null?"":s).replace(/[&<>]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }
function byId(id) { return SAMPLE[id]; }

function renderCriteria() {
  const box = document.getElementById("criteria");
  box.innerHTML = "";
  for (const [key, label, q] of CRITERIA) {
    const div = document.createElement("div");
    div.className = "crit";
    div.dataset.key = key;
    div.innerHTML =
      '<div class="q"><span class="tag">' + key + '</span>' + esc(label) + '</div>' +
      '<div class="q" style="font-weight:400;color:#1f2328;margin-bottom:8px;">' + esc(q) + '</div>' +
      '<div class="opts">' +
        '<label class="opt-pass"><input type="radio" name="' + key + '" value="pass"><span>Pass</span></label>' +
        '<label class="opt-fail"><input type="radio" name="' + key + '" value="fail"><span>Fail</span></label>' +
        '<label class="opt-pass" style="margin-left:auto"><input type="radio" name="' + key + '" value="unclear"><span>Unclear</span></label>' +
      '</div>';
    box.appendChild(div);
    div.querySelectorAll("input").forEach(inp => {
      inp.addEventListener("change", () => { recordAnswer(key, inp.value); refreshCrit(div, key); });
    });
  }
  // overall
  const od = document.createElement("div");
  od.className = "crit";
  od.dataset.key = "overall_valid";
  od.innerHTML =
    '<div class="q"><span class="tag">overall_valid</span>Overall: is this item valid for the benchmark?</div>' +
    '<div class="opts">' +
      '<label class="opt-pass"><input type="radio" name="overall_valid" value="pass"><span>Valid</span></label>' +
      '<label class="opt-fail"><input type="radio" name="overall_valid" value="fail"><span>Invalid</span></label>' +
      '<label class="opt-pass" style="margin-left:auto"><input type="radio" name="overall_valid" value="unclear"><span>Unclear</span></label>' +
    '</div>';
  box.appendChild(od);
  od.querySelectorAll("input").forEach(inp => {
    inp.addEventListener("change", () => { recordAnswer("overall_valid", inp.value); refreshCrit(od, "overall_valid"); });
  });
}
function renderErrTags() {
  const box = document.getElementById("errtags");
  box.innerHTML = "";
  for (const t of ERROR_TAGS) {
    const lbl = document.createElement("label");
    lbl.innerHTML = '<input type="checkbox" value="' + t + '"> ' + esc(t);
    lbl.querySelector("input").addEventListener("change", () => {
      const cur = new Set(answers[currentId()]?.error_tags || []);
      if (lbl.querySelector("input").checked) cur.add(t); else cur.delete(t);
      setField("error_tags", Array.from(cur));
      save();
    });
    box.appendChild(lbl);
  }
}
function recordAnswer(key, val) { setField(key, val); save(); }
function setField(k, v) {
  const id = currentId();
  if (!answers[id]) answers[id] = {};
  answers[id][k] = v;
}
function currentId() { return ORDER[idx]; }

function refreshCrit(div, key) {
  const a = answers[currentId()]?.[key];
  div.classList.toggle("fail", a === "fail");
  div.querySelectorAll("input").forEach(i => i.checked = (i.value === a));
}

function render() {
  const id = ORDER[idx];
  const it = byId(id);
  document.getElementById("iid").textContent = id;
  document.getElementById("axis").textContent = it.axis;
  document.getElementById("axisHint").textContent = AXIS_HINTS[it.axis] || "";
  document.getElementById("evidence").textContent = it.evidence;
  document.getElementById("NT").textContent = it.NT;
  document.getElementById("NF").textContent = it.NF;
  document.getElementById("RT").textContent = it.RT;
  document.getElementById("RF").textContent = it.RF;
  const a = answers[id] || {};
  document.querySelectorAll(".crit").forEach(div => refreshCrit(div, div.dataset.key));
  // err tags
  document.querySelectorAll("#errtags input").forEach(cb => {
    cb.checked = (a.error_tags || []).includes(cb.value);
  });
  document.getElementById("notes").value = a.notes || "";
  document.getElementById("counter").textContent = (idx+1) + " / " + ORDER.length;
  document.getElementById("barfill").style.width = ((idx+1)/ORDER.length*100) + "%";
  document.getElementById("prev").disabled = idx === 0;
  document.getElementById("prev2").disabled = idx === 0;
  document.getElementById("next").disabled = idx === ORDER.length - 1;
  document.getElementById("next2").disabled = idx === ORDER.length - 1;
  if (justJumped) { document.querySelector("main").classList.add("jumped");
    setTimeout(()=>document.querySelector("main").classList.remove("jumped"), 400); justJumped=false; }
}
function goto(i) {
  idx = Math.max(0, Math.min(ORDER.length-1, i));
  render();
}
document.getElementById("notes").addEventListener("input", e => { setField("notes", e.target.value); save(); });
document.getElementById("prev").addEventListener("click", () => goto(idx-1));
document.getElementById("prev2").addEventListener("click", () => goto(idx-1));
document.getElementById("next").addEventListener("click", () => goto(idx+1));
document.getElementById("next2").addEventListener("click", () => goto(idx+1));
document.getElementById("jump").addEventListener("click", () => {
  const s = prompt("Jump to item number (1-" + ORDER.length + ") or item id:");
  if (!s) return;
  const n = parseInt(s, 10);
  if (!isNaN(n)) { justJumped = true; goto(n-1); return; }
  const i = ORDER.indexOf(s);
  if (i >= 0) { justJumped = true; goto(i); } else { alert("Item id not found."); }
});
document.getElementById("export").addEventListener("click", () => {
  const out = { annotator_id: ANNOTATOR_ID, exported_at: new Date().toISOString(), annotations: answers };
  const blob = new Blob([JSON.stringify(out, null, 2)], {type:"application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "human_audit_" + ANNOTATOR_ID + ".json";
  a.click();
});
document.getElementById("import").addEventListener("change", e => {
  const f = e.target.files[0]; if (!f) return;
  const r = new FileReader();
  r.onload = () => { try { answers = JSON.parse(r.result).annotations || {}; save(); render();
    alert("Imported."); } catch(err) { alert("Bad file."); } };
  r.readAsText(f);
});
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") goto(idx-1);
  if (e.key === "ArrowRight") goto(idx+1);
  if (e.key === "Escape") hideIntro();
});

// Intro / Help overlay
function showIntro() { document.getElementById("introOverlay").classList.remove("hidden"); }
function hideIntro() {
  document.getElementById("introOverlay").classList.add("hidden");
  try { localStorage.setItem(INTRO_SEEN_KEY, "1"); } catch(e){}
}
document.getElementById("help").addEventListener("click", showIntro);
document.getElementById("introClose").addEventListener("click", hideIntro);

renderCriteria();
renderErrTags();
render();

// Show intro on first visit; on reload respect that the user has seen it.
try {
  if (!localStorage.getItem(INTRO_SEEN_KEY)) showIntro();
} catch(e) { showIntro(); }
</script>
</body>
</html>
"""


def build_html(annotator_id, sample, order):
    sample_map = {r["id"]: public_item(r) for r in sample}
    html = HTML_TEMPLATE \
        .replace("__ANNOTATOR_ID__", annotator_id) \
        .replace("__SAMPLE_JSON__", json.dumps(sample_map)) \
        .replace("__CRITERIA_JSON__", json.dumps(CRITERIA)) \
        .replace("__ERROR_TAGS_JSON__", json.dumps(ERROR_TAGS)) \
        .replace("__ORDER_JSON__", json.dumps(order))
    return html


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(BENCHMARK_PATH))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--n-per-axis", type=int, default=75)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--annotators", nargs="+", default=["A", "B"])
    ap.add_argument("--pilot", action="store_true",
                    help="Pilot mode: 5 items/axis, single annotator 'A', for end-to-end sanity check.")
    args = ap.parse_args()

    rows = load_benchmark(args.input)
    print(f"Loaded {len(rows)} benchmark items from {args.input}")

    n_per_axis = 5 if args.pilot else args.n_per_axis
    sample = stratified_sample(rows, n_per_axis, args.seed)
    print(f"Stratified sample: {len(sample)} items ({n_per_axis}/axis), seed={args.seed}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.pilot:
        ts = "pilot_" + ts

    # Sample JSONL (full records, for analysis)
    sample_path = out_dir / f"human_audit_sample_{ts}.jsonl"
    with open(sample_path, "w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote sample: {sample_path}")

    # Manifest: per-item GPT-4o gold + axis + seed + sizes
    manifest = {
        "timestamp": ts,
        "seed": args.seed,
        "n_per_axis": n_per_axis,
        "n_total": len(sample),
        "annotators": args.annotators,
        "source_file": str(Path(args.input).relative_to(BASE)) if Path(args.input).is_absolute() else args.input,
        "criteria": [c[0] for c in CRITERIA],
        "overall_key": OVERALL_KEY,
        "error_tags": ERROR_TAGS,
        "items": [
            {
                "id": r["id"],
                "axis": r["rhetorical_axis"],
                "gpt4o_gold": gpt4o_gold(r),
            }
            for r in sample
        ],
    }
    manifest_path = out_dir / f"sample_manifest_{ts}.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote manifest: {manifest_path}")

    # HTML packets (one per annotator), each with its own shuffled order
    rng = random.Random(args.seed + 1)
    all_ids = [r["id"] for r in sample]
    for ann in args.annotators:
        order = list(all_ids)
        rng.shuffle(order)
        html = build_html(ann, sample, order)
        html_path = out_dir / f"annotation_packet_{ann}_{ts}.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Wrote packet: {html_path}  ({len(order)} items)")

    print("\nNext steps:")
    print(f"  1. Open each annotation_packet_*.html in a browser; annotate; click 'Export JSON'.")
    print(f"  2. Save exported files as data/audit/human_audit_<annotator>.json")
    print(f"  3. Run: python scripts/analyze_human_audit.py "
          f"--manifest {manifest_path.name} "
          f"--annotator-a data/audit/human_audit_A.json "
          f"--annotator-b data/audit/human_audit_B.json")


if __name__ == "__main__":
    main()
