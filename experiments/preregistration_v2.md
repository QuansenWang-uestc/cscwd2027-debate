# Preregistration v2: redesigned method, fresh held-out test (C1, REDESIGN_2026-11-23)

Written 2026-11-23 18:27-18:35 CST, BEFORE any fresh question was drawn or generated on.
At the time of writing: `data/*_fresh.jsonl` does not exist, no transcript with split `fresh` exists
(`ls results/gen | grep -c fresh` = 0), and `code/v2/prepare_fresh.py` has never been run.
The sha256 of this file is appended to `logs/v2/prereg_hash.txt` (with a timestamp) right after writing it, before
`prepare_fresh.py` is run.

## 1. Data roles

- **Development data** = every question used so far: the old v1 dev split (300 questions for Qwen2.5-3B, the first 200
  for the other two models) and the old v1 test split (first 300 of each 500-question test file), per benchmark.
  This gives 600 (Qwen2.5-3B) or 500 (gemma-2-2b-it, Qwen3-1.7B) development questions per (model, benchmark).
  All v2 design decisions below were made on these data only (18 transcript files, sha256 of their concatenation
  `1e66bb9b...a25a2a`; direct-answer signal files: 18, sha256 of their concatenation `9e548f18...3444`).
- **Fresh test** = new questions from the official test splits, disjoint from every question in any earlier data file.
  They are used exactly once, for the confirmatory evaluation below.

## 2. What development data showed (basis of the design; all numbers are development-data numbers)

- Sample-level answer selection does not beat plurality: confidence-weighted votes +0.1 pts (pooled over the 9
  settings, k = 3..12, `logs/v2/explore1.log`); a learned per-answer scorer -0.2 to +0.1 (`explore2.log`); learned
  aggregation over debate transcripts below independent votes (`explore3.log`).
- Same-model reviewer agents (selection without/with reasoning, per-candidate verification; `code/v2/gen_review.py`,
  config hash 0953f508) do NOT beat plurality on the disagreement questions for any of the three models
  (`logs/v2/explore4_*.log`; e.g. pooled k = 3: plurality 50.4 / 45.6 / 49.9 % vs best reviewer-only pick
  44.2 / 41.4 / 48.0 % for Qwen2.5-3B / gemma / Qwen3). This route was dropped.
- A **direct-answer "fast" agent** (same model, no reasoning, answer read from next-token probabilities;
  `code/v2/gen_score.py`, config hash 3551efa1) is complementary to chain-of-thought (CoT) votes: on ARC it alone reaches
  82.5 / 76.0 / 77.8 % vs single CoT agent 74.0 / 74.8 / 74.4 %; combined with 3 CoT votes it gains +1.1 pts pooled
  over the 9 settings (`logs/v2/explore5.log`).
- 5-fold cross-fitting inside each development set (knobs chosen on 4 folds, applied to the 5th, for all methods
  alike; `code/v2/crossfit.py`), pooled difference to the fold-wise dev-selected strongest baseline
  (`logs/v2/crossfit_r1.log`, `crossfit_r2*.log`; fold seeds 0/1/2):

  | variant | B = 4 | B = 6 |
  |---|---|---|
  | **pac** (selected) | +1.01 [+0.49, +1.53] / +1.16 / +1.41 | +0.71 [+0.23, +1.20] / +0.69 / +0.97 |
  | pac_k1 (>= 1 CoT sample) | +1.01 / +1.15 / +1.26 | +0.78 / +0.69 / +0.79 |
  | pact (ML temperature) | +0.83 (seed 0) | +0.62 (seed 0) |
  | old v1 controller | -0.94 / -1.07 / -0.67 | -0.27 / -0.40 / -0.53 |

  Selection rule (same as v1 R2): highest mean of the B = 4 and B = 6 cross-fitted differences, averaged over the
  three fold seeds: pac 0.99, pac_k1 0.95, pact (seed 0 only) 0.73. **pac is selected and frozen.**

## 3. Hypothesis

For teams of small open LLM agents on reasoning QA, adding one direct-answer fast agent whose answer distribution
enters Adaptive-Consistency's stopping rule as a Dirichlet prior (FPC, below) gives higher accuracy than the strongest
existing stopping/voting rule at the same average number of agent calls (B = 4 and B = 6 calls per question).

## 4. Method under test: FPC (fast-prior consistency) = `run_pac` in `code/v2/evallib2.py`

- Multiple choice (ARC, MMLU): the fast agent answers first (1 call; prompt in `gen_score.py`; distribution pi over the
  option letters after the forced prefix "The answer is ("). Pseudo-counts v(a) = c * pi(a) for every option a.
  Then CoT agents (the cached i.i.d. samples, Du et al. first-round prompt) are added one at a time; each valid answer
  adds 1 to v(answer). Before the first CoT sample and after each one, the Adaptive-Consistency Beta criterion is
  applied to the two largest values: stop when 1 - I_0.5(v1 + 1, v2 + 1) > thr; at most 12 CoT samples.
  Answer = argmax v (ties: earliest CoT appearance).
- Numeric (GSM8K): no fast call until two distinct CoT answers exist; then the fast agent scores every distinct
  candidate once (1 call per scored candidate, teacher-forced log-likelihood of " <answer>." after "The answer is"),
  and pseudo-counts are c * softmax of these log-likelihoods over the seen candidates. Same stopping rule.
- Cost = CoT calls + fast-agent calls (every fast-agent prompt counts as one full call, although it generates one token).
- Knobs: c in {0, 0.5, 1, 1.5, 2, 3, 4, 6}, thr in {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999}; kmin = 0, kmax = 12,
  tau = 1 (`code/v2/frozen_v2.json`).
- Properties: c = 0 is exactly Adaptive-Consistency (no fast call); for fixed c the cost is monotone non-decreasing in
  thr; for c < 1 the final answer never contradicts a strict CoT plurality (the fast agent only breaks ties).

## 5. Knob selection and frozen knobs

Per (model, benchmark, B), every method's knob is chosen on the full development set: highest development accuracy
with development mean calls <= B, ties -> lower cost (the old v1 controller keeps its frozen rule: smallest lambda with
dev cost <= B). The rule is deterministic; the resulting FPC knobs are (from a code self-check on development data,
`run_eval_v2.py --target dev_selfcheck`):

| setting | B | FPC (c, thr) | FPC dev acc / calls | dev-selected strongest baseline | its dev acc / calls |
|---|---|---|---|---|---|
| qwen25-3b / gsm8k | 4 | (4, 0.9) | 91.3 / 3.78 | ac (0.8) | 90.8 / 2.81 |
| qwen25-3b / gsm8k | 6 | (3, 0.9) | 92.3 / 4.68 | esc (3) | 92.0 / 4.29 |
| qwen25-3b / arc | 4 | (1.5, 0.8) | 83.7 / 1.25 | esc (2) | 79.8 / 2.78 |
| qwen25-3b / arc | 6 | (1.5, 0.8) | 83.7 / 1.25 | ac (0.95) | 80.8 / 5.87 |
| qwen25-3b / mmlu | 4 | (0.5, 0.8) | 65.0 / 3.54 | ac (0.8) | 63.7 / 3.39 |
| qwen25-3b / mmlu | 6 | (0.5, 0.8) | 65.0 / 3.54 | esc (3) | 63.8 / 5.77 |
| gemma2-2b / gsm8k | 4 | (0, 0.8) | 70.6 / 3.63 | ac (0.8) | 70.6 / 3.63 |
| gemma2-2b / gsm8k | 6 | (0, 0.9) | 70.8 / 5.88 | ac (0.9) | 70.8 / 5.88 |
| gemma2-2b / arc | 4 | (1, 0.8) | 77.8 / 2.37 | ac (0.8) | 77.6 / 2.27 |
| gemma2-2b / arc | 6 | (1, 0.8) | 77.8 / 2.37 | ac (0.8) | 77.6 / 2.27 |
| gemma2-2b / mmlu | 4 | (0.5, 0.8) | 64.2 / 2.91 | ac (0.8) | 63.4 / 2.65 |
| gemma2-2b / mmlu | 6 | (0.5, 0.8) | 64.2 / 2.91 | ac (0.95) | 64.0 / 5.29 |
| qwen3-1.7b / gsm8k | 4 | (0, 0.8) | 86.6 / 2.87 | ac (0.8) | 86.6 / 2.87 |
| qwen3-1.7b / gsm8k | 6 | (0.5, 0.9) | 87.0 / 5.33 | esc (3) | 87.2 / 4.61 |
| qwen3-1.7b / arc | 4 | (1.5, 0.9) | 81.4 / 3.60 | ac (0.8) | 79.8 / 2.79 |
| qwen3-1.7b / arc | 6 | (4, 0.99) | 82.0 / 5.73 | ac (0.95) | 81.0 / 5.94 |
| qwen3-1.7b / mmlu | 4 | (1, 0.8) | 62.0 / 3.89 | ac (0.8) | 60.6 / 3.45 |
| qwen3-1.7b / mmlu | 6 | (1, 0.8) | 62.0 / 3.89 | ac (0.8) | 60.6 / 3.45 |

(Dev accuracies here are in-sample for the knob; they are not results.)

## 6. Fresh test split (drawn only after this file is hashed)

- `code/v2/prepare_fresh.py`, run once. Source: official test splits from the local HF cache (GSM8K test 1319,
  ARC-Challenge test 1172, MMLU test 14042), same record format and id scheme as `code/prepare_data.py`
  (the script asserts that every earlier test-split row is reproduced exactly).
- Exclusion: every id in any earlier data file (`data/{gsm8k,arc,mmlu}_{dev,test}.jsonl`, including the 200 test rows
  per benchmark that were never generated on, and `data/old_dev_from_train/*`) and every question whose text exactly
  equals an earlier question's text.
- Seeds: GSM8K 20261123, ARC-Challenge 20261124, MMLU 20261125 (Python `random.Random(seed).shuffle` of the remaining
  pool in official order). Sizes: GSM8K 500, MMLU 500, ARC-Challenge all remaining questions (expected about 372;
  at least 300 required). No 4th benchmark: FPC and the baselines need per-(model, benchmark) development data
  for knob selection, which a new benchmark does not have.
- `data/fresh_manifest.json` records pool sizes and sha256 of the id lists; it is added to this record afterwards.

## 7. Fresh-test runs (one pass, unchanged code)

- Transcripts: `code/gen_multi.py` unchanged (3 agents, rounds 0-2, 12 i.i.d. samples, T = 0.7, top-p 0.95,
  512 new tokens, bf16, vLLM 0.29 memory), jobs `gsm8k:fresh:0 arc:fresh:0 mmlu:fresh:0` per model.
- Fast-agent signals: `code/v2/gen_score.py` unchanged (config hash 3551efa1) on the 9 fresh transcripts.
- Evaluation: `code/v2/run_eval_v2.py --target fresh`, run once; output `results/v2/eval_fresh/`.
- If a job fails or times out, only the missing job is rerun with identical config. No question is dropped.
- GPU: via `gpu_chunk.sh` (shared lock, <= 59 min per chunk, < 10 GiB). Used before this record: 566 s (`logs/gpu_v2.log`).
  Estimated fresh cost about 80-90 min (from v1 timings), total well below the 3 h cap.

## 8. Comparisons and metrics

- Methods (all selected on development data, applied once to the fresh split): FPC; registered v1 baselines
  single agent, self-consistency SC@k, Adaptive-Consistency (Beta), ESC, fixed-round debate, unanimity-stopped
  debate, DOWN; the **old design** (frozen v1 controller `ours_pool_bud`, recalibrated on the development data with its
  frozen rule); ablations pac_k1 (>= 1 CoT sample), pact (ML temperature), fast agent alone (multiple choice only).
- Primary metric: fresh-test accuracy at B = 4 and B = 6 calls per question. Primary comparison: FPC minus the
  dev-selected strongest baseline (highest development accuracy at B among the 7 registered baselines, ties -> lower
  dev cost), pooled as the mean of the 9 per-setting differences; 95% paired bootstrap CI (10,000 resamples over
  questions within each setting, seed 20261123).
- **Success criterion (decides method paper vs fallback): PASS iff the pooled 95% CI lower bound is > 0 at B = 4
  AND at B = 6.** Otherwise the fallback analysis paper (`fallback_v1/`) is kept, optionally with FPC reported as a
  variant on the fresh data with all its numbers.
- Secondary (reported in full regardless of the outcome): per-setting differences with bootstrap CIs, sign-flip
  permutation p-values and Holm correction over the 7 baselines; pooled differences vs each baseline, vs the old
  design and vs each ablation; realized mean calls, generated tokens and total tokens per method.
- Reporting: every fresh-test number (including unfavourable settings) is reported; development numbers are labelled
  as development data; the paper states in one sentence that the evaluation split is a fresh draw and earlier splits
  were used for development.

## 9. File hashes at registration (sha256)

```
d5a93dc4732fc59fb6742b2b389aba98de1795794f508e8984e58dbfa11e3abc  code/v2/evallib2.py
df39107fc71a1fba4a05a70a43ac683d3ed06155d908e08ae5ce9a06b1635804  code/v2/crossfit.py
257a18f99c733cc8ce60505600efa368a34a624fa684488fdc779f339bcf79bc  code/v2/run_eval_v2.py
ebc79af59c2484f69a847491f83cb11fda478823a93dcd1fa63d554addf64e71  code/v2/gen_score.py
5bff6de60e04be9fdca72464230db9edb9bc5067ec618a6ffa22ac1ff0e3dab4  code/v2/prepare_fresh.py
c3c677af0f0c7295b0727d5456cc47a248ad50ac89fa129d1a70dee3abbb493f  code/v2/frozen_v2.json
8f28203fa942c4f813b2955de74e542a2a040ab31d06fa156e866c1769446940  code/v2/gpu_chunk.sh
9b2cf21e84a5f077fb42601d124e5de2c524e9c4ca3f785326433853b2050351  code/evallib.py
c97774663ce2c0ebb5e841c4d33b942dec80a321fea405e0d20e340d0d798505  code/common.py
219605f41a285ce81fc727d10d1d7d28a759cb10f6d6e8229936290c7902db41  code/gen_multi.py
fc0dc8a6a8d4719cef0be8a4ac06644e01c44d00052da9e8dc9bebc484aedf84  code/frozen.json
1e66bb9b7955ffb5925f05ba3f122c8edd58127881001f727591648cd1c25a2a  cat results/gen/*__dev__*.jsonl.gz results/gen/*__test__*.jsonl.gz (18 files)
9e548f181aa545d9f12b9662e54f1d2e3a1370ca8de37a5200fa4cbd7c023444  cat results/v2/score/*.jsonl.gz (18 development files)
```

## 10. Log (appended after registration; nothing above this line is changed)

- 2026-11-23 18:27:48: sha256 of this file (sections 1-9) logged in `logs/v2/prereg_hash.txt`.
- 18:27:53: `prepare_fresh.py` run once. GSM8K 500 (pool 519), ARC-Challenge 372 (pool 372, all), MMLU 500
  (pool 13221; 21 exact-text duplicates of earlier questions excluded). All earlier test-split rows reproduced exactly.
  Independent check: 0 id and 0 text overlap with every earlier data file and all 20 transcript files.
  `data/fresh_manifest.json` (ids sha256: GSM8K 331c8c31..., ARC 732c930e..., MMLU efca5c2a...).
- 18:28:16: fresh generation started (`code/v2/run_fresh.sh`). 18:37: the session disconnected and its parent
  shell was killed; the qwen25-3b generation process survived and kept the GPU lock. The remaining steps were
  launched detached with identical config (`code/v2/run_fresh_cont.sh`, which only runs missing jobs). No code,
  config or knob was changed.
- Correction of the header time (line 3, left unchanged): the "18:35" in "Written 2026-11-23 18:27-18:35 CST" was an
  estimated finishing time typed into the header before the file was saved; it was never an observed time. Actual
  writing window: drafted after the code-file hashes of section 9 were computed (18:26:50) and saved at 18:27 (file
  mtime); its sha256 was logged at 18:27:48. Sections 1-9 have not changed since 18:27:48 (coordinator check at 18:46:
  the first 161 lines still match 7f5b1f1c...); only this section 10 is appended (first append 18:39:16).
- 18:47:14: qwen25-3b fresh generation finished (3 files); 18:47:14-18:47:42: its fast-agent scores (3 files).
  The qwen3-1.7b generation chunk (attempt c1) started at 18:47:42.
- 18:49, GPU budget guard (coordinator check 18:46): the 3 h cap of the redesign round (10800 s of lock-held time in
  `logs/gpu_v2.log`, including every dev run since 16:22) is now enforced. `code/v2/gpu_budget.py` sums the held time
  (two ACCOUNT lines added for the chunks whose wrappers died: review_dev_qwen25-3b 151 s, fresh_gen_qwen25-3b_1
  1138 s); used at 18:48:23: 1773 s, remaining 9026 s. `run_fresh_cont.sh` was stopped (only its bash process, while it
  waited for the qwen3 chunk; the chunk kept running) and replaced by `code/v2/run_fresh_cont2.sh`: same jobs, same
  config, same retry limit (2 generation attempts per model); before each chunk the timeout is min(3540 s, remaining
  budget) via `code/v2/gpu_chunk_b.sh`, and if fewer than 120 s remain it stops and lists the missing transcripts and
  scores. If the cap is reached, the missing settings are reported as missing; the protocol is not cut silently.
- 19:44:24 (11-23): all 9 fresh transcripts (GSM8K 500 / ARC 372 / MMLU 500 per model) and 9 fast-agent score files
  complete; no missing job, no budget stop (`logs/v2_fresh_cont2.log`). v2 GPU time held: 5129 s (85.5 min) of 10800 s.
- 2026-11-24 00:47 (after a second session drop; no process survived): checks before the evaluation. Prefix of this
  file (12292 bytes) still hashes to 7f5b1f1c...; all 11 code files of section 9 byte-identical; development
  transcript and score hashes identical (1e66bb9b..., 9e548f18...). The host is now x86_64 (was aarch64), so the
  dev self-check was rerun first (development data only, output in the scratchpad): all 18 knob rows of section 5
  reproduced exactly (FPC knobs, strongest baseline and its knob, dev accuracy and calls).
- 00:48: `run_eval_v2.py --target fresh` run ONCE (rc 0; `logs/v2/eval_fresh.log`, `results/v2/eval_fresh/`;
  start/end and summary.json sha256 in `logs/v2/prereg_hash.txt`).
- **OUTCOME: NOT PASSED.** Pooled FPC - dev-selected strongest baseline: B = 4 +0.49 pts, 95% CI [-0.09, +1.07];
  B = 6 +0.30 pts, [-0.25, +0.86]. Both lower bounds are below 0, so the registered success criterion is not met.
  Per section 8, the fallback analysis paper (`fallback_v1/`) is kept; FPC may only appear as a reported variant on the
  fresh data with all of its numbers. Other pooled differences (FPC minus X, fresh): B = 4: single +5.59 [+4.64, +6.57],
  SC +1.73 [+1.04, +2.45], AC +0.46 [-0.10, +1.04], ESC +0.66 [+0.06, +1.25], debate +2.30 [+1.53, +3.07],
  DOWN +3.90 [+2.99, +4.82], old v1 controller +0.96 [+0.27, +1.66], pac_k1 +0.27 [-0.16, +0.70], pact -0.10
  [-0.46, +0.27]; B = 6: single +5.72, SC +1.16 [+0.51, +1.81], AC +0.43 [-0.12, +0.98], ESC +0.25 [-0.34, +0.82],
  debate +1.43 [+0.65, +2.24], unanimity +2.64 [+1.78, +3.51], DOWN +2.95 [+2.06, +3.85], old +0.24 [-0.35, +0.82],
  pac_k1 +0.24 [-0.18, +0.66], pact -0.18 [-0.56, +0.20]. (Unanimity is infeasible at B = 4 in 3 settings, so it has no
  pooled B = 4 value.) Per-setting results with Holm-adjusted p-values: `results/v2/eval_fresh/summary.json`.
  No design, knob or code was changed after the fresh evaluation.
- 2026-11-24 10:20 (revision pass REVISION_2026-11-24_CSCWD_figs_pages): post hoc, exploratory analyses of the cached
  test and fresh transcripts and generation logs (`code/posthoc/analyze.py`, `summarize.py`, `write_numbers_posthoc.py`;
  results in `results/posthoc/`): conformity in debate round 1 on 2-1 splits, generation time per call, and mixed-model
  voting teams. CPU only, no GPU, no new generation. They do not change FPC, any knob, the confirmatory result above, or
  any registered comparison; the paper labels them post hoc. Independent recomputation: `review/recompute_posthoc.py`.
