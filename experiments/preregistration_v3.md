# Pre-specification v3: Calibrated Team Posterior (CTP) on a sealed held-out split

Written: 2026-11-29 13:50:53 (CST). Author: paper agent C1 (round 3). The held-out labels in `data/heldout_sealed/labels.jsonl`
have not been read by anyone or any script. Sections 1-10 are frozen once the sha256 of this file is recorded in
`logs/v3/prereg_hash.txt`; afterwards only a log section may be appended at the end.

## 1. Context
The v1 controller and the v2 method (FPC) tied Adaptive-Consistency on earlier test data (README, `experiments/preregistration*.md`).
All questions used before (old dev, old test, 2026-11-23 fresh) are development data for v3. CTP was designed on them
(`experiments/iterations.md`, It1-It9).

## 2. Hypothesis
On new questions, a team of three different small LLMs that pools cheap fast votes and chain-of-thought slow votes
through a calibrated team posterior and stops when the top posterior reaches tau (CTP) is more accurate than the
strongest baseline at the same token budget.

## 3. Team and generation (identical to development data)
Agents: Qwen2.5-3B-Instruct, Gemma-2-2B-it, Qwen3-1.7B (thinking disabled); vLLM 0.34, bfloat16.
Slow votes: 12 i.i.d. CoT samples per question and agent (prompts of Du et al., temperature 0.7, top-p 0.95,
max 512 new tokens, seed scheme of code/gen_multi.py) -> `code/v3/gen_team.py` (no debate rounds).
Fast votes: `code/v3/gen_fast.py` (greedy; MC: option distribution after "The answer is ("; GSM8K: direct answer
after "The answer is" and peer log-likelihood of every candidate by every agent).

## 4. Data
Development: all questions answered by all three agents in earlier rounds: GSM8K 1000, ARC-Challenge 872, MMLU 1000.
Held-out (drawn 2026-11-28 23:04 by `code/v3/prepare_heldout.py`, seed 20261128 + offset, disjoint by id and exact
text from every earlier file): GSM8K train 800, ARC-Challenge train+validation 800, MMLU test 800. The GSM8K and
ARC-Challenge test splits are exhausted by earlier rounds; this deviation from "official test split" is disclosed.
Manifest with id/file hashes and the sealed-label hash: `data/heldout/manifest.json` (hash in section 10).

## 5. Method (frozen)
Features: 20 per candidate (per agent: fast log-score and probability, fast-answer indicator, fast confidence, slow
votes; team: slow-vote share, number of distinct agents with a slow vote, slow-plurality and fast-plurality indicators,
step). Scorer = mean logit of logistic regression (C=1) and HistGradientBoosting (200 iterations, learning rate 0.05,
15 leaves, min 100 samples per leaf, seed 0), trained per task on all development questions.
Posterior: multiple choice -> softmax over the options; numeric (open answer set) -> per-candidate sigmoid.
Sequence: (mode 'fast') fast votes of all three agents first, then slow votes round-robin in the per-task order of
development CoT accuracy; (mode 'slow') slow votes only. Stop at the first step with max posterior >= tau or after
`cap` slow votes; answer = argmax posterior.
CTP's knob = (mode in {fast, slow}, tau in a 32-value grid, cap in {2,3,4,6,8,12}), chosen per task and budget on
development data exactly like the baseline knobs (cross-fitted posteriors, 5 folds, seed 20261128).
Code: `code/v3/ctp.py`, `code/v3/pipeline.py`.

## 6. Baselines and budgets
Baselines (knob grids in `code/v3/pipeline.py`): SC@k, AC (Beta criterion), ESC (window w) on the development-best
single agent and on the team round-robin sequence; fast vote of the development-best single agent; fast vote of the
team (sum of log-probabilities / plurality of direct answers); escalate-on-disagreement (unanimous fast votes stop,
else team AC). Old designs (v1 controller, FPC) need debate rounds or are single-model; they tied AC before and are not
re-run.
Cost = total tokens (prompt + output) of every call, including fast votes and peer scoring.
Budget B is in units of one slow vote of the task (`cot1` = mean tokens of one CoT call over the three agents on
development data). For each method, task and B the knob is the one with the best development accuracy (cross-fitted
5 folds for CTP's scorer) whose mean development cost <= B * cot1. Two strongest-baseline definitions, both frozen:
(a) "Best-base": per task, the baseline (with its knob) with the best development accuracy at that budget;
(b) the single baseline method with the highest pooled development accuracy at that budget.
All choices are frozen in `results/v3/frozen_v3.json` (hash in section 10).

## 7. Primary analysis and success criterion
Metric: accuracy on the held-out questions, pooled with equal task weights (800 each).
Primary budgets: B = 2 and B = 4. Statistics: CTP minus Best-base and CTP minus the pooled strongest baseline at that
budget; paired bootstrap stratified by task (equal task weights), 10,000 resamples, seed 20261128.
SUCCESS iff the 95% CI lower bound is > 0 for BOTH comparisons at BOTH B = 2 and B = 4 (four intervals).

## 8. Secondary analyses (reported in full, whatever the outcome)
B = 3 and B = 6; CTP vs every baseline (sign-flip permutation p-values, Holm over baselines); per-task differences;
realized held-out cost of every method relative to its budget; ablations: CTP-LR, CTP-GBM (single scorers),
CTP-fast (always fast votes), CTP-noFast (never fast votes), CTP-noStop (fixed number of slow votes after the fast votes, posterior answer); calibration of the posterior at
stopping (accuracy of answers returned before the cap, compared with the frozen tau); stopping profile (share answered
from fast votes alone, mean slow votes, share reaching the cap); GPU time per fast and slow vote; accuracy-cost curves on the held-out data.

## 9. Decision rule
Success -> method paper on CTP, all held-out results reported, including unfavourable ones.
Failure -> keep `fallback_v2/`; report CTP as a variant that missed this criterion with exact numbers; inform the
coordinator; no further runs on this held-out split.

## 10. Frozen files (sha256, path) — checked by `code/v3/run_confirm.py` before it runs
- `5e12f5ec5f70e3a3a3524d1ddda57cded6d2821420485b299a86dab0a240e606`  `code/v3/joint.py`
- `5fef901c933c191ae013c2e7c6753f4cc0276ce938c589c299847966575d9816`  `code/v3/ctp.py`
- `30eb62815bf6346ac1e9bab670f522c5155d992937d2bf5bd2241d50ad082d0f`  `code/v3/pipeline.py`
- `5866ce74daf227cf7a61e590f67d1b38e9ac579c0e31f3c233186da4756cb62e`  `code/v3/budget.py`
- `2d915a8363d884d52d3653c42652618a97fef1ea0697713be5e3f921299903f8`  `code/v3/run_confirm.py`
- `19c68235e60221218cc5f5bf0941c0d4535e80d2c868953ecda6f3bb24f3bb39`  `code/v3/freeze_dev.py`
- `46939dbd4b4fd4ec144a9f2715871e0e3ab1d43665aa77bc397a411b09c1865d`  `code/v3/gen_team.py`
- `b06201ae7b30046dd12c196d4398b17da606cdf7b7d378985905aaa0f5be0747`  `code/v3/gen_fast.py`
- `a13c75a463ce3c89c3ffe2481be03a26e8f2d874106fa19db376f7a59c86d6e8`  `code/v3/prepare_heldout.py`
- `3af48186ff13ef4ab0a8f396692821d7f73ade0a576b1283b4ec184218b04851`  `results/v3/frozen_v3.json`
- `cbced0353232d7d823f76af4f7dd3d15f35fd1bc560b59537d5f2b90c56e711b`  `results/v3/joint_dev.pkl`
- `caad4a78ff6b3ef570de7ed7189d4cc8744f4a460056b3497a366276227012aa`  `data/heldout/manifest.json`
- `bd2e2a2baca88321673aef3d914eb953df55bc95141298bdf3c8829e64b069dc`  `data/heldout/gsm8k_heldout.jsonl`
- `26a0a9732139c7738dcb1134ec895b53a3991a5917411c71750b5f86a2ded6c8`  `data/heldout/arc_heldout.jsonl`
- `94a13fe3c3d608b94342bb16303299e8a9db586e01572e8f4c93543ccfb1ca33`  `data/heldout/mmlu_heldout.jsonl`
- sealed labels sha256 (from the manifest, file not opened): `44c066c2ae803607da2a0b1b02452a7a28b8599643b70fb703fe8d34ccacb2ba`

The confirmatory run executes `code/v3/run_confirm.py` once (DONE marker `results/v3/confirm/CONFIRM.done`).
A MOCK dry run with random labels outside the project folder precedes it and is deleted afterwards.

## Log (appended after the run; sections 1-10 above unchanged, their sha256 is in logs/v3/prereg_hash.txt)
- 2026-11-29 13:35-13:50 MOCK dry run (random labels, outside the project, deleted; residue search: none). It exposed a
  wrong curve key in `code/v3/post_confirm.py` (descriptive script, not in section 10), fixed before the run.
- 2026-11-29 13:51 confirmatory run started (hash checks passed); 13:57 finished, `results/v3/confirm/CONFIRM.done`.
- Result (`logs/v3/confirm_run.log`): CRITERION MET.
  B=2: CTP 81.33 vs best-per-task 79.79, +1.54 [+0.58, +2.50]; vs AC-team 76.12, +5.21 [+3.92, +6.50].
  B=4: CTP 82.96 vs best-per-task 81.17, +1.79 [+0.71, +2.88]; vs AC-team 80.04, +2.92 [+1.67, +4.17].
  Secondary: B=3 +3.21 [+2.08, +4.33] / SC-team +3.88 [+2.67, +5.08]; B=6 +0.38 [-0.75, +1.46] / AC-team +0.88 [-0.21, +1.92] (not significant).
- 2026-11-29 14:20 erratum found while writing: section 5 says "tau in a 32-value grid"; the frozen grid in
  `code/v3/pipeline.py` (hashed in section 10) and `results/v3/frozen_v3.json` has 33 values (0.40-0.98 in steps of 0.02,
  plus 0.99, 0.995, 1.01), i.e. 2 x 33 x 6 = 396 knob values per task. The run used the hashed code; only the count in the text was wrong.
