# Preregistration (written 2026-11-19 ~15:50 CST, before any pilot result was inspected)

## Question
For a team of small open LLM agents doing multi-agent debate on reasoning QA, can a per-question stopping
rule that estimates the *value of continuing* (one more agent / one more round) achieve higher accuracy than
existing stopping and voting rules at the same average cost?

## Method under test (frozen default; may be revised at most twice on dev, each revision logged below)
Stages with cumulative cost in agent calls (one call = one agent response):
- stage 0: agent 1 answers (cost 1). Stop answer: agent 1's answer.
- stage 1: agents 2 and 3 answer independently (cost 3). Stop answer: plurality of the 3 answers.
- stage 2..4: debate rounds 1..3 (Du et al. protocol, cost 6, 9, 12). Stop answer: plurality of the latest round.
Ties in plurality are broken by agent order (agent 1 first); invalid (unparsed) answers do not vote unless all are invalid.
State s: stage 0 -> confidence bin of agent 1 (mean token probability, 3 quantile bins fitted on dev);
stage >= 1 -> (stage, plurality size m in {1,2,3}, changed flag = plurality answer differs from the previous stage).
Calibration on dev transcripts: q(s) = P(stop answer correct | s); P(s'|s) = empirical transition counts;
cells with few samples are shrunk toward the stage mean (pseudo-count 5).
Policy: backward induction on the empirical chain with reward 1[correct] - lambda * cost.
Budget targeting: lambda is chosen on dev by bisection so that dev average cost <= B.

## Data and models
- Datasets: GSM8K (dev: 300 from train; test: from test), ARC-Challenge (dev: 300 from train+validation; test: from test),
  MMLU all subjects (dev: 300 from validation; test: from test). Fixed sample with seed 20261119 (code/prepare_data.py).
  Test size: 500 per dataset, reduced to 400 only if needed to stay within the 2 GPU-hour budget (decided from
  pilot timing, before any test generation).
- Models (frozen, local, bf16, vLLM): Qwen2.5-3B-Instruct (pilot + main), gemma-2-2b-it, Qwen3-1.7B (thinking disabled).
- Generation: 3 agents, rounds 0..3, temperature 0.7, top-p 0.95, max 512 new tokens, Du et al. prompts.
  12 i.i.d. samples of the first prompt per question (samples 1-3 are the agents' round-0 answers).
- One generation run per (model, dataset, split); randomness of calibration is assessed with 5 random 80% dev
  subsamples (seeds 0-4); test uncertainty with paired bootstrap over questions (10,000 resamples).

## Baselines (all evaluated offline on the same cached transcripts)
1. Single agent (1 call). 2. Self-consistency majority vote SC@k, k = 1..12 (Wang et al. 2023).
3. Adaptive-Consistency, Beta criterion (Aggarwal et al. 2023), threshold grid, max 12 samples.
4. ESC early-stopping self-consistency (Li et al. 2024), window 3, max 12 samples.
5. Fixed-round debate (Du et al. 2023), R = 0..3 debate rounds (3, 6, 9, 12 calls).
6. Unanimity-stop debate (stop once all agents agree), R_max in {1,2,3}.
7. DOWN confidence-gated debate (Eo et al. 2025): agent-1 mean token probability > theta -> answer, else 3 agents
   x 2 rounds + majority vote. Deviation: confidence scores are not inserted into debate prompts (shared transcripts).
Ablations: myopic reliability threshold on the same states (stop when q(s) >= tau); no stage 0 (start with 3 agents);
no changed flag.
Dataset-level stability detection (Hu et al. 2025) picks one round count for all questions, so its operating
points lie on the fixed-round curve (baseline 5); it is discussed, not separately reimplemented.

## Operating points and metrics
- Budgets B in {4, 6} calls per question (6 = cost of Du et al.'s default 3 agents x 2 rounds).
- For each method, the knob is chosen on dev as the highest-dev-accuracy setting with dev cost <= B; it is then
  applied once to test. Fixed methods use their largest setting with cost <= B.
- Primary metric: test accuracy at B = 6; difference to the strongest baseline per (model, dataset), where
  "strongest" = highest dev accuracy at B among baselines 1-7. Pooled mean difference over the 9 settings with
  paired bootstrap 95% CI.
- Secondary: difference at B = 4; per-setting differences vs each baseline (paired bootstrap, Holm correction);
  cost needed to match the accuracy of full debate (R = 3, 12 calls); generated and total tokens.

## Pilot and Go/No-Go
Pilot: Qwen2.5-3B, GSM8K dev + ARC dev, 5-fold cross-fitting inside dev (calibrate and select knobs on 4 folds,
evaluate on the held-out fold, for our method and all baselines alike).
GO if the pooled cross-fitted accuracy difference vs the strongest baseline is >= +1.0 point with the 95% bootstrap
CI excluding 0 at B = 6 or at B = 4.
Otherwise: at most 2 method revisions on dev (logged below). If still NO-GO: pivot to an analysis paper
(flagged at the top of README.md).

## Revision log
(empty at registration time)

### R0 (15:55, protocol fix, before any test generation or test evaluation)
Pilot on the original dev (GSM8K *train* sample) showed near-ceiling accuracy for Qwen2.5-3B (round-0 plurality 95.3%,
SC@3 95.3%), which suggests that train-split questions are easier for (or seen by) the model and would make dev
calibration unrepresentative of test. Change: dev and test are now disjoint random samples of the SAME official
evaluation split (data/prepare_data.py; the 500 test questions are unchanged). Old dev files kept in data/old_dev_from_train/
and old transcripts in results/gen_old/.

### R1 (15:58, method revision 1 of 2, decided on dev only)
Pilot result (old dev, GSM8K, 5-fold cross-fitting, debate-only chain controller): difference to the strongest baseline
-0.33 pts (B=4, CI [-1.67, +0.67]) and -1.00 pts (B=6, CI [-2.33, 0.00]); the strongest baseline was self-consistency
voting in 5/5 folds at B=6. Debate rounds did not improve over round-0 voting (round plurality accuracy 95.3/93.3/93.7/94.0%).
Revision: the controller's action set is extended to a decision tree: agent 1 -> 3 agents -> {vote branch: 6, 9, 12
independent samples (plurality over all samples) | debate branch: debate rounds 1, 2}. States at vote nodes use the same
(agreement level, changed) encoding with agreement = split (top <= n/2) / majority / unanimous. Backward induction over
the tree. The old chain controller is kept as the ablation "debate-only".

### R1b (15:58, compute constraint, before any test generation)
fp8 KV cache needs nvcc (not installed), so KV stays bf16. Measured pilot timing (Qwen2.5-3B, 300 questions, 4 rounds):
84 s (round 0 + 12 samples), 73 s, 119 s, 182 s for rounds 1-3. To fit the 2 GPU-hour budget the debate is limited to
rounds 0..2 (3 agents x 3 rounds = 9 calls; Du et al.'s default is 2 rounds); 12 i.i.d. samples are kept; vLLM memory
utilization 0.29 (< 10 GiB). The test size (400-500 per dataset) will be fixed from measured dev timings before any
test generation.

### R1c (16:07, compute constraint, before any test generation)
Measured GPU time per 300 questions (Qwen2.5-3B, GSM8K, 3 rounds): 27 s load + 108 s (round 0 + samples) + 87 s + 126 s
= 5.8 min. With ~25 GPU-minutes already used, sizes are fixed as: dev = 300 questions for Qwen2.5-3B (all datasets) and
the first 200 dev questions for gemma-2-2b-it and Qwen3-1.7B; test = the first 300 questions of each (randomly ordered)
500-question test file for every model. Test transcripts are generated in the same queue as dev transcripts to reduce
waiting for the shared GPU, but no method is evaluated on test before the design is frozen (see "Freeze" below).

### R2 selection rule (written 16:15, before the ARC/MMLU dev pilot results are seen)
Revision 2 candidates (pre-declared, all evaluated with the same 5-fold cross-fitting on the Qwen2.5-3B dev sets of
GSM8K, ARC and MMLU): base = R1 tree controller; options (a) `pool`: debate nodes output the plurality over all
transcript answers so far; (b) `bud`: lambda chosen as the smallest value whose dev cost <= B (the rule written in the
original registration) instead of the most accurate one; (c) `shr`: empirical-Bayes shrinkage (pseudo-count 20) of each
dataset's tables toward tables pooled over the same model's dev sets of the other two datasets. All 8 combinations are
scored by the mean of the pooled cross-fitted difference to the strongest baseline at B=4 and B=6. The best-scoring
combination becomes the final method and is frozen. GO/NO-GO is then judged for that combination with the registered
criterion (>= +1.0 point, CI excluding 0, at B=4 or B=6). If NO-GO, the paper is reframed as an analysis paper
(flagged in README), keeping the frozen controller as the analysed method and reporting all baselines and ablations.

### R2 result and FREEZE (16:31 CST, before any test evaluation)
Cross-fitted dev pilot on Qwen2.5-3B (GSM8K, ARC, MMLU; output in experiments/pilot_r2_output.txt). R2 scores
(mean of pooled differences to the strongest baseline at B=4 and B=6, points): ours -1.28, ours_bud -0.83,
ours_pool -0.67, ours_shr -1.39, **ours_pool_bud -0.50**, ours_pool_shr -0.89, ours_shr_bud -0.94, ours_pool_shr_bud -0.83.
Selected and frozen: `ours_pool_bud` = R1 tree controller + transcript vote at debate nodes + lambda chosen as the smallest
value whose dev cost <= B. Its pooled differences: B=4 -0.89 [-2.44, +0.67]; B=6 -0.11 [-1.22, +1.00].
**GO/NO-GO: NO-GO** (registered criterion: >= +1.0 with CI excluding 0). Both allowed revisions are used.
Decision (allowed option 4 of PAPER_PROMPT section 1): the paper becomes an analysis paper. The frozen controller is
reported as the analysed method together with all registered baselines, ablations and all 9 test settings.
Frozen evaluation config: code/frozen.json. Ablations: R1 controller, no transcript vote, debate-only, vote-only,
no confidence stage state, no changed flag, no stage 0, myopic reliability threshold, fixed debate + transcript vote.

### R3: single test evaluation (2026-11-23, after resume)
All 18 transcript files (3 models x 3 datasets x {dev, test}) were complete before the 2026-11-19 interruption
(gzip valid, line counts 200/300 dev, 300 test; meta files present). No generation was rerun.
`code/run_eval.py` was run once per model with the frozen config (code/frozen.json, unchanged since 16:31 CST 11-19),
then `code/stats.py`. Logs: logs/eval_*.log, logs/stats.log. Outcome (pooled over 9 settings, ours - dev-selected
strongest baseline): B=4 -0.6 [-1.3, +0.1]; B=6 +0.0 [-0.7, +0.7]. The NO-GO decision from R2 stands on test.
No design change was made after seeing test results. Additions after the test run are descriptive only
(write_numbers keys for the supplement, invalid-answer rates, dev-selected debate round counts).
