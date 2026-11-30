"""Write experiments/prespec_v4.md (text below + sha256 of every frozen file), then record its hash in
logs/v4/prespec_hash.txt. Run once, after generation, freezing and the MOCK dry run, BEFORE the labels are unsealed."""
import os, sys, json, hashlib, time, glob
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
PRE = os.path.join(ROOT, 'experiments', 'prespec_v4.md'); HL = os.path.join(ROOT, 'logs', 'v4', 'prespec_hash.txt')
assert not os.path.exists(HL), 'pre-specification hash already recorded'
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), 'rb').read()).hexdigest()
FZ = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4.json')))
CV = json.load(open(os.path.join(ROOT, 'results', 'v4', 'dev', 'cv_final.json')))
files = (['code/v4/ctp4.py', 'code/v4/baselines4.py', 'code/v4/freeze_v4.py', 'code/v4/run_confirm_v4.py',
          'code/v4/prepare_fresh.py', 'code/v4/prepare_fresh_ext.py', 'code/v4/cv_dev.py', 'code/v4/post_v4.py',
          'code/v3/ctp.py', 'code/v3/joint.py', 'code/v3/pipeline.py', 'code/v3/budget.py', 'code/v3/gen_team.py',
          'code/v3/gen_fast.py', 'code/common.py', 'results/v4/frozen_v4.json', 'results/v4/frozen_v4_dev.pkl', 'results/v4/frozen_v4_abl.json', 'code/v4/freeze_ablations.py', 'code/v4/check_freeze_vs_r2.py',
          'results/v3/joint_dev.pkl', 'data/v4_heldout/manifest.json', 'data/v4_heldout/manifest_v4x.json', 'data/v4_heldout/manifest_v4y.json',
          'code/v4/prepare_fresh_ext2.py', 'code/v4/run_v4y_gen.sh']
         + sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, 'data', 'v4_heldout', '*.jsonl')))
         + sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, 'results', 'v4', 'gen', '*.jsonl.gz')))
         + sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, 'results', 'v4', 'fast_heldout', '*.jsonl.gz'))))
def cvline(B):
    I = CV[str(B)]; c = I['CTP4']
    others = sorted([m for m in I if m not in ('CTP4', 'CTP3') and not m.startswith('CTP4-')], key=lambda m: -I[m]['acc'])[:3]
    return (f"| {B} | {c['acc']*100:.2f} | " + '; '.join(f"{m} {I[m]['acc']*100:.2f} ({I[m]['d_ctp4'][0]*100:+.2f} [{I[m]['d_ctp4'][1]*100:+.2f}, {I[m]['d_ctp4'][2]*100:+.2f}])" for m in others) + ' |')
kn = lambda B: '; '.join(f"{ds}: {FZ['budgets'][str(B)]['knobs'][ds]['CTP4']}" for ds in ('gsm8k', 'arc', 'mmlu'))
bp = lambda B: '; '.join(f"{ds}: {FZ['budgets'][str(B)]['best_per_task'][ds]} {FZ['budgets'][str(B)]['knobs'][ds][FZ['budgets'][str(B)]['best_per_task'][ds]]}" for ds in ('gsm8k', 'arc', 'mmlu'))
txt = f"""# Pre-specification v4: Calibrated Team Posteriors (CTP4) on fresh held-out questions

Written {time.strftime('%Y-%m-%d %H:%M %Z')}, before any label of the fresh held-out questions was read.
The SHA-256 of this file up to the line "END OF HASHED PART" is recorded in `logs/v4/prespec_hash.txt`.

## 1. History (why there is a v4)
- v3 (`experiments/preregistration_v3.md`) was confirmed on 2,400 held-out questions against its pre-specified
  comparators (CTP > best baseline per task at budgets 2 and 4).
- Round-2 review asked for stronger label-using baselines. Added post hoc and tuned on development data only
  (`code/v3/r2/`), the fast-confidence cascade (FCC) and the per-agent log-odds weighted vote (WV) came within
  0.4-0.6 points of v3 on those 2,400 questions; the differences were not significant at budgets 2, 4 and 6.
- Those 2,400 questions, and every analysis of them, are therefore DEVELOPMENT data for v4. v4 was developed on the
  pooled 5,272 development questions with question-level 5-fold cross-validation (`code/v4/cv_dev.py`).
- Correction before this file was written: the first freeze scored the slow votes of the 2,400 v3 held-out rows as
  all wrong when estimating the WV weights (the generation files carry no labels), which made the WV slow-vote weights
  negative. `code/v4/freeze_v4.py` now scores them with the labels; the freeze was rerun (CTP4 knobs unchanged; WV
  weights and baseline knobs updated) and `code/v4/check_freeze_vs_r2.py` confirms that every other baseline outcome
  on the development data equals the independently generated round-2 outcomes. The buggy freeze is kept in
  `snapshots/frozen_v4_wvbug/` for the record. The cross-validated comparison of section 7 used the round-2 baseline
  outcomes and was not affected.

## 2. Method CTP4 (frozen in `code/v4/ctp4.py`)
Team, prompts, sampling and the candidate scorer (mean logit of logistic regression C=1 and HistGBM with 200
iterations, learning rate 0.05, 15 leaves, min 100 per leaf) are as in v3. New in v4:
- Multiple choice: the team may stop after every contribution, including each single fast vote (sequence F1: fast
  votes one at a time, best fast agent first, then slow votes round-robin), with a separate threshold for the fast
  stage (tau_fast applies while some agent has not yet cast its fast vote, tau once all fast votes are in). Features add per-agent "fast vote seen" flags, the product-of-experts posterior of the fast votes seen,
  the strongest single fast confidence and the fast-agreement count (22 features).
- Numeric answers: v3 trajectories plus a single-agent slow sequence (SGL) and confidence-augmented variants
  (V3Sc, SGLc) whose features add, per agent, the summed exp(mean token log-probability) of the slow votes for each
  candidate and its share.
- Knob = (sequence variant, tau_fast, tau, cap, 1.0) (the last entry is a threshold decay that was tried and fixed to 1); variants: multiple choice F1, S, V3F, V3S, F1c, Sc (c = with per-agent slow-vote confidence features); numeric V3F, V3S, SGL,
  V3Sc, SGLc; tau in the 33-value grid of v3 (tau_fast additionally 1.01 = never stop in the fast stage); cap in
  2, 3, 4, 6, 8, 12 slow votes.
- Knob selection per task and budget: best development accuracy with mean development cost <= B * cot1, on 5-fold
  cross-fitted development outcomes (seed 20261129 + task index); cot1 and every budget unit as in v3 (total tokens).
- Confirmation: each variant's scorer is refitted on all 5,272 development questions.

## 3. Baselines (frozen in `code/v4/baselines4.py`, knobs in `results/v4/frozen_v4.json`)
SC, AC, ESC (single best agent and team), Fast-best, Fast-team, Gate-AC, and the round-2 label-using baselines
WV (dev-estimated per-agent log-odds weights, separate for fast and slow votes, margin stopping, fast on/off),
FCC (fast-confidence cascade, team or best agent, then team SC or AC, or off), CISC-team (confidence-weighted team
SC) and Gate+ (unanimity or majority gate, then team AC or SC, or off). Same budget rule on the same development
questions. Best-base+ = per task, the baseline with the best development accuracy under the rule.

## 4. Data
Fresh held-out questions, drawn 2026-11-29 by `code/v4/prepare_fresh.py` (800 per benchmark),
`code/v4/prepare_fresh_ext.py` (400 more per benchmark from the same seeded shuffle) and
`code/v4/prepare_fresh_ext2.py` (800 more per benchmark from the same seeded shuffle, drawn at 22:56 to increase
power, before this file was written and before any held-out label was read), disjoint by id and exact text
from every earlier file, labels sealed in `data/v4_sealed/`, `data/v4x_sealed/` and `data/v4y_sealed/`:
GSM8K train 2,000; MMLU test 2,000; ARC-Easy test 2,000 (ARC-Challenge has only 317 unused rows; ARC-Easy is never
used before; every method keeps its ARC-Challenge development tuning, so this task also tests transfer).

## 5. Primary hypothesis and criterion
At budgets B = 2 and B = 4 (total tokens, units of one slow vote), CTP4's pooled accuracy (equal task weights) is
higher than that of Best-base+ AND of every baseline that is feasible on all three tasks: the paired bootstrap 95% CI
of the difference (10,000 resamples stratified by task, seed 20261128) lies above 0 for each of them. The claim
"CTP4 beats the strongest baseline" is made only if this holds at both primary budgets.
Secondary (reported, no claim without it): budgets 3 and 6; per-task differences; Holm-adjusted sign-flip
permutation p-values over the baselines (5,000 flips); ablations with knobs frozen in `results/v4/frozen_v4_abl.json`
(v3design: block fast votes only; noconf: no confidence features; nofast: never fast votes; nosingle: no stopping
after single fast votes); calibration of the stopping posterior; human-escalation curves; two other cost models
(output tokens only, and a critical-path latency proxy in decode tokens) with every method's knob re-selected on
development data under that cost (`code/v4/post_v4.py`, section 5).

## 6. Frozen knobs (from `results/v4/frozen_v4.json`)
- B=2 CTP4: {kn(2)}
- B=4 CTP4: {kn(4)}
- B=2 Best-base+: {bp(2)}
- B=4 Best-base+: {bp(4)}

## 7. Development evidence (5-fold CV on the 5,272 development questions, `results/v4/dev/cv_final.json`)
| B | CTP4 | three strongest baselines (CTP4 minus baseline, 95% CI) |
|---|---|---|
{cvline(2)}
{cvline(3)}
{cvline(4)}
{cvline(6)}

## 8. Frozen files (sha256)
""" + '\n'.join(f"- `{sha(p)}`  `{p}`" for p in files) + """

END OF HASHED PART

## Log
- 23:33 A first write of this file (23:32:42) hashed only its first 235 bytes, because the hash boundary was searched as the
  first occurrence of the marker text, which also appears in the header. Caught before any label was read and before the
  confirmatory run; the faulty file and hash log are kept in `snapshots/prespec_v4_bad_prefix/`; the script now searches
  for the marker line, and this file was rewritten (content otherwise identical).
"""
open(PRE, 'w').write(txt)
n = txt.index('\nEND OF HASHED PART\n') + len('\nEND OF HASHED PART')   # the marker LINE, not its mention in the header
nb = len(txt[:n].encode())
h = hashlib.sha256(open(PRE, 'rb').read()[:nb]).hexdigest()
os.makedirs(os.path.dirname(HL), exist_ok=True)
open(HL, 'w').write(f"{h}  sha256 of the first {nb} bytes of experiments/prespec_v4.md, recorded {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
print(open(HL).read())
