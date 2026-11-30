# Pre-specification v4: Calibrated Team Posteriors (CTP4) on fresh held-out questions

Written 2026-11-29 23:32 CST, before any label of the fresh held-out questions was read.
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
- B=2 CTP4: gsm8k: ['V3Sc', None, 0.86, 12, 1.0]; arc: ['F1c', 0.86, 0.92, 12, 1.0]; mmlu: ['F1c', 0.64, 0.58, 6, 1.0]
- B=4 CTP4: gsm8k: ['V3S', None, 0.92, 12, 1.0]; arc: ['F1c', 0.86, 0.98, 12, 1.0]; mmlu: ['F1c', 0.82, 0.82, 6, 1.0]
- B=2 Best-base+: gsm8k: AC-team 0.5; arc: FCC ['best', 0.995, 'ac', 0.9]; mmlu: FCC ['best', 0.995, 'sc', 5]
- B=4 Best-base+: gsm8k: WV ['slow', 3.0, 8]; arc: FCC ['best', 0.995, 'ac', 0.9]; mmlu: WV ['fast', 3.0, 6]

## 7. Development evidence (5-fold CV on the 5,272 development questions, `results/v4/dev/cv_final.json`)
| B | CTP4 | three strongest baselines (CTP4 minus baseline, 95% CI) |
|---|---|---|
| 2 | 80.16 | Best-base+ 78.70 (+1.45 [+0.88, +2.01]); FCC 78.70 (+1.45 [+0.88, +2.01]); WV 78.02 (+2.14 [+1.46, +2.78]) |
| 3 | 81.01 | WV 80.19 (+0.82 [+0.22, +1.45]); Best-base+ 79.89 (+1.12 [+0.58, +1.68]); FCC 79.24 (+1.77 [+1.09, +2.40]) |
| 4 | 81.33 | WV 80.47 (+0.86 [+0.23, +1.50]); FCC 80.26 (+1.07 [+0.43, +1.69]); Best-base+ 79.93 (+1.40 [+0.82, +2.00]) |
| 6 | 81.90 | WV 80.70 (+1.20 [+0.53, +1.85]); FCC 80.67 (+1.23 [+0.53, +1.90]); Best-base+ 80.62 (+1.28 [+0.67, +1.89]) |

## 8. Frozen files (sha256)
- `5ef42340812af5bd702958015812f32091df9884ba4021e0df457b0546fda4cc`  `code/v4/ctp4.py`
- `83346c8e041777a86b6523dc85ba578f96275f7e49d1ab002b4464ce2cb44826`  `code/v4/baselines4.py`
- `d51c2de3c6e78f115e70a5d0f1324df628e47eefdfe270b75da3d4e7e7b5676a`  `code/v4/freeze_v4.py`
- `dc3a33401d67a885540a56085b605b9a0135305073214fb670cde1034ac4bbe5`  `code/v4/run_confirm_v4.py`
- `b57aeb9f060fec1db96d4c56b2495c15ffb97d8aa76ed8a3abd1ea8bdbaf04ad`  `code/v4/prepare_fresh.py`
- `95c3eced37fc3d6eb1cf6f6309828913ad268fe2fb7afebcd585096c538dc999`  `code/v4/prepare_fresh_ext.py`
- `a948a2f3a98c9ed3b85275e9d0b94bb7dd7891a5914ccd20c5aee2cf6a7a4738`  `code/v4/cv_dev.py`
- `c28627f3154a024411a5b3dd64fcf5b8ac61be17327cc055d714cb2abd0643f7`  `code/v4/post_v4.py`
- `5fef901c933c191ae013c2e7c6753f4cc0276ce938c589c299847966575d9816`  `code/v3/ctp.py`
- `5e12f5ec5f70e3a3a3524d1ddda57cded6d2821420485b299a86dab0a240e606`  `code/v3/joint.py`
- `30eb62815bf6346ac1e9bab670f522c5155d992937d2bf5bd2241d50ad082d0f`  `code/v3/pipeline.py`
- `5866ce74daf227cf7a61e590f67d1b38e9ac579c0e31f3c233186da4756cb62e`  `code/v3/budget.py`
- `46939dbd4b4fd4ec144a9f2715871e0e3ab1d43665aa77bc397a411b09c1865d`  `code/v3/gen_team.py`
- `ff5aa257dda52be70192a03e93df5b4cffc79c8bcaa84d5078835d2eb257c9fb`  `code/v3/gen_fast.py`
- `4170bf4c19b2543c4a8d65f1b05ba2bfd38c59e8f1984e7b99f8f8bb97b8cc58`  `code/common.py`
- `81988e01ae0b7eb9fe811aedd2f058247b0d0ae79a92ec2f8ccea7449d245bfb`  `results/v4/frozen_v4.json`
- `1b4601955fa2f24157387bcc0054970d4b2bec410efe0a96f7e665b7536d6142`  `results/v4/frozen_v4_dev.pkl`
- `cdb05c3181bded342aa7861168cae0e3253ca21641172e220c09e8e2ace3b3f9`  `results/v4/frozen_v4_abl.json`
- `e43d84ff7bb3eb71715392e1bc39cfddfb638927f6b034f4a8c96fed42dac061`  `code/v4/freeze_ablations.py`
- `3ad02fbb3309d93f8e506baebd8470348b8250b96fc4548d1af6482804c2eb89`  `code/v4/check_freeze_vs_r2.py`
- `cbced0353232d7d823f76af4f7dd3d15f35fd1bc560b59537d5f2b90c56e711b`  `results/v3/joint_dev.pkl`
- `57ea41fd5ae4fd9b2fa62037df0c8654e9ee09df4a102a0957ad5ce355f814c3`  `data/v4_heldout/manifest.json`
- `a367bd2dc9a955635132088e7c0481420c3f6e0cd3941648732b56db916af392`  `data/v4_heldout/manifest_v4x.json`
- `1de56c4ba73cec55c43bee590a94be0f73db820cf92c42894af9eaa9ba697535`  `data/v4_heldout/manifest_v4y.json`
- `72cc7ed191d0557ae6bc8cb6cb106254c37bca7ae571ad1895c311cf4dfd6e2b`  `code/v4/prepare_fresh_ext2.py`
- `7a5e3852533a92207aaf9eb299b05192f14b56215f713e5c1afdd1fac484b33c`  `code/v4/run_v4y_gen.sh`
- `17cc805adecc99a3eecac7f41cc00585adbc3f13d620db07737de1b249580939`  `data/v4_heldout/arc_v4.jsonl`
- `36e3bf929c37c36d03d6e862e7cc1a115ddd2554c557f44683f10f57f28b466e`  `data/v4_heldout/arc_v4x.jsonl`
- `ec5dce1be4c3323137b4aeb9c7e83285f7adf7960c3f4464b0ecd9d9f99b543e`  `data/v4_heldout/arc_v4y.jsonl`
- `22122099512e4e874175829eeed8e3ee2a1c2f077882df5a682b665d95892b42`  `data/v4_heldout/gsm8k_v4.jsonl`
- `3ed9c631d5188e6d0df9572795b748e2b8f05aa182215e7852f5c672ed2c5bc2`  `data/v4_heldout/gsm8k_v4x.jsonl`
- `f1f9821b066f3bd83b66fd3dff4ce4e604751662099e43cdc06e0fac4bd390c7`  `data/v4_heldout/gsm8k_v4y.jsonl`
- `f9820e6755fbaf1faf19878a3a4150d55e528d3e1545d81b51f51a0afadf2c97`  `data/v4_heldout/mmlu_v4.jsonl`
- `8873ea21cedc6cdaa17bc9ad4c2a8338c18e50ff973ce7bb28c7162a1a80136d`  `data/v4_heldout/mmlu_v4x.jsonl`
- `7e85596416ddb9cc610e3bc5553d6479783817871e5c4d61c1d94168abfecbc2`  `data/v4_heldout/mmlu_v4y.jsonl`
- `5a64d0c708ccbf37853a80809370ba6246a463c53ad55d61587703bfe421ad0a`  `results/v4/gen/gemma2-2b__arc__v4__46a2c9e1e1.jsonl.gz`
- `e19df53a92c269de0a37181eb9497ab87cdb35d8f818e71ab5205971c0ef0bbc`  `results/v4/gen/gemma2-2b__arc__v4x__15047576a3.jsonl.gz`
- `56f60fda0334537c6b70371b4ee7e29c1ab3e0b46b7dd369e8b3eb6f6ae838b3`  `results/v4/gen/gemma2-2b__arc__v4y__341dde2f72.jsonl.gz`
- `647659b7474f76e6970fa6ec04a69f2528fb5cd34bf4ea3b5b7589d876002974`  `results/v4/gen/gemma2-2b__gsm8k__v4__19e9559112.jsonl.gz`
- `54e45895019e1abeef653e552531432616807e1b432b98526ebf63fa64abf9e1`  `results/v4/gen/gemma2-2b__gsm8k__v4x__43f91a25d3.jsonl.gz`
- `c4c85568a11310483a38342436734bc400cd1754f7d889cb5c99b08e11e5c44a`  `results/v4/gen/gemma2-2b__gsm8k__v4y__fc206d32db.jsonl.gz`
- `289d5deed18c5c6e2c5ccac29903fd54e2991c2d9c05dc1218ec234243fdf4ee`  `results/v4/gen/gemma2-2b__mmlu__v4__af7ec8c628.jsonl.gz`
- `fb0ea8f7317c2f50bbda4b136845c803b8eafc0963bff0477acda4ce3455f85f`  `results/v4/gen/gemma2-2b__mmlu__v4x__894d856b8b.jsonl.gz`
- `9bab12831540cbb64fff1d7d81e270418adbaeee8191a81a2beb1bb247a7dee1`  `results/v4/gen/gemma2-2b__mmlu__v4y__1b73baa2f1.jsonl.gz`
- `0d73bbb3f8c82f07c0474db73577c7765153d8d2d6e58fc5404f3edac689f673`  `results/v4/gen/qwen25-3b__arc__v4__ec4b051d54.jsonl.gz`
- `03e392b9c48fc9a69a6c181771a105b503375dca3824a876d8dfafc9bce3e445`  `results/v4/gen/qwen25-3b__arc__v4x__fff8d9c2dc.jsonl.gz`
- `2986442dde5b632b3195f1f3b5ade68610029704a00de602c5c4b8f95e3c1c95`  `results/v4/gen/qwen25-3b__arc__v4y__fd9ca61951.jsonl.gz`
- `8a6e12ca3e4c7a1f270419a6ed22555349d52f54b067f3a0b6ca2f0f8a268f57`  `results/v4/gen/qwen25-3b__gsm8k__v4__1916cb3dea.jsonl.gz`
- `d820551adc485b59523e552bdedfa2fa559906fdffdc56ef7af2e1effc19dc91`  `results/v4/gen/qwen25-3b__gsm8k__v4x__1e20e4e91e.jsonl.gz`
- `bff34e5b13e36ea4ad9518691d10d94a58f48f133f531558eaf06b738eb49899`  `results/v4/gen/qwen25-3b__gsm8k__v4y__94f41d4bb7.jsonl.gz`
- `a4a3a0c7e79018f73d06846031489a12be31f87127ce1f5285b70220798f4a1d`  `results/v4/gen/qwen25-3b__mmlu__v4__bb1304dafe.jsonl.gz`
- `d7baa4e8317723d3176fecdfd6a61fc64a218cf10f534c017d9f1dfd6c72a4ed`  `results/v4/gen/qwen25-3b__mmlu__v4x__666748417e.jsonl.gz`
- `a04eadae0ae140ae307c995e48f103cbdeb95c5f0c87a41e2143116767306fda`  `results/v4/gen/qwen25-3b__mmlu__v4y__a8d32d8776.jsonl.gz`
- `b1aa94459d1fd622e8ccb2223cdba9faf0e26ce7bdd68fe46ea75d6856d739df`  `results/v4/gen/qwen3-1.7b__arc__v4__6bb12592b4.jsonl.gz`
- `eb5a0622f6a6e8f44a5a653f4a22e2702e9ec7988dd02fb677d62f94d6d39dc5`  `results/v4/gen/qwen3-1.7b__arc__v4x__4af96572c0.jsonl.gz`
- `344386e8b64f94e7d76f9924969df35543227e9a58b9551625bbf71aca39d541`  `results/v4/gen/qwen3-1.7b__arc__v4y__0e7fdc2012.jsonl.gz`
- `7ad174c1b946fcf73434739c2df6b18fd602d74771480de883ca4e871bd66fd3`  `results/v4/gen/qwen3-1.7b__gsm8k__v4__66b5cc7328.jsonl.gz`
- `a2ed649be9babfd0c588fa37b507f420493722afa6bd44e1cefbbb0720bcd371`  `results/v4/gen/qwen3-1.7b__gsm8k__v4x__07d44a700f.jsonl.gz`
- `6b26618a666b621ffff0c24499e28a2e6527d00ede7c9e226a58a2bbf39560ff`  `results/v4/gen/qwen3-1.7b__gsm8k__v4y__2211022e05.jsonl.gz`
- `12fa89e9d5f027fd3a912156147c9bc86a32561523b420258d860fb793e6a2ad`  `results/v4/gen/qwen3-1.7b__mmlu__v4__0dbe5f5b5f.jsonl.gz`
- `8a3426d6b0381c28070d9d1204684eb7def5577c6562f43411cdd03e67e18186`  `results/v4/gen/qwen3-1.7b__mmlu__v4x__d9c999d430.jsonl.gz`
- `b4a642b3312b1ed8888a35ee02b3089a3ef13f56d3eee94dd7516927e55e9e9d`  `results/v4/gen/qwen3-1.7b__mmlu__v4y__0ff6313f0d.jsonl.gz`
- `f8304533b1283fce999c933b5068fe15f43bb0c6ffbe5c5d073100169c49ffc8`  `results/v4/fast_heldout/gemma2-2b__arc__v4__direct-1bf01e8a.jsonl.gz`
- `719e25844b4577f0a30796b8854712f2b1d62099bbf35b41161f8e9d00d4cbed`  `results/v4/fast_heldout/gemma2-2b__arc__v4x__direct-1bf01e8a.jsonl.gz`
- `2d5992a8d0d985681e2ef9b269bf46f6dab8633b7e9e3b244cf74c60f157c1ab`  `results/v4/fast_heldout/gemma2-2b__arc__v4y__direct-1bf01e8a.jsonl.gz`
- `8e912a4c45772008fb0a526070861dc096fca3cf341d6147d08fa7831c67430f`  `results/v4/fast_heldout/gemma2-2b__gsm8k__v4__direct-1bf01e8a.jsonl.gz`
- `937bef45c7d1715127eb3cb623a6054eadbbfc8298322398f16a444ff829361d`  `results/v4/fast_heldout/gemma2-2b__gsm8k__v4__score-1bf01e8a.jsonl.gz`
- `885c51ebff13cb3391dbdeb1587aad8281719a6e60b1ec07d301a2739e8ddcbb`  `results/v4/fast_heldout/gemma2-2b__gsm8k__v4x__direct-1bf01e8a.jsonl.gz`
- `fa23095375f9316411a38156fa598bb4dff3d83f0f755379b37c7ccb089980c8`  `results/v4/fast_heldout/gemma2-2b__gsm8k__v4x__score-1bf01e8a.jsonl.gz`
- `fd44dfb1bccff84e893077c33f412e5e8de19109836ae5a8f4bd040db6df84f9`  `results/v4/fast_heldout/gemma2-2b__gsm8k__v4y__direct-1bf01e8a.jsonl.gz`
- `8206ca9f5e076a36752100c3e3f0deae326dc62d8a0746e61e6bbef0f95f3e61`  `results/v4/fast_heldout/gemma2-2b__gsm8k__v4y__score-1bf01e8a.jsonl.gz`
- `11642d9455a6371e47f4fb7425d2969e2b6b70d005f6664c7b90760d5ccce8b5`  `results/v4/fast_heldout/gemma2-2b__mmlu__v4__direct-1bf01e8a.jsonl.gz`
- `a2554ca2d6f4a2244f3144b53de155b3c653b5425b7474063d7d8f8956739823`  `results/v4/fast_heldout/gemma2-2b__mmlu__v4x__direct-1bf01e8a.jsonl.gz`
- `a007632a968023e7ccca59517fc44d28347a7c13fa3136279aaa302528b1888c`  `results/v4/fast_heldout/gemma2-2b__mmlu__v4y__direct-1bf01e8a.jsonl.gz`
- `c50e5deda08a6d57727a6fd72d7431a2c8bf9899bb979b6e0659f182eb908d2a`  `results/v4/fast_heldout/qwen25-3b__arc__v4__direct-1bf01e8a.jsonl.gz`
- `8f87f813656963ce5f549dacc8f3256c9f7ddb622dea94e2f71db9f1dd7ee189`  `results/v4/fast_heldout/qwen25-3b__arc__v4x__direct-1bf01e8a.jsonl.gz`
- `7513aaf615ca01b9900a03460661be669167051eb9096325b21a45386bd45233`  `results/v4/fast_heldout/qwen25-3b__arc__v4y__direct-1bf01e8a.jsonl.gz`
- `5d5b45d57519cf42b061113cd676a2cd9a1f2907aa0be2f1a2f05efe0793f958`  `results/v4/fast_heldout/qwen25-3b__gsm8k__v4__direct-1bf01e8a.jsonl.gz`
- `3ec3989bee9667fc61325238c62e44a1c015bb171bb21c4e2287870e26112dec`  `results/v4/fast_heldout/qwen25-3b__gsm8k__v4__score-1bf01e8a.jsonl.gz`
- `286e0f8215e0e11c1f07c98a99ea85232196636708bc4f114b28ebd8d56c72be`  `results/v4/fast_heldout/qwen25-3b__gsm8k__v4x__direct-1bf01e8a.jsonl.gz`
- `df7007e4d46b28837179e1ba5ca2453eff932f176885a138c3587ba53c53fe52`  `results/v4/fast_heldout/qwen25-3b__gsm8k__v4x__score-1bf01e8a.jsonl.gz`
- `14c5c92bdd1db4d32a6a9a84c25c333e579d586734c3602a1460b49d8eb5498e`  `results/v4/fast_heldout/qwen25-3b__gsm8k__v4y__direct-1bf01e8a.jsonl.gz`
- `a93d697ec1ce60094a84aaa20da04ef242b875fee1ca9a51acc946fd6c717044`  `results/v4/fast_heldout/qwen25-3b__gsm8k__v4y__score-1bf01e8a.jsonl.gz`
- `c5c5b707f4d76f6bd04c60a9d90a8e295fe46c4262cbe581ccb5b313cbce9761`  `results/v4/fast_heldout/qwen25-3b__mmlu__v4__direct-1bf01e8a.jsonl.gz`
- `aea8089706c04d5d1f46f01055d51c4878277a30166b35ecd990f2163b973680`  `results/v4/fast_heldout/qwen25-3b__mmlu__v4x__direct-1bf01e8a.jsonl.gz`
- `8edec19a0265ce120e815d293fa5244a09de8a3c2a3601d89f26585d58aaccfa`  `results/v4/fast_heldout/qwen25-3b__mmlu__v4y__direct-1bf01e8a.jsonl.gz`
- `558030c5e04a02431e436f9911f05a01ca03b006a4ee5a58bb31d89d71c42721`  `results/v4/fast_heldout/qwen3-1.7b__arc__v4__direct-1bf01e8a.jsonl.gz`
- `b05fc1b65ceabb941d9314f5a9204fd83916b81729fa2eac766622d044fa89cc`  `results/v4/fast_heldout/qwen3-1.7b__arc__v4x__direct-1bf01e8a.jsonl.gz`
- `412a70175988ea696034fbdaea789c9daf483f62b7e640be794380a8dd829555`  `results/v4/fast_heldout/qwen3-1.7b__arc__v4y__direct-1bf01e8a.jsonl.gz`
- `c94bdf784d57dd9aef8bc9b0c6295348728aff3f102ef3e8f927972f12753196`  `results/v4/fast_heldout/qwen3-1.7b__gsm8k__v4__direct-1bf01e8a.jsonl.gz`
- `b45dee3b9d8b7d99b614f28a42255692ad8380dfd4a5e047b7d43a77bf406d10`  `results/v4/fast_heldout/qwen3-1.7b__gsm8k__v4__score-1bf01e8a.jsonl.gz`
- `c039c384217bb958718213e906cb253f593ad42bbbc9a5a659fe86f933a8c7ca`  `results/v4/fast_heldout/qwen3-1.7b__gsm8k__v4x__direct-1bf01e8a.jsonl.gz`
- `0415cf16b15756d1a042a113d7e713069e3f9781d97f2207b64044596fb36305`  `results/v4/fast_heldout/qwen3-1.7b__gsm8k__v4x__score-1bf01e8a.jsonl.gz`
- `24b90ff227177395f48300c0be4e3ada18f461239d36572b32a2752a5f068511`  `results/v4/fast_heldout/qwen3-1.7b__gsm8k__v4y__direct-1bf01e8a.jsonl.gz`
- `72669c08093fec631a0fe99583979b0182a677a70b30be799372caabad8868cb`  `results/v4/fast_heldout/qwen3-1.7b__gsm8k__v4y__score-1bf01e8a.jsonl.gz`
- `f3bfaed807e279eb8355a54a607ebb37a6bf9d5a2a7c43cd2fce23f85183152a`  `results/v4/fast_heldout/qwen3-1.7b__mmlu__v4__direct-1bf01e8a.jsonl.gz`
- `e0c22ba395861d04b7b70c8f267bc1b80be0f1001309217ed6c163d5069ec348`  `results/v4/fast_heldout/qwen3-1.7b__mmlu__v4x__direct-1bf01e8a.jsonl.gz`
- `2ef0c60ca967da4786d3556ee0f8e4bbaae4c4ae53ac4393075aacc11cf0e682`  `results/v4/fast_heldout/qwen3-1.7b__mmlu__v4y__direct-1bf01e8a.jsonl.gz`

END OF HASHED PART

## Log
- 23:33 A first write of this file (23:32:42) hashed only its first 235 bytes, because the hash boundary was searched as the
  first occurrence of the marker text, which also appears in the header. Caught before any label was read and before the
  confirmatory run; the faulty file and hash log are kept in `snapshots/prespec_v4_bad_prefix/`; the script now searches
  for the marker line, and this file was rewritten (content otherwise identical).
- 23:34-23:36 Single confirmatory run (`code/v4/run_confirm_v4.py`, hash checks passed, log `logs/v4/confirm_run.log`,
  output hashes `logs/v4/confirm_sha256.txt`): CRITERION MET. Pooled CTP4 minus Best-base+ / minus the closest baseline:
  B=2 +0.98 [+0.50, +1.47] (closest FCC, same); B=4 +1.27 [+0.78, +1.75] / WV +1.18 [+0.67, +1.68];
  secondary B=3 +0.97 [+0.50, +1.43] / WV +0.92 [+0.43, +1.40]; B=6 +1.02 [+0.52, +1.52].
