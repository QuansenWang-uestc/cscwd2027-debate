# Release: "Calibrated Team Posteriors: Knowing When a Team of Small LLM Agents Has Heard Enough"

## Authors

- Quansen Wang (corresponding author) · 2024190906015@std.uestc.edu.cn · [ORCID 0009-0001-3123-0605](https://orcid.org/0009-0001-3123-0605)
- Danyang Feng · 2024190906023@std.uestc.edu.cn · [ORCID 0009-0003-2039-2961](https://orcid.org/0009-0003-2039-2961)
- Pinjia Lu · 2024190906033@std.uestc.edu.cn · [ORCID 0009-0008-8214-5655](https://orcid.org/0009-0008-8214-5655)

Glasgow College, University of Electronic Science and Technology of China, Chengdu, China

[Public repository](https://github.com/QuansenWang-uestc/cscwd2027-debate)

## AI use

The authors used Claude (Anthropic) to assist with writing code, plotting figures, and polishing the manuscript. All other work was completed by the human authors, who reviewed and verified all content and take full responsibility for it.

## LaTeX sources

Compile [`manuscript/main.tex`](manuscript/main.tex) with pdfLaTeX from the `manuscript/` directory. Run BibTeX and rerun pdfLaTeX when building locally.

Compile [`supplementary/supplement.tex`](supplementary/supplement.tex) with pdfLaTeX from the `supplementary/` directory. Run BibTeX there if the supplement has a bibliography.

## Release contents

Supplementary material of the CSCWD 2027 submission. It contains the supplementary document, all code of the method
(CTP) and of the thirteen baselines, the pre-specified protocol of the confirmatory run with its hash record, the fresh
questions and their answers, the cached model outputs, and the result files from which every number in the paper is
written. No model weights.

## Contents

| Path | What it is |
|---|---|
| `supplementary/supplement.tex` | Prompts, method details (features, scorer, knob grids, cost), proofs, full tables at every budget, additional results, design history |
| `experiments/prespec_v4.md` | Pre-specified protocol of the confirmatory run. The part above the line `END OF HASHED PART` (first 19,265 bytes) was hashed before any label of the fresh questions was read; the sha256 and the time (2026-11-29 23:33:00 CST) are in `logs/v4/prespec_hash.txt`. The "Log" section below that line was appended afterwards. |
| `experiments/preregistration*.md`, `logs/v2/`, `logs/v3/` | Protocols and hash records of the earlier designs and of the earlier confirmatory run described in the supplement (design history) |
| `data/v4_heldout/` | The 6,000 fresh questions (2,000 per task: GSM8K train, ARC-Easy test, MMLU test; drawn in three batches `v4`, `v4x`, `v4y`) without answers, and the manifests (seeds, pool sizes, exclusion of every question used before, hashes) |
| `data/v4_labels/` | Their answers, sealed until the confirmatory run (sha256 in the manifests) |
| `data/heldout/`, `data/heldout_labels/`, `data/*_{dev,test,fresh}.jsonl` | Questions of the earlier runs, which form the 5,272 development questions of CTP |
| `results/v4/gen/` | Slow votes on the fresh questions: 12 chain-of-thought samples per question and agent with full text (`*.jsonl.gz`), config and timing (`*.meta.json`); unchanged, their sha256 are listed in `experiments/prespec_v4.md` |
| `results/v4/fast_heldout/`, `results/v3/fast/`, `results/v3/fast_heldout/` | Fast votes (option distributions / direct numeric answers), fresh and development questions |
| `results/v3/gen/`, `results/v3/joint_dev.pkl` | Slow votes on the development questions. To keep the archive small, `results/v3/gen/` holds the generation files without the chain-of-thought text field; every field the pipeline reads (answer, token counts, log-probabilities, finish reason) is kept, so their sha256 differ from `logs/v3/heldout_gen_sha256.txt`. |
| `results/v4/frozen_v4.json`, `results/v4/frozen_v4_abl.json` | Frozen choices made on development data before the confirmatory run: per task and budget, the knob of CTP and of every baseline, the best baseline per task, the strongest baseline; the ablation knobs |
| `results/v4/dev/cv_*.json` | Cross-fitted development results of the design steps (the final one is `cv_final.json`) |
| `results/v4/confirm/summary.json` | Output of the single confirmatory run: accuracy and cost of every method at every budget, paired differences, bootstrap CIs, Holm-adjusted permutation p-values, the criterion, the ablations |
| `results/v4/confirm/per_question_frozen.pkl` | Per-question outcomes (correct, cost, stopping step, top posterior) of the confirmatory run for every frozen knob. The run wrote `per_question.pkl` (874 MB, every knob of every method; sha256 in `logs/v4/confirm_sha256.txt`); this file is its restriction to the knobs used in the paper, made by `code/v4/release_compact.py`. |
| `results/v4/post/post.json` | Descriptive analyses reported in the paper and the supplement: calibration, escalation, output-token cost model, scorer learning curve |
| `results/v4/teamb/`, `results/v4/teamb_post/teamb.json`, `logs/v4/teamb_post.log` | Second team (post hoc): SmolLM3-3B generations (text field removed, as above), fast votes and the result of re-running the protocol |
| `results/v4/posthoc_r3/posthoc_r3.json` | Post hoc checks after the confirmatory run (`code/v4/posthoc_r3.py`): the composite FCC→WV baseline at every budget (tuned on development data, evaluated once on the fresh questions) and CTP at matched spend at B=4 |
| `code/v4/` | `prepare_fresh*.py` (draw and seal the fresh questions), `run_v4*_gen.sh` (generation), `ctp4.py` (CTP), `baselines4.py`, `cv_dev.py`, `freeze_v4.py`, `freeze_ablations.py` (development selection), `make_prespec_v4.py`, `mock_dryrun_v4.sh`, `run_confirm_v4.py` (single confirmatory run: checks the protocol hash, writes a DONE marker, refuses to run twice), `post_v4.py`, `write_numbers_v4.py`, `write_main_table.py`, `write_supp_tables_v4.py`, `teamb/teamb_post.py`, `posthoc_r3.py`, `release_compact.py` |
| `code/v3/`, `code/common.py` | Generation (`gen_team.py`, `gen_fast.py`), team record builder (`joint.py`), budget and bootstrap helpers (`budget.py`), earlier design, team-B generation (`teamb/`) |
| `review/recompute_v4.py` | Independent recomputation of the numbers in `manuscript/numbers.tex` from the per-question file (does not reuse the writing scripts); expects 0 failures |
| `manuscript/`, `supplementary/`, `figures_src/`, `tools/` | LaTeX sources, `numbers.tex` (single source of every number), figure scripts, plot style |
| `build_original.sh`, `make_submission_original.sh` | Build scripts used on the original machine (absolute paths) |

## Check the numbers (CPU only)

Python 3.10+ with numpy, scipy, scikit-learn, matplotlib; a TeX distribution with IEEEtran.

```
python review/recompute_v4.py             # independent check of manuscript/numbers.tex, expects "failures 0"
cd manuscript && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Verify the protocol hash

```
head -c 19265 experiments/prespec_v4.md | sha256sum     # must equal the hash in logs/v4/prespec_hash.txt
```

## Re-run the confirmatory evaluation

`code/v4/run_confirm_v4.py` ran once on the original machine. To re-apply the frozen pipeline to the cached fresh outputs
and answers, use `--dry` with a copy of the label files and an output directory whose paths contain `MOCK_` and lie
outside the archive; it refits the scorer on the development questions, evaluates every knob of every method and
re-creates the full `per_question.pkl` and `summary.json`. The scripts use the absolute paths of the original machine
(`ROOT` at the top of each script); set them to the archive root first.

## Models and generation

Main team: Qwen2.5-3B-Instruct, Gemma-2-2B-it, Qwen3-1.7B (thinking disabled). Second team: Qwen3-1.7B replaced by
SmolLM3-3B. vLLM, bfloat16, one GPU. Slow votes: temperature 0.7, top-p 0.95, at most 512 new tokens; fast votes: greedy
with a forced answer prefix (see the supplement).
