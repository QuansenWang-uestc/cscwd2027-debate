# Release: "Vote, Debate, or Stop? A Cost-Matched Study of Collaboration among Small LLM Agents"

This archive is the supplementary material of the paper (CSCWD 2027 submission). It contains the supplementary
document, all code, the two pre-specified protocols with their timestamp/hash logs, the cached model outputs, and the
result files from which every number in the paper is written. No model weights are included.

## Contents

| Path | What it is |
|---|---|
| `supplementary/supplement.tex` | Supplementary document: full proofs, prompts, additional tables, fresh-data check, post hoc analyses |
| `experiments/preregistration.md` | Protocol 1 (controller study). Written 2026-11-19 before any pilot result was inspected; its revision log (R0-R3) records every change and the freeze before the single test run. It has no separate hash log; its timestamps are inside the file. |
| `experiments/preregistration_v2.md` | Protocol 2 (fresh-data check and the FPC method). Sections 1-9 were written before any fresh question was drawn; the sha256 of these sections (first 12,292 bytes) is in `logs/v2/prereg_hash.txt` (2026-11-23 18:27:48). Section 10 is an appended log, including the outcome (criterion not met). |
| `experiments/pilot_r2_output.txt` | Development pilot output (go/no-go of protocol 1) |
| `logs/v2/prereg_hash.txt`, `logs/gpu_v2.log` | Hash and timestamp log of protocol 2 and its single confirmatory run; GPU lock log of the second phase |
| `data/` | Question samples used: `<benchmark>_{dev,test,fresh}.jsonl` (id, question, options, gold answer), `fresh_manifest.json` (seeds, pool sizes, overlap checks) |
| `results/gen/` | Cached transcripts, one file per model x benchmark x split: 12 independent answers and two debate rounds of three agents per question (`*.jsonl.gz`), with generation config and timing (`*.meta.json`) |
| `results/eval/`, `results/stats.json` | Single test evaluation of all methods (per-setting summaries, per-question outcomes `*.npz`) and paired statistics |
| `results/v2/score/`, `results/v2/eval_fresh/` | Fast-agent answer scores; single confirmatory run on the fresh questions (`summary.json`) and descriptive analyses |
| `results/posthoc/` | Post hoc analyses (conformity, generation time, mixed-model voting) |
| `code/` | Phase 1: `prepare_data.py` (samples), `common.py` (prompts, answer parsing), `gen_debate.py` / `gen_multi.py` (vLLM generation), `evallib.py` (all stopping/voting rules and the value-aware controller), `pilot.py` (development pilot), `run_eval.py` (single test run), `stats.py` (paired bootstrap, sign-flip permutation tests, Holm), `write_numbers.py`, `frozen.json` (frozen design) |
| `code/v2/` | Phase 2: `prepare_fresh.py` (fresh draw), `gen_score.py` (fast-agent scores), `gen_review.py` and `explore*.py` (development explorations that were not adopted), `evallib2.py` (FPC = `run_pac`), `crossfit.py`, `run_eval_v2.py` (single confirmatory run), `describe_fresh.py`, `stats_fresh_extra.py`, `write_numbers_v2.py`, `gpu_budget.py`, `frozen_v2.json` |
| `code/posthoc/` | `analyze.py` -> `summarize.py` (bootstrap) -> `write_numbers_posthoc.py` |
| `review/recompute_posthoc.py` | Independent recomputation of the post hoc numbers from the raw transcripts |
| `manuscript/`, `supplementary/`, `figures_src/` | LaTeX sources of the paper and the supplement, figure scripts; `manuscript/numbers.tex` is the single number source |
| `tools/` | `figstyle.py` (plot style) and `numbers_io.py` (reader for numbers.tex), used by the figure script |
| `build_original.sh` | The build script used on the original machine (absolute paths; see below for a portable version) |

## Rebuild numbers.tex, the figures, and the PDFs (CPU only, a few minutes)

Tested with Python 3.14, numpy 2.5, scipy 1.18, matplotlib 3.11, and TeX Live (pdflatex, bibtex).

```bash
python3 -m venv venv && . venv/bin/activate && pip install numpy scipy matplotlib
python code/write_numbers.py                      # phase-1 keys (rewrites manuscript/numbers.tex)
python code/v2/write_numbers_v2.py                # appends fresh-data keys (fr_*)
python code/posthoc/analyze.py && python code/posthoc/summarize.py && python code/posthoc/write_numbers_posthoc.py   # ph_*
PYTHONPATH=tools python figures_src/make_figures.py
(cd figures_src/tikz && pdflatex fig_method.tex) && cp figures_src/tikz/fig_method.pdf manuscript/
(cd manuscript && pdflatex main && bibtex main && pdflatex main && pdflatex main)
(cd supplementary && pdflatex supplement && pdflatex supplement)
python review/recompute_posthoc.py                # expects "0 failures"
```

Re-running the evaluations from the cached transcripts: `code/run_eval.py`, `code/stats.py`, `code/v2/run_eval_v2.py`.
Note that the test split and the fresh split were each evaluated once for the paper; re-running reproduces those runs.
Regenerating transcripts needs a GPU, vLLM 0.34.0 and the model weights (`code/gen_debate.py`, `code/gen_multi.py`,
`code/v2/gen_score.py`). The shell scripts (`code/*.sh`, `code/env.sh`, `build_original.sh`) contain absolute paths of
the original machine; set `ROOT` to the folder of this archive.

## Data and model sources, licences

- GSM8K (`openai/gsm8k` on Hugging Face), MIT licence.
- ARC-Challenge (`allenai/ai2_arc`), CC BY-SA 4.0. The ARC samples in `data/` are shared under the same licence.
- MMLU (`cais/mmlu`), MIT licence.
- Models (outputs only, no weights): Qwen2.5-3B-Instruct (Qwen Research License), Gemma-2-2B-it (Gemma Terms of Use),
  Qwen3-1.7B (Apache 2.0), as stated on their model cards. Check the model cards for the current terms.
- Our code and result files: released for research use with the paper; the authors add the licence of the repository.

Samples: development and test questions are disjoint random samples of each official test split (seed 20261119);
the 1,372 fresh questions were drawn later with new seeds and are disjoint by id and exact text from all earlier ones
(`data/fresh_manifest.json`).

## Compute used

- Generation: vLLM 0.34.0, bfloat16, one NVIDIA RTX 5090 shared with another service, at most 10 GiB per job.
- Phase 1 (development and test transcripts, 4,800 questions x 18 calls = 86,400 agent calls): 98 GPU minutes of
  generation (sum of `total_s` in the 18 meta files), plus about 12 minutes of pilot and smoke tests.
- Phase 2 (fast-agent scores, development explorations, fresh transcripts with 74,088 agent calls and 6,157 fast-agent
  prompts): 85.5 GPU minutes of lock time (`logs/gpu_v2.log`, `code/v2/gpu_budget.py`).
- Evaluation, statistics, post hoc analyses and figures: CPU only (at most 6 threads).


## Supplementary material

Compile [supplementary/supplement.tex](supplementary/supplement.tex) with pdfLaTeX from the supplementary directory to generate the supplementary PDF. Keep the adjacent manuscript directory available.
