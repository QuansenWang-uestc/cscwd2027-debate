#!/usr/bin/env bash
# v4: assemble submission/ (paper, supplement, Overleaf zip with clean-unzip test, release zip for \suppurl). Run after ./build.sh.
set -euo pipefail
ROOT=/home/zyc/auto/research/2026-11-19_cscwd27_debate
SH=/home/zyc/auto/research/_shared
SUB=$ROOT/submission
STAGE=${STAGE:-/tmp/claude-0/-workspace-home-zyc-auto/fea21ed3-67be-4199-8fd7-db685d812083/scratchpad/release_debate}
cd $ROOT
rm -rf $SUB; mkdir -p $SUB
cp manuscript/main.pdf $SUB/CSCWD2027_debate.pdf
cp supplementary/supplement.pdf $SUB/CSCWD2027_debate_supplement.pdf
# ---- Overleaf zip (flat)
OV="main.tex authors.tex numbers.tex intro.tex related.tex method.tex setup.tex results.tex guidance.tex conclusion.tex
    table_main.tex refs.bib IEEEtran.cls IEEEtran.bst fig_method.pdf fig_frontier.pdf"
(cd manuscript && zip -q -X $SUB/CSCWD2027_debate_overleaf.zip $OV)
cp $SUB/CSCWD2027_debate_overleaf.zip $ROOT/CSCWD2027_debate_overleaf.zip
T=$(mktemp -d -p $(dirname $STAGE) ovtest.XXXX); (cd $T && unzip -q $SUB/CSCWD2027_debate_overleaf.zip)
bash $SH/texbuild.sh $T main >/dev/null
pdftotext $T/main.pdf $T/zip.txt; pdftotext $SUB/CSCWD2027_debate.pdf $T/main.txt
cmp -s $T/zip.txt $T/main.txt && echo "overleaf zip: clean unzip compiles, $(pdfinfo $T/main.pdf | awk '/Pages/{print $2}') pages, text identical" \
  || { echo "overleaf zip text DIFFERS"; exit 1; }
echo "overleaf zip overfull: $(grep -c Overfull $T/main.log || true)"; rm -rf $T
# ---- release staging (results not reported in the paper are not shipped; see code/v4/release_compact.py)
rm -rf $STAGE; mkdir -p $STAGE
cp $SUB/CSCWD2027_debate_supplement.pdf $STAGE/supplement.pdf
mkdir -p $STAGE/code/v3 $STAGE/code/v4/teamb $STAGE/tools $STAGE/experiments $STAGE/logs/v3 $STAGE/logs/v4 $STAGE/logs/v2 \
         $STAGE/data/heldout $STAGE/data/heldout_labels $STAGE/data/v4_heldout $STAGE/data/v4_labels \
         $STAGE/results/v3/confirm $STAGE/results/v3/r2 $STAGE/results/v3/fast $STAGE/results/v3/fast_heldout \
         $STAGE/results/v4/confirm $STAGE/results/v4/dev $STAGE/results/v4/gen $STAGE/results/v4/fast_heldout \
         $STAGE/results/v4/teamb/fast $STAGE/results/v4/teamb_post \
         $STAGE/manuscript $STAGE/supplementary $STAGE/figures_src/tikz $STAGE/review
cp code/common.py $STAGE/code/
cp code/v3/*.py code/v3/*.sh $STAGE/code/v3/; cp -r code/v3/r2 code/v3/teamb $STAGE/code/v3/ 2>/dev/null || true
cp code/v4/*.py code/v4/*.sh $STAGE/code/v4/; cp code/v4/teamb/*.py $STAGE/code/v4/teamb/
cp $SH/figstyle.py $SH/numbers_io.py $STAGE/tools/
cp experiments/preregistration.md experiments/preregistration_v2.md experiments/preregistration_v3.md experiments/prespec_v4.md $STAGE/experiments/
cp logs/v3/prereg_hash.txt logs/v3/heldout_gen_sha256.txt logs/v3/confirm_sha256.txt logs/v3/confirm_run.log logs/v3/freeze_final.log $STAGE/logs/v3/
cp logs/v4/prespec_hash.txt logs/v4/confirm_run.log logs/v4/confirm_sha256.txt logs/v4/freeze_v4_fix.log logs/v4/freeze_abl_fix.log logs/v4/cv_final.log logs/v4/teamb_post.log $STAGE/logs/v4/
cp logs/v2/prereg_hash.txt $STAGE/logs/v2/
cp data/heldout/* $STAGE/data/heldout/; cp data/heldout_sealed/labels.jsonl $STAGE/data/heldout_labels/
cp data/v4_heldout/* $STAGE/data/v4_heldout/
cp data/v4_sealed/labels.jsonl $STAGE/data/v4_labels/labels_v4.jsonl; cp data/v4x_sealed/labels.jsonl $STAGE/data/v4_labels/labels_v4x.jsonl; cp data/v4y_sealed/labels.jsonl $STAGE/data/v4_labels/labels_v4y.jsonl
cp data/{gsm8k,arc,mmlu}_{dev,test,fresh}.jsonl $STAGE/data/
cp results/v3/frozen_v3.json results/v3/joint_dev.pkl $STAGE/results/v3/
cp results/v3/confirm/summary.json results/v3/confirm/CONFIRM.done $STAGE/results/v3/confirm/; cp results/v3/r2/*.json $STAGE/results/v3/r2/ 2>/dev/null || true
cp results/v3/fast/* $STAGE/results/v3/fast/; cp results/v3/fast_heldout/* $STAGE/results/v3/fast_heldout/
cp results/v4/frozen_v4.json results/v4/frozen_v4_abl.json $STAGE/results/v4/
cp results/v4/dev/cv_*.json $STAGE/results/v4/dev/
cp results/v4/confirm/summary.json results/v4/confirm/CONFIRM.done $STAGE/results/v4/confirm/
cp results/v4/gen/* $STAGE/results/v4/gen/; cp results/v4/fast_heldout/* $STAGE/results/v4/fast_heldout/
cp results/v4/teamb/fast/* $STAGE/results/v4/teamb/fast/; cp results/v4/teamb_post/teamb.json $STAGE/results/v4/teamb_post/
env -u PYTHONPATH /home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python code/v4/release_compact.py $STAGE
(cd manuscript && cp $OV $STAGE/manuscript/)
cp supplementary/*.tex supplementary/IEEEtran.cls $STAGE/supplementary/
cp figures_src/make_figures.py $STAGE/figures_src/; cp figures_src/tikz/fig_method.tex $STAGE/figures_src/tikz/
cp review/recompute_v4.py $STAGE/review/
(cd $STAGE && env -u PYTHONPATH /home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python -I review/recompute_v4.py | tail -1 | sed 's/^/release recompute: /')
cp build.sh $STAGE/build_original.sh; cp make_submission.sh $STAGE/make_submission_original.sh
cp README_release.md $STAGE/README.md
find $STAGE -name '__pycache__' -prune -exec rm -rf {} + ; find $STAGE -name '*.pyc' -delete
(cd $STAGE && zip -q -r -X $SUB/release_debate.zip .)
echo "release zip: $(du -h $SUB/release_debate.zip | cut -f1), $(unzip -l $SUB/release_debate.zip | tail -1 | awk '{print $2}') files"
cp $ROOT/SUBMIT_CHECKLIST.md $SUB/
(cd $SUB && sha256sum *.pdf *.zip > SHA256SUMS)
