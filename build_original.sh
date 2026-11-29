#!/usr/bin/env bash
# One-command rebuild: numbers -> figures -> TikZ -> PDF -> checks. Uses only cached results (no GPU).
set -e
ROOT=/home/zyc/auto/research/2026-11-19_cscwd27_debate
CPY=/home/zyc/auto/research/_shared/venv/bin/python
cd $ROOT
env -u PYTHONPATH nice -n 10 $CPY code/write_numbers.py
env -u PYTHONPATH nice -n 10 $CPY code/v2/write_numbers_v2.py      # appends the fresh-data keys (fr_*)
# post hoc analyses (2026-11-24; CPU, cached transcripts only): analysis -> summary (bootstrap) -> keys (ph_*)
env -u PYTHONPATH OMP_NUM_THREADS=4 nice -n 10 $CPY code/posthoc/analyze.py >/dev/null
env -u PYTHONPATH OMP_NUM_THREADS=4 nice -n 10 $CPY code/posthoc/summarize.py >/dev/null
env -u PYTHONPATH nice -n 10 $CPY code/posthoc/write_numbers_posthoc.py
env -u PYTHONPATH nice -n 10 $CPY figures_src/make_figures.py
for f in figures_src/tikz/*.tex; do bash /home/zyc/auto/research/_shared/tikzbuild.sh $ROOT/$f >/dev/null; cp ${f%.tex}.pdf manuscript/; done
bash /home/zyc/auto/research/_shared/texbuild.sh $ROOT/manuscript main
bash /home/zyc/auto/research/_shared/texbuild.sh $ROOT/supplementary supplement >/dev/null && echo "supplement OK"
cp manuscript/main.pdf CSCWD2027_debate.pdf; cp supplementary/supplement.pdf supplementary/supplement_compiled.pdf 2>/dev/null || true
echo "== checks"
echo "pages: $(pdfinfo manuscript/main.pdf | grep Pages | awk '{print $2}') (limit 6 incl. references)"
echo "undefined refs/cites: $(grep -cE 'undefined' manuscript/main.log || true)"
echo "TBD in PDF: $(pdftotext manuscript/main.pdf - | grep -c TBD || true)"
echo "empty numbers keys: $(grep -cE '\\\\defres\{[^}]*\}\{\}' manuscript/numbers.tex || true)"
echo "watermarks: $(pdftotext manuscript/main.pdf - | grep -ci 'EXPECTED VALUES' || true)"
echo "overfull: $(grep -c Overfull manuscript/main.log || true)"
(cd /tmp && $CPY /home/zyc/auto/research/_shared/pagefill.py $ROOT/manuscript/main.pdf --limit 6) || true
(cd /tmp && $CPY /home/zyc/auto/research/_shared/figwords.py $ROOT/figures_src/tikz/fig_method.pdf && \
           $CPY /home/zyc/auto/research/_shared/figwords.py --plot $ROOT/manuscript/fig_frontier.pdf $ROOT/manuscript/fig_agree.pdf) || true
