#!/usr/bin/env bash
# v4 one-command rebuild (CTP method paper): descriptive post-confirmation analysis -> numbers -> figures -> TikZ -> PDF -> checks.
# Uses only cached results (no GPU). The confirmatory run itself (code/v4/run_confirm_v4.py) runs once and is NOT repeated here.
set -e
ROOT=/home/zyc/auto/research/2026-11-19_cscwd27_debate
CPY=/home/zyc/auto/research/_shared/venv/bin/python
GPY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
cd $ROOT
test -e results/v4/confirm/CONFIRM.done || { echo "confirmatory run missing"; exit 1; }
test -e results/v4/post/post.json || env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 $GPY code/v4/post_v4.py >/dev/null
env -u PYTHONPATH nice -n 10 $GPY code/v4/write_numbers_v4.py
env -u PYTHONPATH nice -n 10 $GPY code/v4/write_main_table.py
env -u PYTHONPATH nice -n 10 $GPY code/v4/write_supp_tables_v4.py
env -u PYTHONPATH nice -n 10 $CPY figures_src/make_figures.py
for f in figures_src/tikz/*.tex; do bash /home/zyc/auto/research/_shared/tikzbuild.sh $ROOT/$f >/dev/null; cp ${f%.tex}.pdf manuscript/; done
bash /home/zyc/auto/research/_shared/texbuild.sh $ROOT/manuscript main
if [ -f supplementary/supplement.tex ]; then cp manuscript/numbers.tex manuscript/authors.tex supplementary/; bash /home/zyc/auto/research/_shared/texbuild.sh $ROOT/supplementary supplement >/dev/null && echo "supplement OK"; fi
cp manuscript/main.pdf CSCWD2027_debate.pdf
echo "== checks"
echo "pages: $(pdfinfo manuscript/main.pdf | grep Pages | awk '{print $2}') (limit 6 incl. references)"
echo "undefined refs/cites: $(grep -cE 'undefined' manuscript/main.log || true)"
echo "TBD in PDF: $(pdftotext manuscript/main.pdf - | grep -c TBD || true)"
echo "empty numbers keys: $(grep -cE '\\\\defres\{[^}]*\}\{\}' manuscript/numbers.tex || true)"
echo "overfull: $(grep -c Overfull manuscript/main.log || true)"
(cd /tmp && $CPY /home/zyc/auto/research/_shared/pagefill.py $ROOT/manuscript/main.pdf --limit 6) || true
(cd /tmp && $CPY /home/zyc/auto/research/_shared/figwords.py $ROOT/figures_src/tikz/fig_method.pdf && \
           $CPY /home/zyc/auto/research/_shared/figwords.py --plot $ROOT/manuscript/fig_frontier.pdf) || true
