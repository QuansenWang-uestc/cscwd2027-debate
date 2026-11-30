"""Data figure (Fig. 2): held-out accuracy vs cost per task. All plotted numbers are read from
manuscript/numbers.tex (written by code/v4/write_numbers_v4.py). Run with the shared CPU venv (no PYTHONPATH).

Redrawn 2026-11-30 following K-Dense-AI scientific-visualization: object-oriented API, layout="constrained",
figsize = final printed size (IEEE \\textwidth = 516 pt = 7.14 in; included at width=\\textwidth, scale 1.0),
no bbox_inches="tight", Okabe-Ito colours with a distinct marker/line style per series (ours #D55E00),
legend outside the data, declared log x-axis, Type 42 fonts, opaque white background.
Same data, same envelope estimator, same axis limits as the previous version.
Font: TeX Gyre Heros (the family the TikZ Fig. 1 uses via tgheros); falls back to Liberation Sans if unavailable."""
import os, sys
sys.path.append('/home/zyc/auto/research/_shared')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager
import figstyle as fs
from numbers_io import load

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
NUM = os.environ.get('C1_NUMBERS', os.path.join(ROOT, 'manuscript', 'numbers.tex'))
OUTD = os.environ.get('C1_FIGOUT', os.path.join(ROOT, 'manuscript'))


def sans_family():
    """TeX Gyre Heros as TrueType (matplotlib embeds Type 42 only from TrueType outlines)."""
    ttf = os.path.join(HERE, 'fonts', 'texgyreheros-regular.ttf')
    otf = ('/home/zyc/auto/research/2026-11-05_jiis_manuscript/tools/tinytex/.TinyTeX/texmf-dist/fonts/'
           'opentype/public/tex-gyre/texgyreheros-regular.otf')
    if not os.path.exists(ttf) and os.path.exists(otf):
        try:
            sys.path.insert(0, os.path.join(HERE, 'fonts'))
            from otf2ttf import convert
            convert(otf, ttf)
        except Exception as e:  # fontTools missing: fall back below
            print('font conversion skipped:', e)
    if os.path.exists(ttf):
        font_manager.fontManager.addfont(ttf)
        return [font_manager.FontProperties(fname=ttf).get_name(), 'Liberation Sans']
    return ['Liberation Sans', 'Nimbus Sans', 'DejaVu Sans']


fs.set_style(8)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': sans_family(),
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'savefig.bbox': None, 'savefig.transparent': False,
                     'savefig.facecolor': 'white', 'figure.facecolor': 'white',
                     'axes.titlepad': 3.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0})
V = load(NUM)
def ser(k): return [float(x) for x in V[k].replace('$-$', '-').split(',')]
STYLE = [  # key, label, colour, marker, line   (every series: colour + its own marker + line style)
    ('ctp', 'CTP (ours)', fs.OURS, 'o', '-'),
    ('wv', 'WV', '#0072B2', 's', '-'),
    ('fcc', 'FCC', '#009E73', '^', '-'),
    ('acteam', 'AC-team', '#56B4E9', 'P', '--'),
    ('acsingle', 'AC', '#7F7F7F', 'h', '--'),
    ('cisc', 'CISC', '#CC79A7', 'D', ':'),
    ('gateplus', 'Gate+', '#E69F00', 'v', ':'),
]
def frontier(xs, ys):
    pts = sorted(zip(xs, ys), key=lambda p: (p[0], -p[1])); out, best = [], -1
    for x, y in pts:
        if y > best + 1e-12: out.append((x, y)); best = y
    return out

YSTEP = {'gsm8k': 4, 'arc': 2, 'mmlu': 4}   # tick spacing only; limits unchanged
fig, axs = plt.subplots(1, 3, figsize=(7.14, 1.895), layout='constrained')
fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.04)
for ax, (t, title) in zip(axs, [('gsm8k', 'GSM8K'), ('arc', 'ARC-Easy (transfer)'), ('mmlu', 'MMLU')]):
    for key, lab, col, mk, ls in STYLE:
        f = frontier(ser(f'fig_{t}_{key}_x'), ser(f'fig_{t}_{key}_y'))
        fx, fy = [p[0] for p in f], [p[1] for p in f]
        if key == 'ctp':   # dense envelope: thick line, markers spaced evenly along the drawn path
            lx = np.log(fx); grid = np.linspace(lx[0], lx[-1], 8)
            me = sorted(set([0, len(fx) - 1] + [int(np.argmin(np.abs(lx - g))) for g in grid]))  # both ends + even in log x
            ax.plot(fx, fy, ls=ls, color=col, lw=1.6, marker=mk, ms=3.0, markevery=me, label=lab, zorder=5)
        else:
            ax.plot(fx, fy, ls=ls, marker=mk, ms=2.8, lw=0.9, color=col, label=lab, zorder=3)
    ax.set_xscale('log'); ax.set_title(title)
    ax.set_xticks([0.5, 1, 2, 4, 8]); ax.set_xticklabels(['0.5', '1', '2', '4', '8'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlim(0.3, 12)
    lo = min(min(ser(f'fig_{t}_{k}_y')) for k, *_ in STYLE if ser(f'fig_{t}_{k}_x')[0] <= 12)
    hi = max(max(ser(f'fig_{t}_{k}_y')) for k, *_ in STYLE)
    ax.set_ylim(max(lo, hi - 12) - 0.5, hi + 0.8)   # points far below the best curves are clipped; stated in the caption
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(YSTEP[t]))
    ax.grid(True, color=fs.LIGHT, lw=0.5)
axs[0].set_ylabel('Accuracy (%)')
fig.supxlabel('Cost (slow-vote units, log scale)', fontsize=8)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='outside upper center', ncol=7, frameon=False, handlelength=2.2, columnspacing=1.4,
           handletextpad=0.5, borderaxespad=0.1)
fig.savefig(os.path.join(OUTD, 'fig_frontier.pdf')); print('saved fig_frontier.pdf')
