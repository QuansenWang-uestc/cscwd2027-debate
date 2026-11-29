"""Data figures. All plotted numbers are read from manuscript/numbers.tex (written by code/write_numbers.py).
Run with the shared CPU venv (no PYTHONPATH)."""
import os, sys
sys.path.append('/home/zyc/auto/research/_shared')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import figstyle as fs
from numbers_io import load, as_list

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
NUM = os.environ.get('C1_NUMBERS', os.path.join(ROOT, 'manuscript', 'numbers.tex'))
OUTD = os.environ.get('C1_FIGOUT', os.path.join(ROOT, 'manuscript'))
os.makedirs(OUTD, exist_ok=True)
fs.set_style(8)   # 8 pt base -> 7 pt ticks/legend at final size (figures are placed at ~100% scale)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Nimbus Sans', 'DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans'})
V = load(NUM)
OI = dict(black='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73', blue='#0072B2', purple='#CC79A7')
VOTE, DEBATE = OI['blue'], OI['green']   # same colours as the vote / debate nodes of Fig. 1

STYLE = {  # name: (label, color, marker, linestyle, filled)
    'sc': ('SC@k', VOTE, 'o', '-', True),
    'ac': ('Adaptive-Consistency', OI['black'], 's', '-', True),
    'esc': ('ESC', OI['sky'], '^', '-', True),
    'unanimity': ('Unanimity stop', OI['purple'], 'v', 'none', True),
    'debate': ('Debate (last round)', DEBATE, 'D', ':', False),
    'debate_pool': ('Debate (transcript)', DEBATE, 'D', '--', True),
    'ours': ('Controller (ours)', fs.OURS, '*', '-', True),
}


def frontier(xs, ys):
    """Upper-left Pareto frontier of (cost, accuracy) points."""
    pts = sorted(zip(xs, ys), key=lambda p: (p[0], -p[1]))
    out, best = [], -1
    for x, y in pts:
        if y > best + 1e-12:
            out.append((x, y)); best = y
    return [p[0] for p in out], [p[1] for p in out]


def fig_frontier():
    dsets = [('gsm8k', 'GSM8K'), ('arc', 'ARC-Challenge'), ('mmlu', 'MMLU')]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25))
    for ax, (ds, title) in zip(axes, dsets):
        for m, (lab, col, mk, ls, filled) in STYLE.items():
            x = as_list(V.get(f'fig_front_{ds}_{m}_x')); y = as_list(V.get(f'fig_front_{ds}_{m}_y'))
            if not x:
                continue
            fx, fy = frontier(x, y)
            ours = m == 'ours'
            ax.plot(fx, fy, linestyle=ls if ls != 'none' else 'none', color=col, marker=mk, ms=6.5 if ours else 3.6,
                    mfc=col if filled else 'white', mew=0.9, lw=1.8 if ours else 1.0, label=lab, zorder=5 if ours else 3)
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8, 12]); ax.set_xticklabels(['1', '2', '4', '8', '12'])
        ax.set_xlim(0.9, 13)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel('Calls per question')
    axes[0].set_ylabel('Accuracy (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=7, bbox_to_anchor=(0.5, 1.09), fontsize=7, handlelength=1.8,
               columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(w_pad=0.8)
    fs.save(fig, os.path.join(OUTD, 'fig_frontier.pdf'))


def fig_agree():
    """Accuracy after each next action, split by the agreement level of the three initial answers (test, pooled)."""
    levels = [('split', 'Split'), ('majority', 'Majority (2 of 3)'), ('unanimous', 'Unanimous')]
    # (key, legend label, colour, marker, filled)
    acts = [('a3', 'Stop at 3 answers', fs.GREY, 'o', True),
            ('v6', 'Vote, 6 calls', VOTE, 's', True), ('v12', 'Vote, 12 calls', VOTE, 'D', True),
            ('d1', 'Debate 1 round', DEBATE, '^', False), ('d2', 'Debate 2 rounds', DEBATE, 'v', False),
            ('d1_pool', 'Debate 1 round (transcript)', DEBATE, '^', True),
            ('d2_pool', 'Debate 2 rounds (transcript)', DEBATE, 'v', True)]
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.2))
    for ax, (lev, title) in zip(axes, levels):
        vals = [float(V.get(f'fig_agree_{lev}_{a}') or 'nan') for a, *_ in acts]
        for i, ((a, lab, col, mk, filled), v) in enumerate(zip(acts, vals)):
            ax.plot([i], [v], marker=mk, color=col, ms=5.5, ls='none', mfc=col if filled else 'white', mew=1.1, zorder=3)
        ax.axhline(vals[0], color=fs.GREY, lw=0.7, ls=':', zorder=1)
        n = V.get(f'fig_agree_{lev}_share')
        ax.set_title(f'{title}\n({n}% of questions)', fontsize=7.5)
        ax.set_xticks([]); ax.set_xlim(-0.8, len(acts) - 0.2)
        lo, hi = np.nanmin(vals), np.nanmax(vals); pad = max(1.0, 0.15 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
        ax.tick_params(axis='y', labelsize=7)
    axes[0].set_ylabel('Accuracy (%)', fontsize=7.5)
    # legend: one entry per action; each debate entry shows its open (last-round vote) and filled (transcript vote) marker
    from matplotlib.legend_handler import HandlerTuple
    mkh = lambda col, mk, filled: plt.Line2D([], [], marker=mk, color=col, ls='none', ms=5.5, mew=1.1, mfc=col if filled else 'white')
    ent = [('Stop at 3 answers', mkh(fs.GREY, 'o', True)), ('Debate 1 round', (mkh(DEBATE, '^', False), mkh(DEBATE, '^', True))),
           ('Vote, 6 calls', mkh(VOTE, 's', True)), ('Debate 2 rounds', (mkh(DEBATE, 'v', False), mkh(DEBATE, 'v', True))),
           ('Vote, 12 calls', mkh(VOTE, 'D', True))]          # column-major fill: row 1 stop/vote, row 2 debate
    fig.legend([h for _, h in ent], [l for l, _ in ent], loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.6, columnspacing=0.8, handletextpad=0.3, labelspacing=0.35,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})
    fig.tight_layout(w_pad=0.4, rect=(0, 0.14, 1, 1))
    fs.save(fig, os.path.join(OUTD, 'fig_agree.pdf'))


if __name__ == '__main__':
    fig_frontier()
    fig_agree()
    print('figures written to', OUTD)
