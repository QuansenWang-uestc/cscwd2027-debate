"""v2 development data: every question used so far (old dev + old test) is development data (REDESIGN 2026-11-23).
Loads the 12 independent samples per question with their per-sample signals."""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import read_gen, is_correct, GEN
from evallib import find_gen

MODELS = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']
DATASETS = ['gsm8k', 'arc', 'mmlu']


class Q:
    """Arrays for one setting: n questions x 12 samples."""
    def __init__(self, recs, typ):
        self.n = len(recs); self.typ = typ
        self.ids = [r['id'] for r in recs]
        self.gold = [r['gold'] for r in recs]
        self.pred = [[s['pred'] for s in r['sc']] for r in recs]
        self.lp = np.array([[s['mean_lp'] if s['mean_lp'] is not None else -5.0 for s in r['sc']] for r in recs])
        self.mp = np.array([[s['mean_p'] if s['mean_p'] is not None else 0.0 for s in r['sc']] for r in recs])
        self.ng = np.array([[s['n_gen'] for s in r['sc']] for r in recs], float)
        self.trunc = np.array([[s['finish'] == 'length' for s in r['sc']] for r in recs])
        self.tot = np.array([[s['n_gen'] + s['n_prompt'] for s in r['sc']] for r in recs], float)
        self.corr = np.array([[is_correct(p, g, typ) for p in ps] for ps, g in zip(self.pred, self.gold)])
        self.recs = recs


def load(model, ds, splits=('dev', 'test')):
    recs = []
    for sp in splits:
        recs += read_gen(find_gen(model, ds, sp))
    return Q(recs, 'num' if ds == 'gsm8k' else 'mc')


def load_path(path, ds):
    return Q(read_gen(path), 'num' if ds == 'gsm8k' else 'mc')
