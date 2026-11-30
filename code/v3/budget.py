"""Budget-matched selection: for every method and budget B (in units of one chain-of-thought call of the task,
mean total tokens on development data), pick the knob with the best development accuracy whose development mean cost
is <= B * cot1. Used identically for CTP (cross-fitted outcomes) and every baseline."""
import numpy as np
BASELINES = ['SC-single', 'AC-single', 'ESC-single', 'SC-team', 'AC-team', 'ESC-team', 'Fast-best', 'Fast-team', 'Gate-AC']

def select(R, cot1, B):
    """R: {(method, knob): (acc, cost, calls)} on development data -> {method: (knob, acc, cost)}"""
    out = {}
    for name in sorted(set(k[0] for k in R)):
        best = None
        for (m, kn), v in R.items():
            if m != name: continue
            a, c = v[0].mean(), v[1].mean()
            if c <= B * cot1 and (best is None or a > best[1] + 1e-12 or (abs(a - best[1]) < 1e-12 and c < best[2])):
                best = (kn, a, c)
        if best is not None: out[name] = best
    return out

def boot_diff(a, b, groups, nb=10000, seed=20261128):
    """paired bootstrap, stratified by task: mean over tasks of per-task mean difference (equal task weights)."""
    rng = np.random.default_rng(seed); d = np.asarray(a, float) - np.asarray(b, float); groups = np.asarray(groups)
    gs = sorted(set(groups)); idx = [np.where(groups == g)[0] for g in gs]
    point = np.mean([d[ix].mean() for ix in idx])
    bs = np.zeros(nb)
    for r in range(nb):
        bs[r] = np.mean([d[ix][rng.integers(0, len(ix), len(ix))].mean() for ix in idx])
    return point, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
