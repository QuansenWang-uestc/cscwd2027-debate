"""Main evaluation (run ONCE on test after the method is frozen).
For every (model, dataset): calibrate/select knobs on dev, apply to test, save per-question outcomes,
knob sweeps (frontiers), calibration-subsample robustness. Usage: run_eval.py MODEL [MODEL ...]"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib import *

DATASETS = ['gsm8k', 'arc', 'mmlu']
BUDGETS = [4, 6]
FROZEN = json.load(open(os.path.join(os.path.dirname(__file__), 'frozen.json')))
VARIANT = dict(FROZEN['variants'])          # display name -> evallib variant name
for b in BASELINES:
    VARIANT[b] = b
METHODS = BASELINES + list(FROZEN['variants'].keys())
OUT = os.environ.get('C1_EVAL', os.path.join(os.path.dirname(__file__), '..', 'results', 'eval'))


def npz_save(path, d):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in d.items()})


def main(models):
    for model in models:
        DEV = {ds: Setting(model, ds, 'dev') for ds in DATASETS}
        for ds in DATASETS:
            dev, test = DEV[ds], Setting(model, ds, 'test')
            dev.prior_sets = [DEV[o] for o in DATASETS if o != ds]     # only used by '_shr' variants
            summ = dict(model=model, dataset=ds, n_dev=dev.n, n_test=test.n, dev_path=dev.path, test_path=test.path,
                        created=time.strftime('%Y-%m-%d %H:%M:%S'), budgets={})
            for B in BUDGETS:
                per_q, info = {}, {}
                for m in METHODS:
                    r = select_and_apply(VARIANT[m], dev, test, B)
                    if r is None:
                        continue
                    knob, dacc, dcost, o = r
                    info[m] = dict(knob=float(knob), dev_acc=float(dacc), dev_calls=float(dcost),
                                   test_acc=float(o['corr'].mean()), test_calls=float(o['calls'].mean()),
                                   test_gen=float(o['gen'].mean()), test_tot=float(o['tot'].mean()))
                    for k in ['corr', 'calls', 'gen', 'tot']:
                        per_q[f'{m}__{k}'] = o[k]
                base = [m for m in BASELINES if m in info]
                best = max(base, key=lambda m: (info[m]['dev_acc'], -info[m]['dev_calls']))
                info['best_base'] = dict(which=best)
                npz_save(os.path.join(OUT, f'{model}__{ds}__B{B}.npz'), per_q)
                summ['budgets'][str(B)] = info
            # matching full debate (2 debate rounds, 9 calls) and SC@12 accuracy at minimum cost: smallest-dev-cost lambda reaching their dev acc
            match = {}
            for ref_name, ref_fn in [('debate2', lambda S: run_fixed_debate(S, 2)), ('sc12', lambda S: run_sc(S, 12))]:
                ref_dev = ref_fn(dev)['corr'].mean(); ref_test = ref_fn(test)
                cands = []
                for lam, runner in method_grid(VARIANT['ours'].replace('_bud', ''), dev):  # all lambdas
                    o = runner(dev)
                    if o['corr'].mean() >= ref_dev - 1e-12:
                        cands.append((o['calls'].mean(), lam, runner))
                if cands:
                    c, lam, runner = min(cands, key=lambda x: (x[0], -x[1]))
                    o = runner(test)
                    match[ref_name] = dict(lam=float(lam), dev_calls=float(c), test_acc=float(o['corr'].mean()),
                                           test_calls=float(o['calls'].mean()), test_gen=float(o['gen'].mean()),
                                           ref_test_acc=float(ref_test['corr'].mean()), ref_test_calls=float(ref_test['calls'].mean()),
                                           ref_test_gen=float(ref_test['gen'].mean()))
                    npz_save(os.path.join(OUT, f'{model}__{ds}__match_{ref_name}.npz'),
                             dict(ours_corr=o['corr'], ours_calls=o['calls'], ref_corr=ref_test['corr'], ref_calls=ref_test['calls']))
            summ['match'] = match
            # frontiers on test (all knobs; for figures only)
            summ['sweep'] = {m: [list(map(float, x)) for x in sweep(VARIANT[m].replace('_bud', ''), dev, test)]
                             for m in ['sc', 'ac', 'esc', 'debate', 'unanimity', 'down'] + list(FROZEN['variants'].keys())}
            # calibration robustness: 5 random 80% subsamples of dev (seeds 0-4)
            rob = {}
            for B in BUDGETS:
                rob[str(B)] = {}
                for seed in range(5):
                    idx = np.sort(np.random.default_rng(seed).permutation(dev.n)[:int(0.8 * dev.n)])
                    sub = dev.subset(idx)
                    for m in METHODS:
                        r = select_and_apply(VARIANT[m], sub, test, B)
                        if r is not None:
                            rob[str(B)].setdefault(m, []).append([float(r[3]['corr'].mean()), float(r[3]['calls'].mean())])
            summ['robust'] = rob
            # descriptive dynamics on test
            summ['dyn'] = dict(round_acc=test.d_plur_corr.mean(0).tolist(), unan=test.d_unan.mean(0).tolist(),
                               sc_acc=test.sc_vote_corr[:, 1:].mean(0).tolist(),
                               agent_acc=test.d_agent_corr.mean((0, 2)).tolist(),
                               flip_c2w=[float(((test.d_plur_corr[:, t] == 1) & (test.d_plur_corr[:, t + 1] == 0)).mean()) for t in range(N_RD - 1)],
                               flip_w2c=[float(((test.d_plur_corr[:, t] == 0) & (test.d_plur_corr[:, t + 1] == 1)).mean()) for t in range(N_RD - 1)],
                               gen_per_call_round=[float(test.d_gen[:, t].mean()) for t in range(N_RD)],
                               tot_per_call_round=[float(test.d_tot[:, t].mean()) for t in range(N_RD)],
                               gen_per_call_sc=float(test.sc_gen.mean()))
            # which nodes the frozen policy ends at (B=6)
            base_variant = VARIANT['ours'].replace('_bud', '')
            shr = base_variant.endswith('_shr'); base_variant = base_variant.replace('_shr', '')
            vs = ValueStop(**OURS_VARIANTS[base_variant]).fit(dev, prior_sets=dev.prior_sets if shr else ())
            for B in BUDGETS:
                lam = summ['budgets'][str(B)]['ours']['knob']
                _, path = vs.run(test, lam)
                summ[f'ours_paths_B{B}'] = {nd: path.count(nd) for nd in NODES}
            agg = OURS_VARIANTS[base_variant].get('agg', 'last')
            summ['oracle'] = dict(zip(['B1', 'B2', 'B3', 'B4', 'B6', 'B9', 'B12'], oracle_curve(test, [1, 2, 3, 4, 6, 9, 12], agg)[0]))
            summ['oracle_reach'] = oracle_curve(test, [1], agg)[1]
            Tl, Tp = node_tables(test, 'last'), node_tables(test, 'pool')
            summ['node_acc'] = {nd: float(Tl[nd]['corr'].mean()) for nd in NODES}
            # accuracy of every action, split by the agreement level of the three initial answers (test)
            by = {}
            for lev, nm in enumerate(['split', 'majority', 'unanimous']):
                idx = Tl['a3']['agree'] == lev
                by[nm] = dict(n=int(idx.sum()), **{nd: (float(Tl[nd]['corr'][idx].mean()) if idx.any() else None) for nd in NODES},
                              d1_pool=(float(Tp['d1']['corr'][idx].mean()) if idx.any() else None),
                              d2_pool=(float(Tp['d2']['corr'][idx].mean()) if idx.any() else None))
            summ['by_agree'] = by
            summ['node_acc_pool'] = {nd: float(Tp[nd]['corr'].mean()) for nd in ['d1', 'd2']}
            allp = [p for qq in test.sc_pred for p in qq] + [p for qq in test.d_pred for rd in qq[1:] for p in rd]
            summ['invalid_rate'] = float(np.mean([p is None for p in allp]))
            summ['prop_check'] = check_props(dev, 'ours_pool')      # Prop. 1-2 on the estimated model (dev)
            with open(os.path.join(OUT, f'{model}__{ds}.json'), 'w') as f:
                json.dump(summ, f, indent=1)
            print(model, ds, 'B6:', {m: round(summ['budgets']['6'][m]['test_acc'] * 100, 1) for m in METHODS},
                  'best=', summ['budgets']['6']['best_base']['which'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
