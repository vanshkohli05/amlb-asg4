"""Compare model variations in memory using only dated historical features.

The alternative builds are generated from the unchanged generator in memory.
No outputs or input files are modified. All historical names, including those
in the training set, are subject to validate_model.dated_companies(). These are
in-sample development comparisons; no 2026-informed genre list is used.
"""
import gc
import types
from pathlib import Path
import numpy as np
import make_vectors as mv
import validate_model as val
import validate_ipo_rolling as rolling

SOURCE = (Path(__file__).resolve().parent / 'make_vectors.py').read_text()
NAMES = ('baseline', 'rank5', 'rank10', 'center25', 'center50', 'cold_manager_fallback')


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('Generator changed; update the experiment before running it.')
    return text.replace(old, new, 1)


def make_variant(name):
    text = SOURCE
    if name in ('rank5', 'rank10'):
        rank = 5 if name == 'rank5' else 10
        needle = 'stock_factors = vt[:k,:].T'
        text = replace_once(text, needle, needle + f'\n    manager_factors[:,{rank}:] = 0.0\n    stock_factors[:,{rank}:] = 0.0')
    if name in ('center25', 'center50'):
        strength = 0.25 if name == 'center25' else 0.50
        needle = 'predicted=cross @ np.linalg.solve(kernel+ridge*np.eye(len(idx)),targets)'
        text = replace_once(text, needle, needle + f'\n    predicted -= {strength} * targets.mean(axis=0)')
    if name == 'cold_manager_fallback':
        needle = '    return M,S,H\n\nif __name__'
        replacement = """    degree=H[:,eligible].sum(axis=1)
    ipo=np.array([c['status']=='ipo_2025H2' for c in companies]) & eligible
    prior=-np.log1p(degree)+alpha*np.log1p(H[:,ipo].sum(axis=1))
    prior=(prior-prior.mean())/max(prior.std(),1e-12)
    for i in range(len(M)):
        held=np.where((H[i]>0)&eligible)[0]
        if len(held) and np.linalg.norm(M[i,1:])<1e-10:
            factor=S[held,1:].sum(axis=0); norm=np.linalg.norm(factor)
            if norm>1e-12:
                M[i]=np.r_[0.4*prior[i],factor/norm]; M[i]/=np.linalg.norm(M[i])
    return M,S,H

if __name__"""
        text = replace_once(text, needle, replacement)
    module = types.ModuleType('_date_variant_' + name)
    module.__file__ = str(Path(__file__).resolve().parent / 'make_vectors.py')
    exec(compile(text, module.__file__, 'exec'), module.__dict__)
    return module


def median_2026_rank_correlation(engine):
    # This is a final-vector diagnostic, not a historical test or outcome score.
    M, S, _ = engine.build(engine.CUTOFF, val.companies, val.managers, val.filings, val.holdings)
    idx = [j for j, c in enumerate(val.companies) if c['status'] == 'ipo_2026']
    scores = val.cosine_scores(M, S[idx])
    ranks = np.argsort(np.argsort(scores, axis=0, kind='stable'), axis=0, kind='stable')
    corr = np.corrcoef(ranks.T)
    return float(np.median(corr[np.triu_indices(len(idx), 1)]))


def main():
    baseline = None
    for name in NAMES:
        print('Testing', name, flush=True)
        engine = make_variant(name)
        x = val.metrics('filing_model', engine=engine)
        r = rolling.rolling(engine)
        correlation = median_2026_rank_correlation(engine)
        print(f"  cohort={np.mean(x['ipo']):.4f} matching={np.mean(x['pairs']):.4f} "
              f"new={np.mean(x['new']):.4f} rolling={np.mean([t[3] for t in r]):.4f} "
              f"2026-rank-correlation={correlation:.4f}", flush=True)
        if baseline is None:
            baseline = (dict(x['details']), {t[0]: t[3] for t in r})
        else:
            differences = [value - baseline[0][stock] for stock, value in x['details']]
            roll_changes = [t[3] - baseline[1][t[0]] for t in r]
            late = [t[3] - baseline[1][t[0]] for t in r if t[2] >= '2025-11-15']
            print(f"  cohort wins={sum(d > 1e-12 for d in differences)}/{len(differences)} "
                  f"rolling wins={sum(d > 1e-12 for d in roll_changes)}/{len(roll_changes)} "
                  f"late rolling change={np.mean(late):+.4f} (n={len(late)})", flush=True)
        del engine
        gc.collect()
    print('These are in-sample comparisons; pairs share observations and settings were explored after seeing results.')


if __name__ == '__main__':
    main()
