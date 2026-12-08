"""Dated historical development proxies; no tables or input files are modified.

For each simulated date, the SEC excerpts and 13F reports used by the model
must be dated no later than that date. Company-name features are retained only
when their ordered, model-used word tokens appear together in that company's
selected dated filing excerpt; all other names are blanked, including training
names. A missing match is not proof that a name was nonpublic. This is a
conservative sample-limited development comparison, not an official 2026 score.
Model settings were chosen after observing some evaluated outcomes, so these
are not independent or strictly time-safe tests of model selection.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np
import make_vectors as mv

companies, managers, filings, holdings = (mv.read_csv(f) for f in (
    'companies.csv', 'manager_info.csv', 'filings.csv', 'holdings.csv'))
manager_index = {x['manager_id']: i for i, x in enumerate(managers)}
stock_index = {x['stock_id']: i for i, x in enumerate(companies)}


@lru_cache(maxsize=None)
def _filing_words(stock_id, accession):
    row = next(r for r in mv.sec_rows() if r['stock_id'] == stock_id and r['accession'] == accession)
    return ' ' + ' '.join(mv.words(row['text'])) + ' '


@lru_cache(maxsize=None)
def _snapshot(cutoff):
    # The generator's special pre-IPO exception is for the final 2026 model;
    # this helper is only for strictly historical 2025 simulations.
    assert cutoff < '2026-01-01', 'Historical helper requires a 2025 cutoff'
    docs = mv.get_docs(cutoff, companies)
    assert all(d is None or d['date'] <= cutoff for d in docs), 'Future SEC filing'
    supported, checked = [], []
    for company, doc in zip(companies, docs):
        features = mv.features(company['company_name'])
        included = {key[2:] for key in features if key.startswith('w:')}
        words = [word for word in mv.words(company['company_name']) if word in included]
        phrase = ' ' + ' '.join(words) + ' '
        is_supported = bool(doc and words and phrase in _filing_words(company['stock_id'], doc['accession']))
        checked.append(is_supported)
        supported.append(company['company_name'] if is_supported else '')
    return tuple(supported), tuple(checked)


def dated_companies(cutoff):
    """Return copies with unsupported name features removed; do not alter inputs."""
    supported, checked = _snapshot(cutoff)
    result = [dict(company, company_name=name) for company, name in zip(companies, supported)]
    return result, checked


def outcomes(quarter):
    filed = np.zeros(len(managers), dtype=bool)
    held = np.zeros((len(managers), len(companies)), dtype=bool)
    for row in filings:
        if row['quarter_end'] == quarter:
            filed[manager_index[row['manager_id']]] = True
    for row in holdings:
        if row['quarter_end'] == quarter:
            held[manager_index[row['manager_id']], stock_index[row['stock_id']]] = True
    return filed, held


def stored_unit_vectors(vectors):
    """Reproduce the generator's CSV precision, then the scorer's cosine normalization."""
    rounded = np.array([[float(format(value, '.12g')) for value in row] for row in vectors])
    return rounded / np.linalg.norm(rounded, axis=1, keepdims=True)


def cosine_scores(managers, stocks):
    return stored_unit_vectors(managers) @ stored_unit_vectors(stocks).T


def auc(scores, positive):
    difference = scores[positive, None] - scores[~positive][None, :]
    return float(((difference > 0) + 0.5 * (difference == 0)).mean())


COHORTS = [('2025-07-01', '2025-09-30', '2025-09-30'),
           ('2025-10-01', '2025-11-14', '2025-12-31'),
           ('2025-11-15', '2025-12-31', '2025-12-31')]


def metrics(model, engine=mv):
    if model not in ('filing_model', 'name_only', 'prior_only'):
        raise ValueError(f'Unknown model: {model}')
    ipo_aucs, pair_scores, new_scores = [], [], []
    target_supported = train_omitted = 0
    details = []
    for cutoff, last_listing, quarter in COHORTS:
        dated, supported = dated_companies(cutoff)
        build = engine.base_build if model == 'name_only' else engine.build
        M, S, H = build(cutoff, dated, managers, filings, holdings)
        score = np.broadcast_to(stored_unit_vectors(M)[:, 0, None], (len(M), len(S))) if model == 'prior_only' else cosine_scores(M, S)
        filed, y = outcomes(quarter)
        idx = [j for j, c in enumerate(dated) if c['status'] == 'ipo_2025H2'
               and cutoff <= c['listing_date'] <= last_listing and y[filed, j].sum() >= 3]
        eligible = np.array([c['status'] == 'established' or (c['listing_date'] and c['listing_date'] <= cutoff) for c in dated], dtype=bool)
        active = eligible & (H.sum(axis=0) >= 2)
        omitted = sum(active[j] and not supported[j] for j in range(len(dated)))
        train_omitted += omitted
        target_supported += sum(supported[j] for j in idx)
        values = [auc(score[filed, j], y[filed, j]) for j in idx]
        ipo_aucs.extend(values)
        details.extend((dated[j]['stock_id'], values[k]) for k, j in enumerate(idx))
        for a, b in combinations(idx, 2):
            left = np.where(filed & y[:, a] & ~y[:, b])[0]
            right = np.where(filed & y[:, b] & ~y[:, a])[0]
            if not len(left) or not len(right):
                continue
            delta = (score[left, a] - score[left, b])[:, None] + (score[right, b] - score[right, a])[None, :]
            pair_scores.append(float(((delta > 0) + 0.5 * (delta == 0)).mean()))

    # Existing-stock proxy uses June information to predict new December
    # holdings. It covers established stocks and does not remove corporate
    # actions, unlike the official 2026 test.
    dated, _ = dated_companies('2025-06-30')
    build = engine.base_build if model == 'name_only' else engine.build
    M, S, H = build('2025-06-30', dated, managers, filings, holdings)
    score = np.broadcast_to(stored_unit_vectors(M)[:, 0, None], (len(M), len(S))) if model == 'prior_only' else cosine_scores(M, S)
    filed, y = outcomes('2025-12-31')
    eligible = np.array([c['status'] == 'established' for c in dated])
    eligible &= (((~H.astype(bool)) & y & filed[:, None]).sum(axis=0) >= 3)
    indices = np.where(eligible)[0]
    order = indices[np.argsort(H[:, indices].sum(axis=0), kind='stable')]
    for i in np.where(filed)[0]:
        parts = []
        for group in np.array_split(order, 4):
            candidate = group[H[i, group] == 0]
            if len(candidate) >= 3 and y[i, candidate].any() and (~y[i, candidate]).any():
                parts.append(auc(score[i, candidate], y[i, candidate]))
        if parts:
            new_scores.append(float(np.mean(parts)))
    return {'ipo': ipo_aucs, 'pairs': pair_scores, 'new': new_scores,
            'supported_targets': target_supported, 'training_name_omissions': train_omitted,
            'details': details}


def main():
    print('Names without an ordered token-sequence match in a filing available at the decision date are blanked.')
    for name in ('filing_model', 'name_only', 'prior_only'):
        x = metrics(name)
        se = float(np.std(x['ipo'], ddof=1) / np.sqrt(len(x['ipo']))) if len(x['ipo']) > 1 else float('nan')
        print(f"{name}: IPO AUC={np.mean(x['ipo']):.6f} (n={len(x['ipo'])}, descriptive SE={se:.4f}); "
              f"matching={np.mean(x['pairs']):.4f} (pairs={len(x['pairs'])}); "
              f"new-holdings={np.mean(x['new']):.4f} (investors={len(x['new'])}); "
              f"target names supported={x['supported_targets']}/{len(x['ipo'])}; "
              f"training-name omissions across cohorts={x['training_name_omissions']}")
    print('No matching excerpt is not proof a name was nonpublic; earlier sources may exist.')


if __name__ == '__main__':
    main()
