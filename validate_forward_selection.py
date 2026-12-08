"""Exploratory chronological selection using only earlier public 2025 outcomes.

This checks a selection procedure, not the exact submitted alpha=1.5 model.
The candidate grid was documented after development on the same data, so this
is not an independent estimate. No files are written.
"""
import datetime as dt
from itertools import combinations
import numpy as np
import make_vectors as mv
import validate_model as val

FIT_DATE = '2025-07-01'
SELECTION_DATE = '2025-11-15'
TRAIN_QUARTER = '2025-09-30'
PRIOR_WEIGHTS = (0.2, 0.4, 0.8)


def rescale_prior(M, weight):
    # Generator uses 0.4 before normalization; rescaling d1 and then
    # renormalizing is equivalent to changing that weight before normalization.
    result = M.copy()
    result[:, 0] *= weight / 0.4
    return result / np.linalg.norm(result, axis=1, keepdims=True)


def known_q3_outcomes(filings, holdings):
    filed = np.zeros(len(val.managers), dtype=bool)
    held = np.zeros((len(val.managers), len(val.companies)), dtype=bool)
    for row in filings:
        if row['quarter_end'] == TRAIN_QUARTER and row['filing_date'] <= SELECTION_DATE:
            filed[val.manager_index[row['manager_id']]] = True
    for row in holdings:
        if row['quarter_end'] == TRAIN_QUARTER and row['filing_date'] <= SELECTION_DATE:
            held[val.manager_index[row['manager_id']], val.stock_index[row['stock_id']]] = True
    return filed, held


def selection_metrics(weight, filings, holdings):
    dated, _ = val.dated_companies(FIT_DATE)
    # Before any 2025 IPO holdings are reported, the IPO-history coefficient
    # cannot be learned from this period. The exercise fixes alpha at zero.
    fit_filings = [row for row in filings if row['filing_date'] <= FIT_DATE]
    fit_holdings = [row for row in holdings if row['filing_date'] <= FIT_DATE]
    M, S, _ = mv.build(FIT_DATE, dated, val.managers, fit_filings, fit_holdings, alpha=0)
    score = val.cosine_scores(rescale_prior(M, weight), S)
    filed, held = known_q3_outcomes(filings, holdings)
    stocks = [j for j, c in enumerate(dated) if c['status'] == 'ipo_2025H2'
              and FIT_DATE <= c['listing_date'] <= TRAIN_QUARTER
              and held[filed, j].sum() >= 3]
    ipo = [val.auc(score[filed, j], held[filed, j]) for j in stocks]
    pairs = []
    for a, b in combinations(stocks, 2):
        left = np.where(filed & held[:, a] & ~held[:, b])[0]
        right = np.where(filed & held[:, b] & ~held[:, a])[0]
        if not len(left) or not len(right):
            continue
        delta = (score[left, a] - score[left, b])[:, None] + (score[right, b] - score[right, a])[None, :]
        pairs.append(float(((delta > 0) + 0.5 * (delta == 0)).mean()))
    return float(np.mean(ipo)), float(np.mean(pairs)), len(stocks), int(filed.sum())


def select_weight(filings, holdings):
    """Select using only reports public at the selection date."""
    public_filings = [row for row in filings if row['filing_date'] <= SELECTION_DATE]
    public_holdings = [row for row in holdings if row['filing_date'] <= SELECTION_DATE]
    candidates = []
    for weight in PRIOR_WEIGHTS:
        ipo, matching, count, n_filed = selection_metrics(weight, public_filings, public_holdings)
        candidates.append((0.5 * (ipo + matching), weight, ipo, matching, count, n_filed))
    # The composite is specified in the script. Ties choose the smaller weight.
    return sorted(candidates, key=lambda x: (-x[0], x[1]))[0]


def main():
    selected = select_weight(val.filings, val.holdings)
    # Remove every report and holding that was not yet public. The complete
    # selection result must be identical: later outcomes cannot influence it.
    early_filings = [row for row in val.filings if row['filing_date'] <= SELECTION_DATE]
    early_holdings = [row for row in val.holdings if row['filing_date'] <= SELECTION_DATE]
    assert selected == select_weight(early_filings, early_holdings), 'Future reports affected selection'
    print('Future-report removal invariance: PASS')
    print(f'Selection: {selected[4]} Q3 IPOs, {selected[5]} investors filed by {SELECTION_DATE}; '
          f'weight={selected[1]}, alpha=0; IPO={selected[2]:.4f}, matching={selected[3]:.4f}')

    # Q4 outcomes are held out from selection and used only for final scoring.
    filed, held = val.outcomes('2025-12-31')
    late = []
    for j, company in enumerate(val.companies):
        if company['status'] != 'ipo_2025H2' or company['listing_date'] <= SELECTION_DATE:
            continue
        if held[filed, j].sum() < 3:
            continue
        cutoff = (dt.date.fromisoformat(company['listing_date']) - dt.timedelta(days=1)).isoformat()
        dated, _ = val.dated_companies(cutoff)
        M, S, _ = mv.build(cutoff, dated, val.managers, val.filings, val.holdings, alpha=0)
        score = val.cosine_scores(rescale_prior(M, selected[1]), S)
        result = val.auc(score[filed, j], held[filed, j])
        late.append(result)
        print(f"  {company['ticker']}: as-of={cutoff}, IPO AUC={result:.4f}")
    print(f'Later IPOs: n={len(late)}, mean IPO AUC={np.mean(late):.6f}')
    print('Caution: four IPOs, alpha differs from the submitted model, and the candidate grid was documented after development; this is not an independent 2026 estimate.')


if __name__ == '__main__':
    main()
