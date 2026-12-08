"""Date-supported IPO proxy at the day before each historical listing."""
import datetime as dt
import numpy as np
import make_vectors as mv
import validate_model as val


def rolling(engine=mv):
    result = []
    for j, company in enumerate(val.companies):
        if company['status'] != 'ipo_2025H2':
            continue
        listed = dt.date.fromisoformat(company['listing_date'])
        quarter = '2025-09-30' if listed.month <= 9 else '2025-12-31'
        filed, held = val.outcomes(quarter)
        if held[filed, j].sum() < 3:
            continue
        cutoff = (listed - dt.timedelta(days=1)).isoformat()
        dated, supported = val.dated_companies(cutoff)
        M, S, _ = engine.build(cutoff, dated, val.managers, val.filings, val.holdings)
        N, T, _ = engine.base_build(cutoff, dated, val.managers, val.filings, val.holdings)
        result.append((company['stock_id'], company['ticker'], cutoff,
                       val.auc(val.cosine_scores(M, S)[filed, j], held[filed, j]),
                       val.auc(val.cosine_scores(N, T)[filed, j], held[filed, j]), supported[j]))
    return result


def main():
    result = rolling()
    for _, ticker, cutoff, filing, name, supported in result:
        print(f'{ticker}: as-of={cutoff} filing={filing:.4f} name-only={name:.4f} name-supported={supported}')
    print(f"Summary: IPOs={len(result)} filing={np.mean([r[3] for r in result]):.6f} "
          f"name-only={np.mean([r[4] for r in result]):.6f} "
          f"filing wins={sum(r[3] > r[4] for r in result)} "
          f"target-names-supported={sum(r[5] for r in result)}/{len(result)}")
    print('Name support is conservatively checked against each target and training company’s dated excerpt.')


if __name__ == '__main__':
    main()
