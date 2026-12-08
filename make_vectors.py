#!/usr/bin/env python3
"""Rebuild the assignment's vectors from supplied CSVs and external.parquet.

Run from a directory containing data/: python make_vectors.py
Requires numpy and pyarrow. No network access, pretrained models, or random draws.
"""
import csv
import math
import os
import re
from collections import Counter
from datetime import date
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CUTOFF = '2026-03-02'


def read_csv(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def words(name):
    return re.findall(r'[a-z0-9]+', name.lower())


def features(name):
    tokens = [t for t in words(name) if t not in {'inc','corporation','corp','co','ltd','limited','plc','llc','holdings','holding','group','the','and','nv','sa'}]
    out = Counter()
    for t in tokens:
        out['w:' + t] += 1
        if len(t) >= 4:
            for i in range(len(t)-2):
                out['c:' + t[i:i+3]] += 0.3
    return out


def cosine_kernel(train_names, query_names):
    # Vocabulary and weights are fitted only on training companies.
    docs = [features(x) for x in train_names]
    df = Counter(k for d in docs for k in d)
    vocabulary = sorted(k for k, n in df.items() if n >= 2)
    if not vocabulary:
        return np.zeros((len(query_names), len(train_names))), np.eye(len(train_names))
    vocab = {k:i for i,k in enumerate(vocabulary)}
    idf = np.array([math.log((1 + len(docs)) / (1 + df[k])) + 1 for k in vocabulary])
    def encode(names):
        a = np.zeros((len(names), len(vocabulary)))
        for i, name in enumerate(names):
            for k,v in features(name).items():
                if k in vocab:
                    a[i, vocab[k]] = v
        a *= idf
        norm = np.linalg.norm(a, axis=1, keepdims=True)
        return a / np.maximum(norm, 1e-12)
    train = encode(train_names)
    query = encode(query_names)
    return query @ train.T, train @ train.T


def data_asof(cutoff, companies, managers, filings, holdings):
    mids = {r['manager_id']:i for i,r in enumerate(managers)}
    sids = {r['stock_id']:j for j,r in enumerate(companies)}
    latest = {}
    for r in filings:
        if r['filing_date'] <= cutoff and r['manager_id'] in mids:
            m = r['manager_id']
            if m not in latest or r['quarter_end'] > latest[m]:
                latest[m] = r['quarter_end']
    mat = np.zeros((len(managers),len(companies)))
    for r in holdings:
        if r['filing_date'] <= cutoff and latest.get(r['manager_id']) == r['quarter_end']:
            mat[mids[r['manager_id']],sids[r['stock_id']]] = 1.0
    return mat


def build(cutoff, companies, managers, filings, holdings, alpha=1.5, ridge=2.0):
    mat = data_asof(cutoff, companies, managers, filings, holdings)
    eligible = np.array([r['status'] == 'established' or (r['listing_date'] and r['listing_date'] <= cutoff) for r in companies], dtype=bool)
    active = eligible & (mat.sum(axis=0) >= 2)
    train_idx = np.where(active)[0]
    # Binary holdings SVD. Never use future filings or post-IPO holdings for
    # a target whose listing is later than the as-of date.
    u,s,vt = np.linalg.svd(mat[:,train_idx], full_matrices=False)
    k = min(15, len(s))
    manager_factors = u[:,:k] * s[:k]
    stock_factors = vt[:k,:].T
    # Resolve SVD sign ambiguity deterministically.
    for j in range(k):
        if stock_factors[np.argmax(np.abs(stock_factors[:,j])),j] < 0:
            stock_factors[:,j] *= -1
            manager_factors[:,j] *= -1
    # Company name similarity maps an unseen listing into the same latent space.
    names = [companies[i]['company_name'] for i in train_idx]
    cross, kernel = cosine_kernel(names, [c['company_name'] for c in companies])
    pred = cross @ np.linalg.solve(kernel + ridge*np.eye(len(train_idx)), stock_factors)
    pred[train_idx] = stock_factors
    # Conservative shrinkage makes thin name matches less dominant.
    pred /= np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
    manager_factors /= np.maximum(np.linalg.norm(manager_factors, axis=1, keepdims=True), 1e-12)
    # Shared IPO participation prior: earlier IPO ownership and a smaller established-stock footprint.
    degree = mat[:,eligible].sum(axis=1)
    ipo = np.array([c['status'] == 'ipo_2025H2' for c in companies]) & eligible
    ipo_degree = mat[:,ipo].sum(axis=1)
    propensity = -np.log1p(degree) + alpha * np.log1p(ipo_degree)
    propensity = (propensity - propensity.mean()) / max(propensity.std(), 1e-12)
    # d1 encodes an investor participation prior. Stock normalization makes
    # every score a valid cosine and preserves this prior across IPOs.
    M = np.column_stack((0.4 * propensity, manager_factors))
    S = np.column_stack((np.ones(len(companies)), pred))
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True),1e-12)
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True),1e-12)
    # A zero-activity manager or a name with no overlapping features must still
    # have a well-defined vector.
    M[np.linalg.norm(M, axis=1) == 0,0] = 1.0
    return M,S,mat


def write_vectors(path, key, rows, ids):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow([key] + [f'd{i}' for i in range(1,17)])
        for identity, row in zip(ids, rows):
            w.writerow([identity] + [format(float(x),'.12g') for x in row])


def main():
    companies, managers, filings, holdings = (read_csv(f) for f in ('companies.csv','manager_info.csv','filings.csv','holdings.csv'))
    M,S,_ = build(CUTOFF,companies,managers,filings,holdings)
    write_vectors(ROOT/'stocks.csv','stock_id',S,[x['stock_id'] for x in companies])
    write_vectors(ROOT/'managers.csv','manager_id',M,[x['manager_id'] for x in managers])
    print(f'Wrote {len(S)} stocks and {len(M)} managers.')



# Dated SEC filing text is the sole external data input.
_DOC_ROWS = None
_TOKEN_CACHE = {}
STOP = set("a an and are as at be been by can for from has have in into is it its may more most of on or our that the their they this to was we were which will with would company companies inc corp corporation limited ltd securities stock shares form filing pursuant under section act including include included information risks risk financial results operations statements related annual report december year years use such any all also not than other these each over two new could should public common offering registration prospectus consolidated based business group management approximately following after prior during between certain without under about you your us its their any those future forward looking time factors products services customers market markets industry industries sales total net income assets revenue revenues liabilities cash see table contents page pages data item website available otherwise including includes provide provided using used based including result results operations fiscal quarter quarterly september june march december generally various many well through across behalf affiliates terms described contained required principal proposed accordance different order subject regulatory regulations matters might".split())

def sec_rows():
    global _DOC_ROWS
    if _DOC_ROWS is None:
        import pyarrow.parquet as pq
        _DOC_ROWS = pq.read_table(ROOT / 'external.parquet').to_pylist()
    return _DOC_ROWS

def get_docs(cutoff, companies):
    byid = {}
    for r in sec_rows():
        byid.setdefault(r['stock_id'], []).append(r)
    output=[]
    for c in companies:
        # 2026 issuers are allowed information published before their own IPO.
        last = cutoff
        if cutoff == CUTOFF and c['status'] == 'ipo_2026':
            from datetime import timedelta
            last = (date.fromisoformat(c['listing_date']) - timedelta(days=1)).isoformat()
        eligible=[r for r in byid.get(c['stock_id'],[]) if r['date'] <= last]
        output.append(max(eligible,key=lambda r:(r['date'],r['accession'])) if eligible else None)
    return output

def doc_tokens(r):
    if r is None: return Counter()
    key=r['accession']
    if key not in _TOKEN_CACHE:
        tokens=re.findall(r'[a-z]{3,}',r['text'].lower())
        _TOKEN_CACHE[key]=Counter(w for w in tokens if w not in STOP and len(w)<=24)
    return _TOKEN_CACHE[key]

def document_kernel(train_docs, all_docs):
    train=[doc_tokens(r) for r in train_docs]
    df=Counter(w for d in train for w in d)
    # The vocabulary and IDF come from training filings available at cutoff.
    vocab=sorted(w for w,n in df.items() if n>=2 and n<=len(train)*.8)
    if not vocab: return np.zeros((len(all_docs),len(train_docs))), np.zeros((len(train_docs),len(train_docs)))
    vocab=sorted(vocab,key=lambda w:(-df[w],w))[:15000]
    index={w:j for j,w in enumerate(vocab)}
    weights=np.array([math.log((1+len(train))/(1+df[w]))+1 for w in vocab],dtype=np.float32)
    def encode(docs):
        a=np.zeros((len(docs),len(vocab)),dtype=np.float32)
        for i,r in enumerate(docs):
            for w,count in doc_tokens(r).items():
                j=index.get(w)
                if j is not None: a[i,j]=math.log1p(count)
        a*=weights
        a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
        return a
    x=encode(train_docs); q=encode(all_docs)
    return (q@x.T).astype(float),(x@x.T).astype(float)

base_build = build
def build(cutoff, companies, managers, filings, holdings, alpha=1.5, ridge=2.0, doc_weight=.75):
    M,S,H=base_build(cutoff,companies,managers,filings,holdings,alpha,ridge)
    eligible=np.array([r['status']=='established' or (r['listing_date'] and r['listing_date']<=cutoff) for r in companies],dtype=bool)
    active=eligible & (H.sum(axis=0)>=2)
    idx=np.where(active)[0]
    docs=get_docs(cutoff,companies)
    dc,dk=document_kernel([docs[i] for i in idx],docs)
    nc,nk=cosine_kernel([companies[i]['company_name'] for i in idx],[c['company_name'] for c in companies])
    cross=doc_weight*dc+(1-doc_weight)*nc
    kernel=doc_weight*dk+(1-doc_weight)*nk
    targets=S[idx,1:].copy()
    targets/=np.maximum(np.linalg.norm(targets,axis=1,keepdims=True),1e-12)
    predicted=cross @ np.linalg.solve(kernel+ridge*np.eye(len(idx)),targets)
    predicted/=np.maximum(np.linalg.norm(predicted,axis=1,keepdims=True),1e-12)
    cold=np.where(~active)[0]
    S[cold,0]=1.0
    S[cold,1:]=predicted[cold]
    S[cold]/=np.maximum(np.linalg.norm(S[cold],axis=1,keepdims=True),1e-12)
    return M,S,H

if __name__ == '__main__':
    main()
