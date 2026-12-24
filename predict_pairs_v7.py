#!/usr/bin/env python3
"""KEIRIN VALUE AI v7: rank 2-shatan and 2-shafuku candidates for men's 7-rider races.

Input: one row per rider, one race_id per race. Features must be pre-race data.
This tool only predicts/ranks; it does not place bets.
"""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

NUM = ['age','term','gear','race_score','win_rate_4m','top2_rate_4m',
       'top3_rate_4m','nige_4m','maku_4m','mark_num']
REQ = ['race_id','banum','player_class','running_style','mark'] + NUM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', default='predictions_v7.csv')
    ap.add_argument('--model', default=str(Path(__file__).with_name('models.joblib')))
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--min-score', type=float, default=0.0,
                    help='Minimum normalized pair score; filters candidates, not calibrated probability.')
    args = ap.parse_args()
    if args.top < 1 or args.top > 21:
        raise SystemExit('--top must be between 1 and 21')
    d = pd.read_csv(args.input, encoding='utf-8-sig', low_memory=False)
    missing = sorted(set(REQ) - set(d.columns))
    if missing:
        raise SystemExit('Missing columns: ' + ', '.join(missing))
    d = d[d.player_class.astype(str).ne('L1')].copy()
    for c in NUM + ['banum']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d['style_code'] = d.running_style.map({'逃':0,'両':1,'追':2}).fillna(3)
    d['class_code'] = d.player_class.map({'A3':0,'A2':1,'A1':2,'S2':3,'S1':4,'SS':5}).fillna(-1)
    d['mark_code'] = d.mark.map({'◎':0,'○':1,'▲':2,'△':3,'注':4,'×':5}).fillna(6)
    bundle = joblib.load(args.model)
    features = bundle['features']
    outputs = []
    skipped = []
    for rid, g in d.groupby('race_id', sort=False):
        if len(g) != 7 or g.banum.nunique() != 7 or g.banum.isna().any():
            skipped.append((rid, 'not exactly seven unique valid rider numbers'))
            continue
        if g[features].isna().all(axis=None):
            skipped.append((rid, 'all model features missing'))
            continue
        X = g[features].fillna(-999)
        p1 = bundle['win'].predict_proba(X)[:,1]
        p2 = bundle['second'].predict_proba(X)[:,1]
        nums = g.banum.astype(int).to_numpy()
        ordered = []
        for i in range(7):
            for j in range(7):
                if i != j:
                    ordered.append((int(nums[i]), int(nums[j]), float(p1[i]*p2[j])))
        total = sum(z[2] for z in ordered)
        if not np.isfinite(total) or total <= 0:
            skipped.append((rid, 'invalid model scores'))
            continue
        ordered = sorted([(a,b,s/total) for a,b,s in ordered],
                         key=lambda z: z[2], reverse=True)
        unordered = {}
        for a,b,s in ordered:
            key = tuple(sorted((a,b)))
            unordered[key] = unordered.get(key, 0.0) + s
        fuku = sorted([(a,b,s) for (a,b),s in unordered.items()],
                      key=lambda z:z[2], reverse=True)
        for bet_type, candidates in [('2車単', ordered), ('2車複', fuku)]:
            for rank, (a,b,score) in enumerate(candidates, 1):
                if rank > args.top:
                    break
                if score < args.min_score:
                    continue
                outputs.append({'race_id':rid,'bet_type':bet_type,'rank':rank,
                                'first':a,'second':b,'score':score,
                                'score_is_calibrated_probability':False})
    pd.DataFrame(outputs).to_csv(args.out, index=False, encoding='utf-8-sig')
    print(f'Wrote {len(outputs)} candidate rows to {args.out}')
    print(f'Skipped races: {len(skipped)}')
    if skipped:
        pd.DataFrame(skipped, columns=['race_id','reason']).to_csv(
            Path(args.out).with_name('skipped_races.csv'), index=False, encoding='utf-8-sig')

if __name__ == '__main__':
    main()
