import argparse
from core import paths, read_rows

p=argparse.ArgumentParser(); p.add_argument('--data',required=True); a=p.parse_args()
for f in sum(paths(a.data), []):
    n=forced=0; low=float('inf'); high=-low
    for r in read_rows(f):
        v=list(r['raw_scores'].values()); n+=1; forced+=len(v)==1
        low=min(low,min(v)); high=max(high,max(v))
    print(f'{f}: {n} rows, {forced} forced moves, reward range [{low}, {high}]')
