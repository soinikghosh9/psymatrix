"""Fixed, seeded, stratified 30% dev / 70% test split per dataset, written to bench/splits/<dataset>.json.

Made once, before any v2 tuning. Tune on dev only; score test only for final before/after comparisons.
Strata: Ballroom style folder, GTZAN genre, GiantSteps+ reference mode (major/minor/unusable), Leveau none.

usage: python make_splits.py <datasets_root>
"""
import json, sys
from pathlib import Path

import numpy as np

from bench_data import LOADERS

SEED = 20261215
DEV_FRAC = 0.3
OUT = Path(__file__).resolve().parent / 'splits'


def stratum(ds, it):
    if ds == 'ballroom':
        return Path(it['audio']).parent.name
    if ds == 'gtzan':
        return it['id'].split('.')[0]
    if ds == 'giantsteps_key':
        k = it['ref']['key']
        return k.split()[1] if k else 'none'
    return 'all'


def main():
    root = Path(sys.argv[1])
    OUT.mkdir(exist_ok=True)
    for ds in ('ballroom', 'gtzan', 'giantsteps_key', 'leveau'):
        items = LOADERS[ds](root)
        rng = np.random.default_rng([SEED, sum(map(ord, ds))])
        groups = {}
        for it in items:
            groups.setdefault(stratum(ds, it), []).append(it['id'])
        dev, test = [], []
        for s in sorted(groups):
            ids = sorted(groups[s])
            rng.shuffle(ids)
            k = int(round(DEV_FRAC * len(ids)))
            dev += ids[:k]
            test += ids[k:]
        (OUT / f'{ds}.json').write_text(json.dumps(
            {'seed': SEED, 'dev_frac': DEV_FRAC, 'strata': {s: len(v) for s, v in sorted(groups.items())},
             'dev': sorted(dev), 'test': sorted(test)}, indent=0))
        print(ds, len(dev), 'dev', len(test), 'test')


if __name__ == '__main__':
    main()
