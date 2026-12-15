"""Score cached estimates (run_bench.py) against dataset annotations with mir_eval.

Writes bench/results.json (per-dataset summaries + per-file scores) and bench/results.md (tables).
Every comparison is paired: only files where all systems produced output are scored.
Mean with 95% bootstrap CI (10,000 resamples over files, seed 0); paired difference vs librosa with bootstrap CI,
Wilcoxon signed-rank p (continuous scores) or exact McNemar p (binary tempo accuracy).

usage: python score_bench.py <datasets_root>
"""
import json, sys
from pathlib import Path

import mir_eval
import numpy as np
from scipy import stats

from bench_data import LOADERS

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'
RNG = np.random.default_rng(0)
B = 10000


def boot_ci(x):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b, binary=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    mean, lo, hi = boot_ci(a - b)
    if binary:
        n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    else:
        d = a - b
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {'diff': mean, 'ci': [lo, hi], 'p': float(p), 'median_diff': float(np.median(a - b)),
            'better': int((a > b).sum()), 'worse': int((a < b).sum())}


def tempo_acc(est, ref):
    a1 = abs(est - ref) <= 0.04 * ref
    a2 = any(abs(est - f * ref) <= 0.04 * f * ref for f in (1, 2, 3, 0.5, 1 / 3))
    return float(a1), float(a2)


def beat_scores(ref, est):
    s = mir_eval.beat.evaluate(np.asarray(ref, float), np.asarray(est, float))
    return {'F': s['F-measure'], 'CMLt': s['Correct Metric Level Total'], 'AMLt': s['Any Metric Level Total']}


def systems_for(task, c):
    p, l = c['psym'], c['librosa']
    if task == 'beats':
        return {'psym_live': p['live']['beats'], 'psym_offline': p['offline']['beats'], 'librosa': l['beats']}
    if task == 'tempo':
        return {'psym_live': p['live']['bpm_median_second_half'], 'psym_offline': p['offline']['bpm'], 'librosa': l['bpm']}
    if task == 'onsets':
        return {'psym_live': p['live']['onsets'], 'librosa': l['onsets']}
    if task == 'key':
        return {'psym_live_majority': p['live']['key_majority_name'], 'psym_live_last': p['live']['key_last_name'],
                'librosa_chroma_kk': l['key_name']}


def score_file(task, ref, est):
    if task == 'beats':
        return beat_scores(ref, est)
    if task == 'tempo':
        a1, a2 = tempo_acc(float(est), float(ref))
        return {'Acc1': a1, 'Acc2': a2}
    if task == 'onsets':
        f, p, r = mir_eval.onset.f_measure(np.asarray(ref, float), np.asarray(est, float), window=0.05)
        return {'F': f, 'P': p, 'R': r}
    if task == 'key':
        w = mir_eval.key.weighted_score(ref, est)
        return {'weighted': w, 'correct': float(w == 1.0)}  # enharmonic-safe (Db == C#)


def main():
    root = Path(sys.argv[1])
    out, md = {}, []
    for ds, loader in LOADERS.items():
        items = loader(root)
        cached = {it['id']: CACHE / ds / f"{it['id']}.json" for it in items}
        have = [it for it in items if cached[it['id']].exists()]
        if not have:
            continue
        for task in [t for t in ('beats', 'tempo', 'onsets', 'key') if t in have[0]['ref']]:
            per = {}  # system -> metric -> list
            ids = []
            for it in have:
                ref = it['ref'][task]
                if ref is None:
                    continue
                c = json.loads(cached[it['id']].read_text())
                ids.append(it['id'])
                for sysname, est in systems_for(task, c).items():
                    for m, v in score_file(task, ref, est).items():
                        per.setdefault(sysname, {}).setdefault(m, []).append(v)
            base = 'librosa_chroma_kk' if task == 'key' else 'librosa'
            summ = {}
            for sysname, ms in per.items():
                summ[sysname] = {}
                for m, v in ms.items():
                    mean, lo, hi = boot_ci(v)
                    e = {'mean': mean, 'ci': [lo, hi]}
                    if sysname != base:
                        e['vs_librosa'] = paired(v, per[base][m], binary=task == 'tempo')
                    summ[sysname][m] = e
            out[f'{ds}/{task}'] = {'n_files': len(ids), 'n_listed': len(items), 'summary': summ,
                                   'per_file': {'ids': ids, **{s: ms for s, ms in per.items()}}}
            md.append(f'\n#### {ds} / {task} (N = {len(ids)} of {len(items)} files)\n')
            metrics = list(next(iter(per.values())))
            md.append('| system | ' + ' | '.join(metrics) + ' |')
            md.append('|---|' + '---|' * len(metrics))
            for sysname in per:
                cells = []
                for m in metrics:
                    e = summ[sysname][m]
                    s = f"{e['mean']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]"
                    if 'vs_librosa' in e:
                        d = e['vs_librosa']
                        s += (f"; Δ {d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}], p={d['p']:.2g}, "
                              f"better/worse on {d['better']}/{d['worse']} files")
                    cells.append(s)
                md.append(f'| {sysname} | ' + ' | '.join(cells) + ' |')
    (HERE / 'results.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    (HERE / 'results.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
