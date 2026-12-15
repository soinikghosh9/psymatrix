"""Offline tempo + beat prototyping on the Ballroom and GTZAN DEV splits (features from dev_run.py --dump).

Re-implements structure.ts (global tempo by onset autocorrelation + Ellis DP) in numpy/numba on the dumped
per-hop live features, then tries variants. Never run on test ids.
usage: python rhythm_proto.py <datasets_root>
"""
import json, sys
from pathlib import Path

import mir_eval
import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_data import LOADERS  # noqa: E402

B = Path(__file__).resolve().parents[1]
FR = 48000 / 512
ACMUL = 2
MIXW = 1.0
COL = dict(time=0, lufs=1, level=2, flux=3, kick=4, snare=5, hat=6, env=7)


def load(root):
    data = {}
    for ds in ('ballroom', 'gtzan'):
        dev = set(json.loads((B / 'splits' / f'{ds}.json').read_text())['dev'])
        for it in LOADERS[ds](root):
            if it['id'] in dev:
                f = np.fromfile(B / 'cache' / 'feat' / ds / f"{it['id']}.f32", np.float32).reshape(-1, 20)
                c = json.loads((B / 'cache' / 'v2' / 'base' / ds / f"{it['id']}.json").read_text())['psym']
                data[(ds, it['id'])] = dict(f=f, ref=it['ref'], base=c['offline'], live_beats=c['live']['beats'],
                                            genre=Path(it['audio']).parent.name if ds == 'ballroom' else it['id'].split('.')[0])
    return data


def tempo_acf(o, lag_min, lag_max, prior_bpm=120.0, prior_oct=0.9, harm=0.0, pr=None):
    oc = o - o.mean()
    n = len(oc)
    ac = np.array([oc[L:] @ oc[:n - L] / (n - L) for L in range(lag_max * ACMUL + 2)])
    best, bv = lag_min, -np.inf
    for L in range(lag_min, lag_max + 1):
        z = np.log2(60 * FR / L / prior_bpm) / prior_oct
        s = ac[L] + harm * (ac[2 * L] + 0.5 * ac[3 * L] if 3 * L < len(ac) else 0)
        v = s * np.exp(-0.5 * z * z)
        if v > bv:
            bv, best = v, L
    return best, ac


@numba.njit(cache=True)
def dp(onset, period, tight):
    n = len(onset)
    score = np.zeros(n)
    back = -np.ones(n, np.int64)
    for t in range(n):
        best, arg = 0.0, -1
        lo, hi = max(0, t - 2 * period), t - int(round(period / 2))
        for tau in range(lo, hi + 1):
            r = np.log((t - tau) / period)
            v = score[tau] - tight * r * r
            if v > best or arg < 0:
                best, arg = v, tau
        score[t] = onset[t] + (best if arg >= 0 else 0.0)
        back[t] = arg
    end = n - 1
    t = n - 1
    while t > n - 1 - period and t > 0:
        if score[t] > score[end]:
            end = t
        t -= 1
    out = []
    t = end
    while t >= 0:
        out.append(t)
        if back[t] < 0:
            break
        t = back[t]
    return np.array(out[::-1])


def track(f, onset_kind='env', tight=100.0, prior_bpm=120.0, prior_oct=0.9, bpm_lo=55, bpm_hi=200, harm=0.0,
          smooth=0, dp_onset=None):
    o = onset_of(f, onset_kind)
    lag_min, lag_max = int(np.floor(FR * 60 / bpm_hi)), int(np.ceil(FR * 60 / bpm_lo))
    period, _ = tempo_acf(o, lag_min, lag_max, prior_bpm, prior_oct, harm)
    od = onset_of(f, dp_onset) if dp_onset else o
    if smooth:
        w = np.exp(-0.5 * (np.arange(-period, period + 1) * 32 / period) ** 2)
        od = np.convolve(od, w, 'same')
    norm = max(1e-6, np.sqrt((od ** 2).mean()))
    bi = dp(od / norm, period, tight)
    loud = f[:, COL['lufs']] > -50
    while len(bi) and not loud[bi[0]]:
        bi = bi[1:]
    while len(bi) and not loud[bi[-1]]:
        bi = bi[:-1]
    return 60 * FR / period, f[bi, 0]


def onset_of(f, kind):
    if kind == 'env':
        return f[:, COL['env']].astype(np.float64)
    if kind == 'flux':
        return f[:, COL['flux']].astype(np.float64)
    if kind == 'flux_hp':  # flux minus a 1 s moving mean, half-wave (like env, but broadband)
        x = f[:, COL['flux']].astype(np.float64)
        m = np.convolve(x, np.ones(94) / 94, 'same')
        return np.maximum(0, x - m)
    if kind == 'mix':  # env plus broadband share
        x = f[:, COL['flux']].astype(np.float64)
        m = np.convolve(x, np.ones(94) / 94, 'same')
        return f[:, COL['env']] / (f[:, COL['env']].std() + 1e-9) + MIXW * np.maximum(0, x - m) / (x.std() + 1e-9)
    if kind in ('mixmid', 'mixlm'):  # env plus mid-band (or low+mid) flux above its 1 s mean: no hat band
        x = f[:, COL['snare']].astype(np.float64)
        if kind == 'mixlm':
            x = x + 0.5 * f[:, COL['kick']]
        m = np.convolve(x, np.ones(94) / 94, 'same')
        return f[:, COL['env']] / (f[:, COL['env']].std() + 1e-9) + np.maximum(0, x - m) / (x.std() + 1e-9)
    raise ValueError(kind)


def evaluate(data, **kw):
    rows = {}
    for k, d in data.items():
        bpm, beats = track(d['f'], **kw)
        ref = d['ref']
        s = mir_eval.beat.evaluate(np.asarray(ref['beats']), np.asarray(beats))
        a1 = abs(bpm - ref['tempo']) <= 0.04 * ref['tempo']
        rows[k] = (s['F-measure'], s['Correct Metric Level Total'], s['Any Metric Level Total'], float(a1), bpm)
    return rows


def summary(rows, data):
    out = []
    for ds in ('ballroom', 'gtzan'):
        r = np.array([v[:4] for k, v in rows.items() if k[0] == ds])
        out.append(f'{ds[:4]} F {r[:, 0].mean():.3f} CMLt {r[:, 1].mean():.3f} AMLt {r[:, 2].mean():.3f} Acc1 {r[:, 3].mean():.3f}')
    return ' | '.join(out)


if __name__ == '__main__':
    data = load(Path(sys.argv[1]))
    print(len(data), 'dev files')
    # check the replica against the cached TS output
    rows = evaluate(data)
    dbpm = np.array([abs(rows[k][4] - d['base']['bpm']) for k, d in data.items()])
    print('replica bpm match', (dbpm < 0.01).mean())
    base = {}
    for k, d in data.items():
        s = mir_eval.beat.evaluate(np.asarray(d['ref']['beats']), np.asarray(d['base']['beats']))
        a1 = abs(d['base']['bpm'] - d['ref']['tempo']) <= 0.04 * d['ref']['tempo']
        base[k] = (s['F-measure'], s['Correct Metric Level Total'], s['Any Metric Level Total'], float(a1), d['base']['bpm'])
    print('TS base   ', summary(base, data))
    print('replica   ', summary(rows, data))
    import itertools
    for name, kw in [
        ('flux', dict(onset_kind='flux')),
        ('flux_hp', dict(onset_kind='flux_hp')),
        ('mix', dict(onset_kind='mix')),
        ('env harm0.5', dict(harm=0.5)),
        ('env lo70', dict(bpm_lo=70)),
        ('env smooth', dict(smooth=1)),
        ('env dp=flux_hp', dict(dp_onset='flux_hp')),
        ('env dp=mix', dict(dp_onset='mix')),
        ('mix harm0.5', dict(onset_kind='mix', harm=0.5)),
    ]:
        print(f'{name:14s}', summary(evaluate(data, **kw), data), flush=True)
