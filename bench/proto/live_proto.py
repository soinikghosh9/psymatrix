"""Live (causal) tempo/beat tracker prototyping on the Ballroom + GTZAN DEV splits.

Replays extractor.ts updateTempo + phase loop on dumped per-hop features (dev_run.py --dump). Never run on test ids.
"""
import sys
from pathlib import Path

import mir_eval
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rhythm_proto import COL, FR, load  # noqa: E402

N_ENV = 512


def run(f, env_kind='be', phase_be=False, harm=0.0, pll=0.12, decay=0.08, switch=3, bpm_lo=60, tol=0.04):
    n_h = len(f)
    flux, kick, snare = f[:, COL['flux']], f[:, COL['kick']], f[:, COL['snare']]
    level = f[:, COL['level']]
    oenv = np.zeros(N_ENV)
    penv = np.zeros(N_ENV)
    o_idx, o_mean, f_mean = 0, 0.0, 0.0
    bpm, cand_bpm, cand_n, phase, target = 120.0, 120.0, 0, 0.0, -1.0
    dt = 1 / FR
    beats, bpms = [], np.zeros(n_h)
    lag_min, lag_max = int(np.floor(FR * 60 / 200)), int(np.ceil(FR * 60 / bpm_lo))
    nl = 3 * lag_max + 2 if harm else lag_max + 2
    for h in range(n_h):
        be = flux[h] * 0.15 + kick[h] * 1.5 + snare[h] * 0.8
        o_mean += dt * (be - o_mean)
        oe = max(0.0, be - o_mean)
        if env_kind == 'mix':
            f_mean += dt * (flux[h] - f_mean)
            oe = oe + 0.5 * max(0.0, flux[h] - f_mean)
        penv[o_idx % N_ENV] = max(0.0, be - o_mean)
        oenv[o_idx % N_ENV] = oe
        o_idx += 1
        if (h + 1) % 8 == 0:  # hopCount % 8 == 0 with hopCount starting at 1
            x = np.roll(oenv, -(o_idx % N_ENV))
            e0 = x @ x
            if e0 > 1e-9:
                ac = np.zeros(nl)
                for L in range(lag_min, min(nl, N_ENV - 1)):
                    ac[L] = x[L:] @ x[:N_ENV - L] / (N_ENV - L)
                ac_mean = ac[lag_min:lag_max + 1].mean()
                best, bv = lag_min, -np.inf
                for L in range(lag_min, lag_max + 1):
                    z = np.log2(60 * FR / L / 120) / 0.9
                    if harm:
                        s = ac[L] + harm * (ac[2 * L] + 0.5 * ac[3 * L])
                    else:
                        L2 = min(lag_max + 1, 2 * L)
                        s = ac[L] + 0.5 * ac[L2]
                    v = s * np.exp(-0.5 * z * z)
                    if v > bv:
                        bv, best = v, L
                lag = float(best)
                if lag_min < best < lag_max:
                    a, b, c = ac[best - 1], ac[best], ac[best + 1]
                    den = a - 2 * b + c
                    if den < 0:
                        lag = best + 0.5 * (a - c) / den
                cand = 60 * FR / lag
                if abs(cand - bpm) / bpm < tol:
                    bpm += 0.25 * (cand - bpm)
                    cand_n = 0
                elif abs(cand - cand_bpm) / cand_bpm < tol:
                    cand_n += 1
                    if cand_n >= switch:
                        bpm, cand_n = cand, 0
                else:
                    cand_bpm, cand_n = cand, 1
                if phase_be:
                    x = np.roll(penv, -(o_idx % N_ENV))
                P = 60 * FR / bpm
                Pi = int(round(P))
                bs, bo = -1.0, 0
                for off in range(Pi):
                    idx = N_ENV - 1 - off - np.round(np.arange(0, N_ENV / P + 1) * P).astype(int)
                    k = np.arange(len(idx))[idx >= 0]
                    s = (x[idx[idx >= 0]] * (1 - decay * k)).sum()
                    if s > bs:
                        bs, bo = s, off
                target = bo / P
        beat_len = FR * 60 / bpm
        phase += 1 / beat_len
        if target >= 0:
            e = target - phase
            e -= np.round(e)
            phase += pll * e
            target += 1 / beat_len
        if phase >= 1:
            phase -= np.floor(phase)
            if level[h] > 0.05:
                beats.append(f[h, 0])
        elif phase < 0:
            phase += 1
        bpms[h] = bpm
    return np.array(beats), bpms


def _one(args):
    k, d, kw = args
    b, bp = run(d['f'], **kw)
    s = mir_eval.beat.evaluate(np.asarray(d['ref']['beats']), b)
    t = d['f'][:, 0]
    late = np.median(bp[t >= t[-1] / 2])
    return k, (s['F-measure'], s['Correct Metric Level Total'], s['Any Metric Level Total'],
               float(abs(late - d['ref']['tempo']) <= 0.04 * d['ref']['tempo']))


def evaluate(data, keys, pool, **kw):
    return dict(pool.imap_unordered(_one, [(k, data[k], kw) for k in keys], chunksize=4))


def summ(r):
    s = []
    for ds in ('ballroom', 'gtzan'):
        a = np.array([v for k, v in r.items() if k[0] == ds])
        s.append(f'{ds[:4]} F {a[:, 0].mean():.3f} CMLt {a[:, 1].mean():.3f} AMLt {a[:, 2].mean():.3f} Acc1 {a[:, 3].mean():.3f}')
    return ' | '.join(s)


if __name__ == '__main__':
    import json
    from multiprocessing import Pool
    data = load(Path(sys.argv[1]))
    keys = sorted(data)
    variants = json.loads(sys.argv[2]) if len(sys.argv) > 2 else [{}]
    with Pool(13) as pool:
        for kw in variants:
            r = evaluate(data, keys, pool, **kw)
            print(kw, summ(r), flush=True)
            if not kw:  # replica check against the TS live beats
                base = {}
                for k in keys:
                    s = mir_eval.beat.evaluate(np.asarray(data[k]['ref']['beats']), np.asarray(data[k]['live_beats']))
                    base[k] = (s['F-measure'], s['Correct Metric Level Total'], s['Any Metric Level Total'], 0.0)
                print('TS live', summ(base), flush=True)
