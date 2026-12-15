"""Key prototyping on the GiantSteps+ DEV split only (features from dev_run.py --dump).

Compares file-level decisions and chroma front ends on the live 8192-pt FFT magnitudes. Prints mean MIREX
weighted score and exact rate per variant. Never run on test ids.
"""
import json, sys
from pathlib import Path

import mir_eval
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_data import giantsteps_key  # noqa: E402
from run_bench import KK_MAJ, KK_MIN, key_name  # noqa: E402

B = Path(__file__).resolve().parents[1]
FEAT = B / 'cache' / 'feat' / 'giantsteps_key'
SR, N = 48000, 8192
K_LO = int(np.ceil(55 * N / SR))
dev = set(json.loads((B / 'splits' / 'giantsteps_key.json').read_text())['dev'])
items = [it for it in giantsteps_key(Path(sys.argv[1])) if it['id'] in dev and it['ref']['key']]
print(len(items), 'dev tracks with a usable label')

PROF = {'kk': (KK_MAJ, KK_MIN),
        # Temperley (2005) Kostka-Payne profiles
        'temperley': (np.array([.748, .060, .488, .082, .670, .460, .096, .715, .104, .366, .057, .400]),
                      np.array([.712, .084, .474, .618, .049, .460, .105, .747, .404, .067, .133, .330]))}


def match(c, prof='kk'):
    maj, mnr = PROF[prof]
    c = (c - c.mean()) / (np.linalg.norm(c - c.mean()) + 1e-12)
    best, arg = -9, 0
    for k in range(24):
        p = np.roll(maj if k < 12 else mnr, k % 12)
        p = (p - p.mean()) / np.linalg.norm(p - p.mean())
        r = c @ p
        if r > best:
            best, arg = r, k
    return arg


def score(est):
    w = [mir_eval.key.weighted_score(it['ref']['key'], key_name(est[it['id']])) for it in items]
    return np.mean(w), np.mean(np.array(w) == 1)


freqs = (np.arange(K_LO, K_LO + 2000) * SR / N)
spec = {it['id']: np.load(FEAT / f"{it['id']}.spec.npy").astype(np.float32) for it in items}
hop = {it['id']: np.fromfile(FEAT / f"{it['id']}.f32", np.float32).reshape(-1, 20) for it in items}
base = {it['id']: json.loads((B / 'cache' / 'v2' / 'base' / 'giantsteps_key' / f"{it['id']}.json").read_text()) for it in items}


def chroma_from_spec(S, tuning=0.0, comp=None, fmin=55, fmax=5000, bass_w=1.0, peaks=False, whiten=False):
    f = freqs[:S.shape[1]]
    X = S.copy()
    if whiten:  # divide by a moving average over ~1 octave-ish of bins (spectral whitening)
        from scipy.ndimage import uniform_filter1d
        X = X / (uniform_filter1d(X, 31, axis=1) + 1e-6)
    if peaks:
        pk = (X[:, 1:-1] > X[:, :-2]) & (X[:, 1:-1] >= X[:, 2:])
        X = np.pad(X[:, 1:-1] * pk, ((0, 0), (1, 1)))
    if comp is not None:
        X = np.log1p(comp * X)
    midi = 69 + 12 * np.log2(f / 440) - tuning
    pc = np.round(midi).astype(int) % 12
    sel = (f >= fmin) & (f <= fmax)
    w = np.where(f < 250, bass_w, 1.0) * sel
    C = np.zeros((X.shape[0], 12), np.float32)
    for p in range(12):
        C[:, p] = (X[:, pc == p] * w[pc == p]).sum(1)
    return C


def tuning_of(S):
    # cents residual of spectral peaks, magnitude-weighted circular mean (in semitones, -0.5..0.5)
    f = freqs[:S.shape[1]]
    m = S.mean(0)
    pk = np.where((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]))[0] + 1
    pk = pk[(f[pk] > 100) & (f[pk] < 2000)]
    a, b, c = np.log(m[pk - 1] + 1e-9), np.log(m[pk] + 1e-9), np.log(m[pk + 1] + 1e-9)
    p = 0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-9)
    fp = (pk + p + K_LO) * SR / N
    r = 69 + 12 * np.log2(fp / 440)
    ang = 2 * np.pi * (r - np.round(r))
    z = (m[pk] * np.exp(1j * ang)).sum()
    return np.angle(z) / (2 * np.pi)


res = {}
res['live majority (current headline)'] = {i: base[i]['psym']['live']['key_majority'] for i in base}
res['live last frame'] = {i: base[i]['psym']['live']['key_last'] for i in base}
res['mean of live per-hop chroma + KK'] = {i: match(hop[i][:, 8:20][hop[i][:, 8:20].max(1) > 0].mean(0)) for i in hop}


def frame_norm_mean(C):
    m = C.max(1, keepdims=True)
    ok = m[:, 0] > 1e-5
    return (C[ok] / m[ok]).mean(0)


variants = {
    'spec linear (=live front end), file mean': dict(),
    'spec log1p(100x)': dict(comp=100),
    'spec log1p(1000x)': dict(comp=1000),
    'spec peaks only': dict(peaks=True),
    'spec peaks + log1p(100x)': dict(peaks=True, comp=100),
    'spec whiten': dict(whiten=True),
    'spec whiten + peaks': dict(whiten=True, peaks=True),
    'spec fmin 110': dict(fmin=110),
    'spec fmax 2000': dict(fmax=2000),
    'spec bass x2': dict(bass_w=2.0),
    'spec bass x0.5': dict(bass_w=0.5),
}
for name, kw in variants.items():
    res[name] = {i: match(frame_norm_mean(chroma_from_spec(spec[i], **kw))) for i in spec}
    res[name + ' +tuning'] = {i: match(frame_norm_mean(chroma_from_spec(spec[i], tuning=tuning_of(spec[i]), **kw))) for i in spec}
for name in list(res):
    w, e = score(res[name])
    print(f'{w:.3f}  exact {e:.3f}  {name}')


def chroma_peaks_interp(S, fmin=55, fmax=5000, bass_w=1.0, rel=0.0, norm='max'):
    # peak bins with parabolic (log-mag) frequency interpolation -> exact pitch class of the peak
    f0 = K_LO
    a, b, c = S[:, :-2], S[:, 1:-1], S[:, 2:]
    pk = (b > a) & (b >= c)
    if rel:
        pk &= b > rel * S.max(1, keepdims=True)
    la, lb, lc = np.log(a + 1e-9), np.log(b + 1e-9), np.log(c + 1e-9)
    den = np.minimum(la - 2 * lb + lc, -1e-9)
    p = np.clip(0.5 * (la - lc) / den, -0.5, 0.5)
    kk = np.arange(1, S.shape[1] - 1) + f0
    f = (kk[None, :] + p) * SR / N
    pc = np.round(69 + 12 * np.log2(f / 440)).astype(int) % 12
    w = np.where(f < 250, bass_w, 1.0) * ((f >= fmin) & (f <= fmax)) * pk * b
    C = np.zeros((S.shape[0], 12), np.float32)
    for q in range(12):
        C[:, q] = (w * (pc == q)).sum(1)
    if norm == 'none':
        return C.mean(0)
    if norm == 'sum':
        s = C.sum(1, keepdims=True); ok = s[:, 0] > 1e-6
        return (C[ok] / s[ok]).mean(0)
    return frame_norm_mean(C)


print('--- interpolated peaks')
v2 = {
    'interp peaks': dict(),
    'interp peaks fmin 110': dict(fmin=110),
    'interp peaks bass x0.5': dict(bass_w=0.5),
    'interp peaks rel 0.05': dict(rel=0.05),
    'interp peaks norm none': dict(norm='none'),
    'interp peaks norm sum': dict(norm='sum'),
}
for name, kw in v2.items():
    r = {i: match(chroma_peaks_interp(spec[i], **kw)) for i in spec}
    w, e = score(r)
    r2 = {i: match(chroma_peaks_interp(spec[i], **kw), 'temperley') for i in spec}
    w2, e2 = score(r2)
    print(f'{w:.3f}  exact {e:.3f}  | temperley {w2:.3f} exact {e2:.3f}  {name}')
