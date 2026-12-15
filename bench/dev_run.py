"""v2 tuning harness: run the current Psymatrix code (live + offline, no librosa) over one split.

Estimates go to bench/cache/v2/<tag>/<dataset>/<id>.json (same 'psym' layout as run_bench.py; resumable).
--dump also writes prototyping features (once, from any code version; they do not depend on what is tuned):
  cache/feat/<dataset>/<id>.f32   per-hop live features (psym_extract.ts DUMP_IDX order, 20 floats/hop)
  cache/feat/<dataset>/<id>.spec.npy   (giantsteps_key only) float16 |FFT| of the live 8192-pt Hann frame,
                                        bins 55-5000 Hz at 48 kHz, every 4096 samples
Status: bench/cache/status.txt.

usage: python dev_run.py <datasets_root> <tag> <dataset> [...] [--split dev|test] [--dump] [--workers 13]
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse, json, subprocess, time, traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench_data import LOADERS
from run_bench import CACHE, NODE_JS, PSYM_SR, key_name, keep_awake

SPLITS = Path(__file__).resolve().parent / 'splits'
N_LONG = 8192
K_LO, K_HI = int(np.ceil(55 * N_LONG / PSYM_SR)), int(5000 * N_LONG / PSYM_SR)


def decode48(audio_path):
    import librosa, soxr
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=False)
    except Exception:
        sr = 44100
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', audio_path, '-f', 'f32le', '-ac', '2', '-ar', str(sr), '-'],
                             check=True, capture_output=True).stdout
        y = np.frombuffer(raw, np.float32).reshape(-1, 2).T
    y = np.atleast_2d(y).astype(np.float32)
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    return soxr.resample(y[:2].T, sr, PSYM_SR, quality='HQ').astype(np.float32)


def spec_dump(y48, path):
    x = y48.mean(1)
    w = np.hanning(N_LONG + 1)[:-1].astype(np.float32)  # periodic Hann, as fft.ts hann()
    n = (len(x) - N_LONG) // 4096 + 1
    fr = np.lib.stride_tricks.sliding_window_view(x, N_LONG)[::4096][:n] * w
    mag = np.abs(np.fft.rfft(fr, axis=1))[:, K_LO:K_HI + 1] * (4 / N_LONG)
    np.save(path, mag.astype(np.float16))


def run_one(task):
    tag, ds, tid, audio_path, dump = task
    out = CACHE / 'v2' / tag / ds / f'{tid}.json'
    if out.exists():
        return tid, 'skip', 0.0
    t0 = time.time()
    tmp = CACHE / 'tmp' / f'{os.getpid()}.f32'
    js = tmp.with_suffix('.json')
    try:
        y48 = decode48(audio_path)
        np.ascontiguousarray(y48).tofile(tmp)
        env = dict(os.environ)
        if dump:
            (CACHE / 'feat' / ds).mkdir(parents=True, exist_ok=True)
            env['PSYM_DUMP'] = str(CACHE / 'feat' / ds / f'{tid}.f32')
            if ds == 'giantsteps_key':
                spec_dump(y48, CACHE / 'feat' / ds / f'{tid}.spec.npy')
        subprocess.run(['node', str(NODE_JS), str(tmp), str(PSYM_SR), str(js)], check=True, capture_output=True, env=env)
        psym = json.loads(js.read_text())
        for k in ('key_majority', 'key_last'):
            psym['live'][k + '_name'] = key_name(psym['live'][k])
        if psym['offline'].get('key', -1) >= 0:
            psym['offline']['key_name'] = key_name(psym['offline']['key'])
        part = out.with_suffix('.part')
        part.write_text(json.dumps({'id': tid, 'psym': psym}))
        part.replace(out)
        return tid, 'ok', time.time() - t0
    except Exception:
        (out.parent / 'errors').mkdir(parents=True, exist_ok=True)
        (out.parent / 'errors' / f'{tid}.txt').write_text(traceback.format_exc())
        return tid, 'error', time.time() - t0
    finally:
        tmp.unlink(missing_ok=True)
        js.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('tag')
    ap.add_argument('datasets', nargs='+')
    ap.add_argument('--split', default='dev', choices=['dev', 'test'])
    ap.add_argument('--dump', action='store_true')
    ap.add_argument('--workers', type=int, default=13)
    a = ap.parse_args()
    keep_awake()
    (CACHE / 'tmp').mkdir(parents=True, exist_ok=True)
    tasks = []
    for ds in a.datasets:
        keep = set(json.loads((SPLITS / f'{ds}.json').read_text())[a.split])
        (CACHE / 'v2' / a.tag / ds).mkdir(parents=True, exist_ok=True)
        tasks += [(a.tag, ds, it['id'], str(it['audio']), a.dump) for it in LOADERS[ds](Path(a.root)) if it['id'] in keep]
    status = CACHE / 'status.txt'
    n, done, err, t0 = len(tasks), 0, 0, time.time()
    print(f'{a.tag} {a.split}: {n} files, {a.workers} workers', flush=True)
    with Pool(a.workers) as pool:
        for tid, st, dt in pool.imap_unordered(run_one, tasks, chunksize=1):
            done += 1
            err += st == 'error'
            rate = done / (time.time() - t0)
            status.write_text(time.strftime('%F %T ') + f'stage=v2:{a.tag}:{a.split} done={done}/{n} errors={err} '
                              f'eta_min={(n - done) / max(rate, 1e-9) / 60:.1f} last={tid} ({st}, {dt:.1f}s)\n')
    status.write_text(time.strftime('%F %T ') + f'stage=finished v2:{a.tag}:{a.split} files={n} errors={err} '
                      f'minutes={(time.time() - t0) / 60:.1f}\n')
    print(f'done {n} files, {err} errors, {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
