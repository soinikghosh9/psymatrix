"""Run Psymatrix's live + offline extractors and librosa baselines over public MIR datasets.

Per-file estimates go to bench/cache/<dataset>/<id>.json (resumable: finished files are skipped).
Status: bench/cache/status.txt. Scoring is separate (score_bench.py).

usage: python run_bench.py <datasets_root> [dataset ...] [--workers 13] [--limit N]
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import argparse, json, subprocess, sys, time, traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench_data import LOADERS

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'
NODE_JS = HERE / '.psym_extract.cjs'
PSYM_SR = 48000  # the app analyses at the AudioContext rate; 48 kHz on typical Windows/Chrome devices
KEYS = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
# Krumhansl-Kessler profiles (same family the live extractor uses)
KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_name(k: int) -> str:
    return f"{KEYS[k % 12]} {'major' if k < 12 else 'minor'}"


def kk_key(chroma_mean: np.ndarray) -> int:
    best, arg = -2.0, 0
    for k in range(24):
        prof = np.roll(KK_MAJ if k < 12 else KK_MIN, k % 12)
        r = np.corrcoef(chroma_mean, prof)[0, 1]
        if r > best:
            best, arg = r, k
    return arg


def run_one(task):
    ds, tid, audio_path = task
    out = CACHE / ds / f'{tid}.json'
    if out.exists():
        return tid, 'skip', 0.0
    t0 = time.time()
    tmp = CACHE / 'tmp' / f'{os.getpid()}.f32'
    try:
        import librosa, soxr
        try:
            y, sr = librosa.load(audio_path, sr=None, mono=False)
        except Exception:  # a few mp3s libsndfile cannot decode: fall back to ffmpeg
            sr = 44100
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', audio_path, '-f', 'f32le', '-ac', '2', '-ar', str(sr), '-'],
                                 check=True, capture_output=True).stdout
            y = np.frombuffer(raw, np.float32).reshape(-1, 2).T
        y = np.atleast_2d(y).astype(np.float32)
        if y.shape[0] == 1:
            y = np.vstack([y, y])
        y = y[:2]
        # Psymatrix: stereo at 48 kHz, as the browser decodes it
        y48 = soxr.resample(y.T, sr, PSYM_SR, quality='HQ').astype(np.float32)
        np.ascontiguousarray(y48).tofile(tmp)
        js = CACHE / 'tmp' / f'{os.getpid()}.json'
        subprocess.run(['node', str(NODE_JS), str(tmp), str(PSYM_SR), str(js)], check=True, capture_output=True)
        psym = json.loads(js.read_text())
        js.unlink()
        for k in ('key_majority', 'key_last'):
            psym['live'][k + '_name'] = key_name(psym['live'][k])
        # librosa baselines: library defaults on mono 22.05 kHz
        mono = librosa.resample(y.mean(0), orig_sr=sr, target_sr=22050)
        tl = time.time()
        tempo, beats = librosa.beat.beat_track(y=mono, sr=22050, units='time')
        onsets = librosa.onset.onset_detect(y=mono, sr=22050, units='time')
        chroma = librosa.feature.chroma_cqt(y=mono, sr=22050)
        lib_key = kk_key(chroma.mean(1))
        lib = {
            'bpm': float(np.atleast_1d(tempo)[0]), 'beats': beats.tolist(), 'onsets': onsets.tolist(),
            'key': lib_key, 'key_name': key_name(lib_key), 'ms': (time.time() - tl) * 1000,
        }
        part = out.with_suffix('.part')  # write-then-rename, so a killed run never leaves a truncated result
        part.write_text(json.dumps({'id': tid, 'psym': psym, 'librosa': lib}))
        part.replace(out)
        return tid, 'ok', time.time() - t0
    except Exception:
        (CACHE / ds / 'errors').mkdir(parents=True, exist_ok=True)
        (CACHE / ds / 'errors' / f'{tid}.txt').write_text(traceback.format_exc())
        return tid, 'error', time.time() - t0
    finally:
        tmp.unlink(missing_ok=True)


def keep_awake():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('datasets', nargs='*', default=list(LOADERS))
    ap.add_argument('--workers', type=int, default=13)
    ap.add_argument('--limit', type=int, default=0, help='first N files per dataset (smoke test)')
    a = ap.parse_args()
    keep_awake()
    (CACHE / 'tmp').mkdir(parents=True, exist_ok=True)
    status = CACHE / 'status.txt'
    tasks = []
    for ds in a.datasets:
        items = LOADERS[ds](Path(a.root))
        if a.limit:
            items = items[:a.limit]
        (CACHE / ds).mkdir(parents=True, exist_ok=True)
        tasks += [(ds, it['id'], str(it['audio'])) for it in items]
    todo = [t for t in tasks if not (CACHE / t[0] / f'{t[1]}.json').exists()]
    n, done, err, t0 = len(todo), 0, 0, time.time()
    print(f'{len(tasks)} files, {n} to do, {a.workers} workers', flush=True)
    with Pool(a.workers) as pool:
        for tid, st, dt in pool.imap_unordered(run_one, todo, chunksize=1):
            done += 1
            err += st == 'error'
            el = time.time() - t0
            rate = done / el
            msg = (f'stage=extract done={done}/{n} errors={err} rate={rate * 60:.1f} files/min '
                   f'eta_min={(n - done) / max(rate, 1e-9) / 60:.1f} last={tid} ({st}, {dt:.1f}s)')
            status.write_text(time.strftime('%F %T ') + msg + '\n')
            if done % 25 == 0 or done == n:
                print(msg, flush=True)
    status.write_text(time.strftime('%F %T ') + f'stage=finished files={n} errors={err} minutes={(time.time() - t0) / 60:.1f}\n')


if __name__ == '__main__':
    main()
