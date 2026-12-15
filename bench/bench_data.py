"""Dataset loaders: each returns a list of {'id', 'audio', 'ref': {task: reference or None}} for files that have
both audio and an annotation. Layouts are those produced by fetch_datasets.sh."""
from pathlib import Path

import numpy as np


def _beats(path: Path):
    rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    return [float(r[0]) for r in rows]


def _tempo_from_beats(b):
    # Ballroom/GTZAN beat sets: reference tempo = 60 / median inter-beat interval
    return 60.0 / float(np.median(np.diff(b))) if len(b) > 2 else None


def ballroom(root: Path):
    d = root / 'ballroom'
    ann = {p.stem: p for p in (d / 'BallroomAnnotations-master').glob('*.beats')}
    out = []
    for wav in sorted((d / 'BallroomData').rglob('*.wav')):
        if wav.stem in ann:
            b = _beats(ann[wav.stem])
            out.append({'id': wav.stem, 'audio': wav, 'ref': {'beats': b, 'tempo': _tempo_from_beats(b)}})
    return out


def _key_label(txt: str):
    # GiantSteps+ labels look like "F minor aeolian"; keep tonic + major/minor, drop "X" and "other"
    # ("D_ major | B_ minor" style double labels are ambiguous and dropped too)
    import re
    t = txt.split()
    if '|' not in txt and len(t) >= 2 and re.fullmatch(r'[A-G][#b]?', t[0]) and t[1] in ('major', 'minor'):
        return f'{t[0]} {t[1]}'
    return None


def giantsteps_key(root: Path):
    d = root / 'gskey'
    keys = {p.name.split(' ')[0]: p for p in (d / 'keys_gs+').glob('*.txt')}
    out = []
    for mp3 in sorted((d / 'audio').rglob('*.mp3')):
        tid = mp3.name.split(' ')[0].split('.')[0]
        if tid in keys:
            out.append({'id': tid, 'audio': mp3, 'ref': {'key': _key_label(keys[tid].read_text().strip())}})
    return out


def giantsteps_tempo(root: Path):
    d = root / 'giantsteps_tempo'
    ann = d / 'giantsteps-tempo-dataset-master' / 'annotations_v2' / 'tempo'
    out = []
    for mp3 in sorted((d / 'audio').glob('*.mp3')):
        bpm = ann / (mp3.stem + '.bpm')
        if bpm.exists():
            out.append({'id': mp3.stem.split('.')[0], 'audio': mp3, 'ref': {'tempo': float(bpm.read_text().split()[0])}})
    return out


def leveau(root: Path):
    # Leveau et al. 2004 onset set: 17 labelled excerpts, labels in goodlabels/*.mat (labels_time, seconds)
    from scipy.io import loadmat
    d = root / 'leveau' / 'Leveau'
    out = []
    for mat in sorted((d / 'goodlabels').glob('*.mat')):
        wav = d / 'sounds' / (mat.stem + '.wav')
        if wav.exists():
            ons = sorted(float(t) for t in loadmat(mat)['labels_time'].ravel())
            out.append({'id': mat.stem, 'audio': wav, 'ref': {'onsets': ons}})
    return out


def gtzan(root: Path):
    # GTZAN audio (Hugging Face mirror of genres.tar.gz) + GTZAN-Rhythm beats/tempo (TempoBeatDownbeat conversion)
    d = root / 'gtzan'
    ann = d / 'gtzan_tempo_beat-main'
    out = []
    for wav in sorted((d / 'genres').rglob('*.wav')):
        if wav.name.startswith('._'):  # macOS AppleDouble stubs in the archive
            continue
        g, n = wav.stem.split('.')
        b, t = ann / 'beats' / f'gtzan_{g}_{n}.beats', ann / 'tempo' / f'gtzan_{g}_{n}.bpm'
        if b.exists() and t.exists():
            out.append({'id': wav.stem, 'audio': wav,
                        'ref': {'beats': _beats(b), 'tempo': float(t.read_text().split()[0])}})
    return out


LOADERS = {
    'leveau': leveau,
    'gtzan': gtzan,
    'ballroom': ballroom,
    'giantsteps_key': giantsteps_key,
    'giantsteps_tempo': giantsteps_tempo,
}
