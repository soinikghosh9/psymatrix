"""Score the sidecar's librosa TrackMap against the synthetic ground truth (reference for the browser analysis)."""
import json, sys
sys.path.insert(0, 'sidecar')
from pathlib import Path
from server import librosa_map

def fmeasure(est, ref, tol):
    used, hit = set(), 0
    for e in est:
        best = min(((abs(e - r), j) for j, r in enumerate(ref) if j not in used and abs(e - r) <= tol), default=None)
        if best:
            used.add(best[1]); hit += 1
    p = hit / len(est) if est else 0; r = hit / len(ref) if ref else 0
    return round(2 * p * r / (p + r), 3) if p + r else 0

truth = json.load(open('testdata/truth.json'))['structure.wav']
m = librosa_map(Path('testdata/structure.wav'))
print(json.dumps({
    'bpm': round(m['bpm'], 2),
    'beat_F': fmeasure(m['beats'], truth['beats'], 0.07),
    'downbeat_F': fmeasure(m['downbeats'], truth['downbeats'], 0.07),
    'boundaries': [s['start'] for s in m['sections'][1:]],
    'boundary_F_2s': fmeasure([s['start'] for s in m['sections'][1:]], truth['boundaries'], 2.0),
    'labels': [s['label'] for s in m['sections']],
}))
