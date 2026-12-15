"""Offline variants on the synthetic structure.wav (testdata/truth.json): beat F overall and in the A sections
(pads + off-beat hats), the adversarial case for phase capture."""
import json, sys
from pathlib import Path
import mir_eval, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rhythm_proto as R

B = Path(__file__).resolve().parents[1]
f = np.fromfile(B / 'cache' / 'tmp' / 'structure.feat.f32', np.float32).reshape(-1, 20)
T = np.array(json.loads((B.parent / 'testdata' / 'truth.json').read_text())['structure.wav']['beats'])


def check(**kw):
    bpm, b = R.track(f, **kw)
    A = lambda x: x[(x < 16) | ((x >= 32) & (x < 48))]
    return bpm, mir_eval.onset.f_measure(T, b, 0.07)[0], mir_eval.onset.f_measure(A(T), A(b), 0.07)[0]


if __name__ == '__main__':
    for kw in json.loads(sys.argv[1]):
        print(kw, 'bpm %.1f F %.3f F_A %.3f' % check(**kw))
