"""Synthetic ground-truth tracks for validating the analysis engine.

structure.wav : 120 BPM, 4/4, 64 s. Sections A(0-16 s, C major pads + hats) B(16-32, A minor, full drums + bass)
                A'(32-48, C major) C(48-64, E major, louder, brighter). Beats at k*0.5 s, downbeats every 2 s.
tones.wav     : pure sines stepping chromatically A2..A5 (110-880 Hz), 1.5 s each, with 0.1 s gaps.
Ground truth is written to truth.json next to the audio.
"""
import json, sys
import numpy as np
import soundfile as sf

SR = 48000
rng = np.random.default_rng(7)
out = sys.argv[1]

def tone(f, dur, amp=0.2, harm=(1.0, 0.5, 0.25), att=0.01, rel=0.3):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * f * (k + 1) * t) for k, a in enumerate(harm))
    env = np.minimum(1, t / att) * np.minimum(1, (dur - t) / rel).clip(0, 1)
    return amp * y * env

def kick(amp=0.9):
    t = np.arange(int(0.35 * SR)) / SR
    f = 50 + 120 * np.exp(-t * 30)
    return amp * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)

def snare(amp=0.5):
    t = np.arange(int(0.25 * SR)) / SR
    return amp * (rng.standard_normal(len(t)) * 0.7 + np.sin(2 * np.pi * 190 * t) * 0.5) * np.exp(-t * 18)

def hat(amp=0.15):
    t = np.arange(int(0.05 * SR)) / SR
    n = rng.standard_normal(len(t))
    n = np.diff(np.concatenate([[0], n]))  # crude high-pass
    return amp * n * np.exp(-t * 80)

def add(buf, x, t0):
    i = int(t0 * SR)
    j = min(len(buf), i + len(x))
    if i < len(buf):
        buf[i:j] += x[: j - i]

def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)

CHORDS = {  # four-chord progressions (MIDI roots + triads), one chord per bar (2 s)
    'Cmaj': [[60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]],
    'Amin': [[57, 60, 64], [62, 65, 69], [64, 68, 71], [57, 60, 64]],
    'Emaj': [[64, 68, 71], [69, 73, 76], [71, 75, 78], [64, 68, 71]],
}
SECTIONS = [(0, 16, 'A', 'Cmaj', 0.5, False), (16, 32, 'B', 'Amin', 0.8, True),
            (32, 48, 'A', 'Cmaj', 0.5, False), (48, 64, 'C', 'Emaj', 1.0, True)]
BPM = 120
dur = 64
y = np.zeros(int(dur * SR) + SR)
beats = [k * 60 / BPM for k in range(int(dur * BPM / 60))]
for s0, s1, lab, key, gain, drums in SECTIONS:
    prog = CHORDS[key]
    for bar in range(int((s1 - s0) / 2)):
        t0 = s0 + bar * 2
        for m in prog[bar % 4]:
            add(y, tone(midi(m), 2.0, 0.07 * gain, harm=(1, 0.4, 0.2, 0.1), att=0.05, rel=0.2), t0)
        if drums:
            add(y, tone(midi(prog[bar % 4][0] - 24), 2.0, 0.25 * gain, harm=(1, 0.3), att=0.01, rel=0.1), t0)
    for b in beats:
        if not (s0 <= b < s1):
            continue
        k = round(b * BPM / 60)
        add(y, hat(0.12 * gain), b + 0.25)
        if drums:
            add(y, kick(0.9 * gain), b)
            if k % 2 == 1:
                add(y, snare(0.45 * gain), b)
        elif k % 4 == 0:
            add(y, kick(0.5 * gain), b)
y = y[: int(dur * SR)]
if out.endswith('/') is False:
    pass
y /= np.abs(y).max() * 1.12
stereo = np.stack([y, np.roll(y, 24) * 0.97], axis=1)
sf.write(f'{out}/structure.wav', stereo.astype(np.float32), SR, subtype='PCM_16')

tones = []
notes = list(range(45, 82))  # A2 .. A5
tt = np.zeros(int(len(notes) * 1.6 * SR) + SR)
for i, m in enumerate(notes):
    add(tt, tone(midi(m), 1.5, 0.3, harm=(1.0,), att=0.02, rel=0.05), i * 1.6)
    tones.append({'t0': i * 1.6, 't1': i * 1.6 + 1.5, 'hz': midi(m)})
sf.write(f'{out}/tones.wav', np.stack([tt, tt], 1).astype(np.float32), SR, subtype='PCM_16')

truth = {
    'structure.wav': {'bpm': BPM, 'beats': beats, 'downbeats': beats[::4], 'boundaries': [16, 32, 48],
                      'sections': [{'start': a, 'end': b, 'label': l, 'key': k} for a, b, l, k, _, _ in SECTIONS]},
    'tones.wav': {'tones': tones},
}
json.dump(truth, open(f'{out}/truth.json', 'w'), indent=1)
print('wrote', out)
