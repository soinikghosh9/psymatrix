"""Cymatics sidecar: offline structure analysis for the visualizer (localhost only).

POST /analyse?name=<file name>   body = raw audio file  -> TrackMap JSON (librosa), cached by content hash
GET  /events?hash=<sha1>         -> earshot timeline (if available) once the background job has finished
GET  /health                     -> {"ok": true, "earshot": "<status>"}

librosa gives the beat grid, downbeats (4/4 assumption), sections (agglomerative clustering of beat-synchronous
chroma + MFCC) and an energy curve within seconds. earshot (CPU, ~1.5 min per minute of audio, needs ffmpeg and
~1.1 GB of models) runs afterwards in a background thread; its events are merged into the cached map.

Run:  sidecar\\.venv\\Scripts\\python.exe sidecar\\server.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import librosa

HOST, PORT = "127.0.0.1", 8765
CACHE = Path(__file__).parent / "cache"
CACHE.mkdir(exist_ok=True)
EARSHOT_STATUS = "not checked"


def earshot_available() -> bool:
    global EARSHOT_STATUS
    try:
        import earshot  # noqa: F401
    except Exception as e:  # pragma: no cover
        EARSHOT_STATUS = f"not installed ({e.__class__.__name__})"
        return False
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        EARSHOT_STATUS = "ffmpeg/ffprobe not on PATH"
        return False
    EARSHOT_STATUS = "available"
    return True


def librosa_map(path: Path) -> dict:
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    dur = len(y) / sr
    hop = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)

    # downbeats: 4/4 phase with the strongest low-frequency onsets
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    low = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[:12]), sr=sr, hop_length=hop)
    scores = [low[beat_frames[p::4]].sum() + 0.5 * onset_env[beat_frames[p::4]].sum() for p in range(4)]
    phase = int(np.argmax(scores)) if len(beat_frames) else 0
    downbeats = beats[phase::4]

    # sections: beat-synchronous chroma + MFCC, agglomerative segmentation
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
    feats = np.vstack([librosa.util.normalize(chroma, axis=0), librosa.util.normalize(mfcc[1:], axis=1)])
    sync = librosa.util.sync(feats, beat_frames, aggregate=np.median)
    k = int(np.clip(round(dur / 18), 3, 12))
    k = min(k, max(1, sync.shape[1] - 1))
    bnd_beats = librosa.segment.agglomerative(sync, k)
    bnd_frames = np.concatenate([[0], beat_frames])[bnd_beats] if len(beat_frames) else np.array([0])
    starts = sorted(set([0.0] + [float(t) for t in librosa.frames_to_time(bnd_frames, sr=sr, hop_length=hop) if t > 1.0]))

    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-9)
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)

    raw = []
    for i, s0 in enumerate(starts):
        s1 = starts[i + 1] if i + 1 < len(starts) else dur
        m = (times >= s0) & (times < s1)
        fm = (librosa.frames_to_time(np.arange(feats.shape[1]), sr=sr, hop_length=hop) >= s0)
        fm &= (librosa.frames_to_time(np.arange(feats.shape[1]), sr=sr, hop_length=hop) < s1)
        proto = feats[:, fm].mean(axis=1) if fm.any() else np.zeros(feats.shape[0])
        proto = proto / (np.linalg.norm(proto) + 1e-9)
        loud = 10 * np.log10(np.mean(10 ** (rms_db[m] / 10)) + 1e-12) if m.any() else -90.0
        raw.append((s0, s1, proto, loud, float(cent[m].mean()) if m.any() else 0.0))
    louds = np.array([r[3] for r in raw]); cents = np.array([r[4] for r in raw])
    protos: list[tuple[str, np.ndarray]] = []
    sections = []
    for s0, s1, proto, loud, c in raw:
        label = next((lab for lab, v in protos if float(v @ proto) > 0.97), None)
        if label is None:
            label = chr(65 + len(protos))
            protos.append((label, proto))
        span_l = louds.max() - louds.min()
        span_c = cents.max() - cents.min()
        sections.append({
            "start": round(s0, 3), "end": round(s1, 3), "label": label,
            "energy": float((loud - louds.min()) / span_l) if span_l > 0.5 else 0.5,
            "brightness": float((c - cents.min()) / span_c) if span_c > 1 else 0.5,
        })

    step = max(1, int(round(sr / hop / 10)))
    p95 = np.percentile(rms_db, 95)
    ev = np.clip((rms_db[::step] - (p95 - 30)) / 30, 0, 1)
    return {
        "source": "librosa", "duration": dur, "bpm": tempo,
        "beats": [round(float(b), 4) for b in beats],
        "downbeats": [round(float(b), 4) for b in downbeats],
        "sections": sections,
        "energy": {"hop": step * hop / sr, "values": [round(float(v), 3) for v in ev]},
    }


def run_earshot(path: Path, key: str) -> None:
    out = CACHE / f"{key}.earshot.json"
    try:
        from earshot import api  # type: ignore
        res = api.timeline(str(path))
        out.write_text(json.dumps(res, default=str))
    except Exception:
        out.write_text(json.dumps({"error": traceback.format_exc(limit=3)}))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):  # CORS preflight
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/health":
            return self._send(200, {"ok": True, "earshot": EARSHOT_STATUS})
        if u.path == "/events":
            f = CACHE / f"{q.get('hash', [''])[0]}.earshot.json"
            return self._send(200, json.loads(f.read_text()) if f.exists() else {"pending": True})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/analyse":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(n)
        key = hashlib.sha1(data).hexdigest()
        cached = CACHE / f"{key}.librosa.json"
        if cached.exists():
            m = json.loads(cached.read_text())
        else:
            suffix = Path(parse_qs(u.query).get("name", ["a.wav"])[0]).suffix or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=CACHE) as tf:
                tf.write(data)
                path = Path(tf.name)
            try:
                m = librosa_map(path)
            except Exception as e:
                return self._send(500, {"error": str(e)})
            m["hash"] = key
            cached.write_text(json.dumps(m))
            if earshot_available() and not (CACHE / f"{key}.earshot.json").exists():
                threading.Thread(target=run_earshot, args=(path, key), daemon=True).start()
            else:
                path.unlink(missing_ok=True)
        m["earshot"] = EARSHOT_STATUS
        self._send(200, m)

    def log_message(self, fmt, *args):
        print("[sidecar]", fmt % args)


if __name__ == "__main__":
    earshot_available()
    print(f"Cymatics sidecar on http://{HOST}:{PORT}  (earshot: {EARSHOT_STATUS})")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
