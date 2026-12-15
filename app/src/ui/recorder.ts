// Records the stage plus the analysed audio to an MP4 that plays everywhere, phones included.
//
// Chrome's MediaRecorder writes fragmented MP4 (no duration in the moov box), variable frame rate, at the raw canvas
// size (up to 4096 px, H.264 level 5.1+), which many phone players refuse. Instead the frames and audio go through
// WebCodecs and a real muxer:
//   video  H.264 High profile, level 4.0 (30 fps) / 4.2 (60 fps), 4:2:0, even dimensions fitted inside 1920x1080
//          (or 1080x1920 for vertical), keyframe every 2 s
//   audio  AAC-LC, the AudioContext's rate, stereo
//   file   progressive MP4 with the moov box first ("faststart"), so it previews and plays before it fully loads
// MediaRecorder is kept only as a fallback for browsers without WebCodecs H.264.

import { Muxer, ArrayBufferTarget } from 'mp4-muxer';

const KEY_EVERY_S = 2;

export class Recorder {
  private muxer: Muxer<ArrayBufferTarget> | null = null;
  private venc: VideoEncoder | null = null;
  private aenc: AudioEncoder | null = null;
  private reader: ReadableStreamDefaultReader<AudioData> | null = null;
  private scaler: OffscreenCanvas | null = null;
  private sctx: OffscreenCanvasRenderingContext2D | null = null;
  private fps = 60;
  private nextDue = 0;
  private lastKey = -1e9;
  private t0 = 0;
  private recording = false;
  private error: unknown = null;
  /** frames dropped because the encoder fell behind (reported in the console when the take ends) */
  private dropped = 0;
  private fallback: { rec: MediaRecorder; chunks: Blob[] } | null = null;

  get active(): boolean {
    return this.recording;
  }
  get seconds(): number {
    return this.recording ? (performance.now() - this.t0) / 1000 : 0;
  }

  /** output size: the canvas aspect fitted inside 1920x1080 (landscape) or 1080x1920 (portrait), even numbers */
  static fit(w: number, h: number): [number, number] {
    const s = Math.min(1, 1920 / Math.max(w, h), 1080 / Math.min(w, h));
    const even = (x: number) => Math.max(2, 2 * Math.round((x * s) / 2));
    return [even(w), even(h)];
  }

  async start(canvas: HTMLCanvasElement, audio: MediaStream | null): Promise<string> {
    if (this.recording) return '';
    const [W, H] = Recorder.fit(canvas.width, canvas.height);
    const video = await pickVideoConfig(W, H);
    if (!video || typeof AudioEncoder === 'undefined') return this.startFallback(canvas, audio);

    this.error = null;
    this.dropped = 0;
    this.fps = video.framerate!;
    this.scaler = new OffscreenCanvas(W, H);
    this.sctx = this.scaler.getContext('2d', { alpha: false })!;
    this.sctx.imageSmoothingQuality = 'high';

    // audio: read the analysed signal straight from the engine's stream (AudioData already carries timestamps)
    const track = audio?.getAudioTracks()[0];
    let first: AudioData | null = null;
    if (track && typeof MediaStreamTrackProcessor !== 'undefined') {
      this.reader = new MediaStreamTrackProcessor({ track } as unknown as MediaStreamTrackProcessorInit).readable.getReader() as ReadableStreamDefaultReader<AudioData>;
      first = await Promise.race([
        this.reader.read().then((r) => r.value ?? null),
        new Promise<null>((r) => setTimeout(() => r(null), 600)),
      ]);
      if (!first) { this.reader.cancel().catch(() => {}); this.reader = null; }
    }
    const channels = first ? Math.min(2, first.numberOfChannels) : 0;
    const audioCfg: AudioEncoderConfig | null = first
      ? { codec: 'mp4a.40.2', sampleRate: first.sampleRate, numberOfChannels: channels, bitrate: 192_000 }
      : null;
    if (audioCfg && !(await AudioEncoder.isConfigSupported(audioCfg)).supported) { first?.close(); first = null; }

    this.muxer = new Muxer({
      target: new ArrayBufferTarget(),
      video: { codec: 'avc', width: W, height: H, frameRate: this.fps },
      audio: first && audioCfg ? { codec: 'aac', sampleRate: audioCfg.sampleRate, numberOfChannels: channels } : undefined,
      fastStart: 'in-memory',
      firstTimestampBehavior: 'offset', // each track starts at 0; both begin at the same moment below
    });
    const mux = this.muxer;
    const fail = (e: unknown) => { this.error = e; console.error('[rec]', e); };
    this.venc = new VideoEncoder({ output: (c, m) => mux.addVideoChunk(c, m), error: fail });
    this.venc.configure(video);

    if (first && audioCfg) {
      this.aenc = new AudioEncoder({ output: (c, m) => mux.addAudioChunk(c, m), error: fail });
      this.aenc.configure(audioCfg);
    }
    this.t0 = performance.now();
    this.nextDue = this.t0;
    this.lastKey = -1e9;
    this.recording = true; // before the audio pump starts: it runs while this flag is set
    if (first && this.aenc) {
      this.encodeAudio(first);
      this.pumpAudio();
    }
    return `MP4 · H.264 ${W}×${H} ${this.fps} fps${this.aenc ? ' · AAC' : ''}`;
  }

  /** call once per rendered frame, right after the frame's GPU work was submitted */
  frame(canvas: HTMLCanvasElement, now: number): void {
    if (!this.recording || !this.venc || !this.sctx || now < this.nextDue) return;
    // keep a steady cadence at the target rate whatever the display refresh (165 Hz panels included)
    this.nextDue = Math.max(this.nextDue + 1000 / this.fps, now - 1000 / this.fps);
    if (this.venc.encodeQueueSize > 12) { this.dropped++; return; } // encoder behind: drop rather than drift
    this.sctx.drawImage(canvas, 0, 0, this.scaler!.width, this.scaler!.height);
    const ts = Math.round((now - this.t0) * 1000);
    const vf = new VideoFrame(this.scaler!, { timestamp: ts, duration: Math.round(1e6 / this.fps) });
    const key = ts - this.lastKey >= KEY_EVERY_S * 1e6;
    if (key) this.lastKey = ts;
    this.venc.encode(vf, { keyFrame: key });
    vf.close();
  }

  private encodeAudio(d: AudioData): void {
    try {
      if (this.aenc && this.aenc.state === 'configured') {
        if (d.numberOfChannels > 2) {
          // the encoder was configured for at most two channels: keep the first two
          const n = d.numberOfFrames;
          const buf = new Float32Array(n * 2);
          d.copyTo(buf.subarray(0, n), { planeIndex: 0, format: 'f32-planar' });
          d.copyTo(buf.subarray(n), { planeIndex: 1, format: 'f32-planar' });
          const st = new AudioData({ format: 'f32-planar', sampleRate: d.sampleRate, numberOfFrames: n, numberOfChannels: 2, timestamp: d.timestamp, data: buf });
          this.aenc.encode(st);
          st.close();
        } else this.aenc.encode(d);
      }
    } finally {
      d.close();
    }
  }

  private async pumpAudio(): Promise<void> {
    const r = this.reader;
    while (r && this.recording) {
      const { value, done } = await r.read().catch(() => ({ value: undefined, done: true }));
      if (done || !value) break;
      if (this.recording) this.encodeAudio(value);
      else value.close();
    }
  }

  /** stops and resolves with the finished file */
  async stop(baseName: string): Promise<{ url: string; name: string }> {
    const stem = baseName.replace(/\.[a-z0-9]{2,4}$/i, '').replace(/[^A-Za-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60) || 'psymatrix';
    if (this.fallback) return this.stopFallback(stem);
    this.recording = false;
    this.reader?.cancel().catch(() => {});
    this.reader = null;
    try {
      await this.venc?.flush();
      if (this.aenc?.state === 'configured') await this.aenc.flush();
    } finally {
      this.venc?.close();
      if (this.aenc?.state !== 'closed') this.aenc?.close();
    }
    this.muxer!.finalize();
    const buf = this.muxer!.target.buffer;
    this.muxer = null; this.venc = null; this.aenc = null; this.scaler = null; this.sctx = null;
    if (this.dropped) console.info(`[rec] ${this.dropped} frames dropped (encoder busy)`);
    if (this.error) throw this.error;
    return { url: URL.createObjectURL(new Blob([buf], { type: 'video/mp4' })), name: `${stem}-psymatrix.mp4` };
  }

  // ---------------------------------------------------------------- MediaRecorder fallback
  private startFallback(canvas: HTMLCanvasElement, audio: MediaStream | null): string {
    const types = ['video/mp4;codecs=avc1.42E01F,mp4a.40.2', 'video/mp4', 'video/webm;codecs=vp9,opus', 'video/webm'];
    const mimeType = types.find((t) => MediaRecorder.isTypeSupported(t)) ?? '';
    const stream = new MediaStream([...canvas.captureStream(30).getVideoTracks(), ...(audio?.getAudioTracks() ?? [])]);
    const rec = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 10e6, audioBitsPerSecond: 192000 });
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.start(); // one blob at the end (no timeslice), so the file is not split into fragments
    this.fallback = { rec, chunks };
    this.t0 = performance.now();
    this.recording = true;
    return `${mimeType.split(';')[0] || 'video'} (fallback recorder)`;
  }

  private stopFallback(stem: string): Promise<{ url: string; name: string }> {
    const { rec, chunks } = this.fallback!;
    this.fallback = null;
    this.recording = false;
    return new Promise((resolve) => {
      rec.onstop = () => {
        const type = rec.mimeType || 'video/webm';
        resolve({ url: URL.createObjectURL(new Blob(chunks, { type })), name: `${stem}-psymatrix.${type.includes('mp4') ? 'mp4' : 'webm'}` });
      };
      rec.stop();
    });
  }
}

/** the most phone-compatible H.264 configuration this browser can encode at W x H */
async function pickVideoConfig(W: number, H: number): Promise<VideoEncoderConfig | null> {
  if (typeof VideoEncoder === 'undefined') return null;
  // 60 fps needs level 4.2 (High@4.2 decodes on every phone since ~2015); 30 fps fits level 4.0
  const tries: [string, number, number][] = [
    ['avc1.64002A', 60, 12e6], // High 4.2
    ['avc1.640028', 30, 8e6], // High 4.0
    ['avc1.4D4028', 30, 8e6], // Main 4.0
    ['avc1.42E028', 30, 8e6], // Constrained Baseline 4.0
  ];
  for (const accel of ['prefer-hardware', 'no-preference'] as const) {
    for (const [codec, framerate, bitrate] of tries) {
      // a software encoder at 1080p60 risks dropping frames on a laptop: only take 60 fps from hardware
      if (framerate === 60 && accel !== 'prefer-hardware') continue;
      const cfg: VideoEncoderConfig = {
        codec, width: W, height: H, framerate, bitrate, bitrateMode: 'variable', latencyMode: 'quality',
        hardwareAcceleration: accel, avc: { format: 'avc' },
      };
      try {
        if ((await VideoEncoder.isConfigSupported(cfg)).supported) return cfg;
      } catch { /* try the next */ }
    }
  }
  return null;
}
