// AudioEngine: owns the AudioContext, the sources (file, microphone, tab/system audio), the tap worklet and the
// analysis worker. Exposes the latest feature frame aligned to what is coming out of the speakers.

import tapUrl from './tap.worklet.ts?worker&url';
import { F, FLEN, FRAMES, featureRingViews, makeAudioRing, makeFeatureRing } from './layout';

export type SourceKind = 'none' | 'file' | 'mic' | 'tab';

export class AudioEngine {
  ctx!: AudioContext;
  audioSab!: SharedArrayBuffer;
  private tap!: AudioWorkletNode;
  private worker!: Worker;
  private feat!: ReturnType<typeof featureRingViews>;
  private input!: GainNode; // everything to analyse goes through here
  private media: HTMLAudioElement | null = null;
  private mediaNode: MediaElementAudioSourceNode | null = null;
  private stream: MediaStream | null = null;
  private streamNode: MediaStreamAudioSourceNode | null = null;
  readonly frame = new Float32Array(FLEN);
  kind: SourceKind = 'none';
  fileName = '';
  /** extra visual delay in ms (positive = later), on top of measured output latency */
  avOffsetMs = 0;

  async init(): Promise<void> {
    if (!crossOriginIsolated) throw new Error('Page is not cross-origin isolated; SharedArrayBuffer unavailable.');
    this.ctx = new AudioContext({ latencyHint: 'interactive' });
    const audioSab = (this.audioSab = makeAudioRing(this.ctx.sampleRate));
    const featSab = makeFeatureRing();
    this.feat = featureRingViews(featSab);
    await this.ctx.audioWorklet.addModule(tapUrl);
    this.tap = new AudioWorkletNode(this.ctx, 'cymatics-tap', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      channelCount: 2,
      channelCountMode: 'explicit',
      processorOptions: { sab: audioSab },
    });
    // keep the tap pulled by the graph without making it audible
    const mute = new GainNode(this.ctx, { gain: 0 });
    this.tap.connect(mute).connect(this.ctx.destination);
    this.input = new GainNode(this.ctx, { gain: 1 });
    this.input.connect(this.tap);

    this.worker = new Worker(new URL('../dsp/analysis.worker.ts', import.meta.url), { type: 'module' });
    this.worker.postMessage({ type: 'init', audioSab, featSab, sampleRate: this.ctx.sampleRate });
  }

  private disconnectSources(): void {
    this.media?.pause();
    this.mediaNode?.disconnect();
    this.streamNode?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.mediaNode = null;
    this.streamNode = null;
    this.stream = null;
    this.track = null;
    this.livePaused = false;
    this.worker.postMessage({ type: 'reset' });
  }

  async playFile(file: File): Promise<HTMLAudioElement> {
    await this.ctx.resume();
    this.disconnectSources();
    if (this.media) URL.revokeObjectURL(this.media.src);
    const el = new Audio();
    el.src = URL.createObjectURL(file);
    el.crossOrigin = 'anonymous';
    el.loop = false;
    this.media = el;
    this.mediaNode = this.ctx.createMediaElementSource(el);
    this.mediaNode.connect(this.input);
    this.mediaNode.connect(this.ctx.destination);
    this.kind = 'file';
    this.fileName = file.name;
    await el.play();
    return el;
  }

  /** chosen input device (empty = system default) */
  micDeviceId = '';

  async listInputs(): Promise<MediaDeviceInfo[]> {
    const all = await navigator.mediaDevices.enumerateDevices();
    return all.filter((d) => d.kind === 'audioinput');
  }

  /** the live capture track (mic or tab), for diagnostics */
  track: MediaStreamTrack | null = null;
  lastMicError = '';

  async useMic(deviceId = this.micDeviceId): Promise<void> {
    if (!window.isSecureContext) throw new Error('Microphone needs a secure page: open http://localhost:5178 (not a LAN IP address).');
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser does not expose microphone capture here. Open http://localhost:5178 in Chrome or Edge.');
    if (this.ctx.state !== 'running') await this.ctx.resume();
    const raw = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
    // try: chosen device with raw processing -> any device with raw processing -> plain {audio: true}
    const attempts: MediaStreamConstraints[] = [
      ...(deviceId ? [{ audio: { ...raw, deviceId: { exact: deviceId } } }] : []),
      { audio: raw },
      { audio: true },
    ];
    let stream: MediaStream | null = null;
    let lastErr: DOMException | null = null;
    for (const c of attempts) {
      try {
        stream = await navigator.mediaDevices.getUserMedia(c);
        break;
      } catch (e) {
        lastErr = e as DOMException;
        console.warn('[mic] getUserMedia failed', c, lastErr?.name, lastErr?.message);
        // permission or privacy refusals will not change with other constraints
        if (lastErr?.name === 'NotAllowedError' || lastErr?.name === 'SecurityError') break;
      }
    }
    if (!stream) {
      this.lastMicError = `${lastErr?.name ?? 'Error'}: ${lastErr?.message ?? ''}`;
      throw new Error(micErrorText(lastErr as DOMException));
    }
    this.lastMicError = '';
    this.disconnectSources();
    this.useStream(stream, 'mic');
    const track = stream.getAudioTracks()[0];
    this.track = track;
    this.micDeviceId = track.getSettings().deviceId ?? deviceId;
    this.fileName = track.label || 'Microphone';
    // a device unplugged mid-session ends the track: surface it instead of going silently dark
    track.onended = () => this.onSourceEnded?.('Microphone disconnected');
    track.onmute = () => this.onSourceEnded?.('The system muted the microphone input');
  }

  /**
   * Opens an input briefly (without touching the current source) and returns its peak level in dBFS over `ms`.
   * Used to find a device that actually carries signal when the default one is silent (e.g. a virtual driver).
   */
  async probeInput(deviceId: string, ms = 900): Promise<number> {
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { deviceId: { exact: deviceId }, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      const src = this.ctx.createMediaStreamSource(stream);
      const an = new AnalyserNode(this.ctx, { fftSize: 2048 });
      src.connect(an);
      const buf = new Float32Array(an.fftSize);
      let pk = 0;
      const t0 = performance.now();
      while (performance.now() - t0 < ms) {
        await new Promise((r) => setTimeout(r, 40));
        an.getFloatTimeDomainData(buf);
        for (let i = 0; i < buf.length; i++) pk = Math.max(pk, Math.abs(buf[i]));
      }
      src.disconnect();
      return pk > 0 ? 20 * Math.log10(pk) : -Infinity;
    } catch {
      return -Infinity;
    } finally {
      stream?.getTracks().forEach((t) => t.stop());
    }
  }

  livePaused = false;
  /** freeze / resume a live input without releasing the device */
  setLivePaused(p: boolean): void {
    if (!this.streamNode || p === this.livePaused) return;
    this.livePaused = p;
    if (p) this.streamNode.disconnect();
    else this.streamNode.connect(this.input);
  }

  /** peak level of the last `seconds` of captured audio, in dBFS (-Infinity for digital silence) */
  inputPeakDb(seconds = 0.25): number {
    const h = new Int32Array(this.audioSab, 0, 8);
    const cap = h[2], w = Atomics.load(h, 0), n = Math.min(cap - 1, Math.floor(this.ctx.sampleRate * seconds));
    const L = new Float32Array(this.audioSab, 64, cap), R = new Float32Array(this.audioSab, 64 + cap * 4, cap);
    let pk = 0;
    for (let i = 1; i <= n; i++) {
      const j = (w - i) & (cap - 1);
      pk = Math.max(pk, Math.abs(L[j]), Math.abs(R[j]));
    }
    return pk > 0 ? 20 * Math.log10(pk) : -Infinity;
  }

  onSourceEnded: ((msg: string) => void) | null = null;

  /** shared path for microphone and tab/system capture */
  private useStream(stream: MediaStream, kind: SourceKind): void {
    this.stream = stream;
    this.streamNode = this.ctx.createMediaStreamSource(stream);
    this.streamNode.connect(this.input);
    this.kind = kind;
  }

  /** Tab or whole-system audio (Chrome/Edge: share a tab, or "Entire screen" + "Share system audio"). */
  async useTab(): Promise<void> {
    await this.ctx.resume();
    const s = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      // @ts-expect-error Chrome-specific hint
      systemAudio: 'include',
    });
    s.getVideoTracks().forEach((t) => t.stop());
    this.disconnectSources();
    if (!s.getAudioTracks().length) throw new Error('No audio track shared. Tick "Share audio" in the picker.');
    this.useStream(s, 'tab');
    this.track = s.getAudioTracks()[0];
    this.fileName = 'Tab / system audio';
    s.getAudioTracks()[0].onended = () => this.onSourceEnded?.('Screen sharing stopped');
  }

  private recDest: MediaStreamAudioDestinationNode | null = null;
  /** the analysed audio as a MediaStream (for recording) */
  audioStream(): MediaStream {
    if (!this.recDest) {
      this.recDest = this.ctx.createMediaStreamDestination();
      this.input.connect(this.recDest);
    }
    return this.recDest.stream;
  }

  get mediaElement(): HTMLAudioElement | null {
    return this.kind === 'file' ? this.media : null;
  }

  /** Context time of the sample currently leaving the speakers. */
  heardTime(): number {
    const ts = this.ctx.getOutputTimestamp();
    if (ts.contextTime === undefined || ts.performanceTime === undefined || ts.performanceTime === 0) {
      return this.ctx.currentTime - (this.ctx.outputLatency || 0) - this.ctx.baseLatency;
    }
    return ts.contextTime + (performance.now() - ts.performanceTime) / 1000 - this.avOffsetMs / 1000;
  }

  /**
   * Copies into `this.frame` the newest feature frame whose time is <= the heard time, and ORs the
   * one-shot hit flags of every frame since the previous call so no onset is lost between video frames.
   */
  private lastCount = 0;
  update(): Float32Array {
    const n = Atomics.load(this.feat.hdr, 0);
    if (n === 0) return this.frame;
    const heard = this.heardTime();
    const d = this.feat.data;
    let pick = n - 1;
    const oldest = Math.max(0, n - FRAMES + 1);
    while (pick > oldest && d[(pick % FRAMES) * FLEN + F.TIME] > heard) pick--;
    const off = (pick % FRAMES) * FLEN;
    const hits = [F.ONSET, F.KICK_HIT, F.SNARE_HIT, F.HAT_HIT, F.BEAT_HIT, F.NOVELTY_HIT];
    const acc = hits.map(() => 0);
    const from = Math.max(this.lastCount, oldest);
    for (let i = from; i <= pick; i++) {
      const o = (i % FRAMES) * FLEN;
      hits.forEach((h, j) => (acc[j] = Math.max(acc[j], d[o + h])));
    }
    this.frame.set(d.subarray(off, off + FLEN));
    hits.forEach((h, j) => (this.frame[h] = acc[j]));
    this.lastCount = Math.max(this.lastCount, pick + 1);
    return this.frame;
  }
}

function micErrorText(e: DOMException): string {
  switch (e?.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Microphone blocked. Allow it in the address-bar permission icon. (The Claude in-app browser pane cannot capture audio: open http://localhost:5178 in Chrome or Edge.) Also check Windows Settings › Privacy & security › Microphone › "Let desktop apps access your microphone".';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No microphone found (or the chosen input is gone). Plug one in or pick another input in Inspector › Input.';
    case 'NotReadableError':
    case 'AbortError':
      return 'The microphone is in use by another app or blocked by Windows privacy settings. Close the other app and try again.';
    default:
      return `Microphone error: ${e?.message ?? e}`;
  }
}
