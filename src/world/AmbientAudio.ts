/**
 * Pure Web Audio API procedural alpine soundscape (zero external audio files):
 *  - Soft pine-corridor pink-noise wind modulated dynamically by driving speed & biome
 *  - Sparse, delicate distant alpine birdsong two-chirp calls ducked at high speed
 *
 * Muted on initial load until user interaction / explicit toggle (`M` key or HUD pill),
 * ready to layer cleanly underneath a future vehicle engine synth.
 */
export class AmbientAudio {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private windLowpass: BiquadFilterNode | null = null;
  private windBandpass: BiquadFilterNode | null = null;
  private windGain: GainNode | null = null;
  private birdGain: GainNode | null = null;
  private noiseSource: AudioBufferSourceNode | null = null;

  private enabled = false;
  private currentSpeedMps = 0;
  private birdTimer: number | null = null;
  private disposed = false;

  public isEnabled(): boolean {
    return this.enabled;
  }

  public enable(): void {
    if (this.disposed) return;
    if (!this.ctx) {
      this.initGraph();
    }
    if (!this.ctx || !this.masterGain) return;

    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    this.enabled = true;
    const now = this.ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setTargetAtTime(1.0, now, 0.35);
    this.scheduleNextBird();
  }

  public disable(): void {
    this.enabled = false;
    if (this.birdTimer !== null) {
      window.clearTimeout(this.birdTimer);
      this.birdTimer = null;
    }
    if (this.ctx && this.masterGain) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(0.0, now, 0.2);
    }
  }

  public toggle(): boolean {
    if (this.enabled) this.disable();
    else this.enable();
    return this.enabled;
  }

  private initGraph(): void {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    const masterGain = ctx.createGain();
    masterGain.gain.value = 0.0;
    masterGain.connect(ctx.destination);
    this.masterGain = masterGain;

    // 3-second seamless stereo pink-noise buffer (Voss-McCartney / Paul Kellet filter)
    const sampleRate = ctx.sampleRate;
    const length = sampleRate * 3;
    const buffer = ctx.createBuffer(2, length, sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const out = buffer.getChannelData(ch);
      let b0 = 0;
      let b1 = 0;
      let b2 = 0;
      let b3 = 0;
      let b4 = 0;
      let b5 = 0;
      let b6 = 0;
      for (let i = 0; i < length; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        out[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.055;
        b6 = white * 0.115926;
      }
      // Crossfade last 256 samples to start for click-free loop
      for (let i = 0; i < 256; i++) {
        const t = i / 256;
        out[length - 256 + i] = out[length - 256 + i] * (1 - t) + out[i] * t;
      }
    }

    const noise = ctx.createBufferSource();
    noise.buffer = buffer;
    noise.loop = true;

    const windLowpass = ctx.createBiquadFilter();
    windLowpass.type = 'lowpass';
    windLowpass.frequency.value = 320;
    windLowpass.Q.value = 0.8;

    const windBandpass = ctx.createBiquadFilter();
    windBandpass.type = 'peaking';
    windBandpass.frequency.value = 540;
    windBandpass.Q.value = 2.4;
    windBandpass.gain.value = 3.2;

    const windGain = ctx.createGain();
    windGain.gain.value = 0.06;

    noise.connect(windLowpass);
    windLowpass.connect(windBandpass);
    windBandpass.connect(windGain);
    windGain.connect(masterGain);
    noise.start();

    const birdGain = ctx.createGain();
    birdGain.gain.value = 1.0;
    birdGain.connect(masterGain);

    this.noiseSource = noise;
    this.windLowpass = windLowpass;
    this.windBandpass = windBandpass;
    this.windGain = windGain;
    this.birdGain = birdGain;
  }

  public update(speedMps: number, biome: number): void {
    this.currentSpeedMps = speedMps;
    if (!this.ctx || !this.enabled || !this.windLowpass || !this.windBandpass || !this.windGain) {
      return;
    }

    const speedT = Math.min(1, Math.max(0, speedMps / 42));
    const pineFactor = Math.min(1, Math.max(0, biome));
    const now = this.ctx.currentTime;

    const cutoff = 260 + speedT * 890 - pineFactor * 90;
    const pineFreq = 480 + speedT * 240 - pineFactor * 120;
    const pinePeak = 2.2 + pineFactor * 2.8;
    const gain = 0.06 + speedT * 0.12;

    this.windLowpass.frequency.setTargetAtTime(cutoff, now, 0.18);
    this.windBandpass.frequency.setTargetAtTime(pineFreq, now, 0.25);
    this.windBandpass.gain.setTargetAtTime(pinePeak, now, 0.3);
    this.windGain.gain.setTargetAtTime(gain, now, 0.2);

    if (this.birdGain) {
      // Gently duck birdsong when driving fast
      this.birdGain.gain.setTargetAtTime(1.0 - speedT * 0.65, now, 0.35);
    }
  }

  private scheduleNextBird(): void {
    if (this.disposed || !this.enabled) return;
    if (this.birdTimer !== null) window.clearTimeout(this.birdTimer);
    const delayMs = 5000 + Math.random() * 6000;
    this.birdTimer = window.setTimeout(() => {
      this.birdTimer = null;
      if (this.enabled && this.ctx && this.ctx.state === 'running') {
        this.playAlpineChirp();
      }
      this.scheduleNextBird();
    }, delayMs);
  }

  private playAlpineChirp(): void {
    if (!this.ctx || !this.birdGain) return;
    if (this.currentSpeedMps > 38) return;

    const ctx = this.ctx;
    const baseFreq = 2200 + Math.random() * 1400;
    const pan = (Math.random() - 0.5) * 1.4;
    const panner = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
    if (panner) {
      panner.pan.value = Math.max(-0.85, Math.min(0.85, pan));
      panner.connect(this.birdGain);
    }
    const dest = panner ?? this.birdGain;

    const chirpOffsets = Math.random() > 0.35 ? [0, 0.16] : [0];
    const startTime = ctx.currentTime + 0.04;

    for (let i = 0; i < chirpOffsets.length; i++) {
      const t0 = startTime + chirpOffsets[i];
      const dur = 0.09 + Math.random() * 0.05;
      const osc = ctx.createOscillator();
      osc.type = i === 0 ? 'sine' : 'triangle';

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(0.022, t0 + dur * 0.22);
      env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);

      const fStart = baseFreq * (i === 0 ? 1.0 : 1.08);
      const fEnd = fStart * (i === 0 ? 1.18 : 0.86);
      osc.frequency.setValueAtTime(fStart, t0);
      osc.frequency.exponentialRampToValueAtTime(fEnd, t0 + dur);

      osc.connect(env);
      env.connect(dest);
      osc.start(t0);
      osc.stop(t0 + dur + 0.02);
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.disable();
    if (this.noiseSource) {
      try {
        this.noiseSource.stop();
      } catch {}
      this.noiseSource.disconnect();
    }
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
