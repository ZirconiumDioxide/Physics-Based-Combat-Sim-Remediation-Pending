// Pure Web Audio API Procedural Combat Sound Engine (zero external audio files)
// Synthesizes inharmonic FM steel clangs, buckler rings, armor deflects, blade whooshes,
// flesh/cut impacts, and wooden prop clatters scaled by real-time physics impulses.

import type { CombatEvent } from '../sim/types';

export class ProceduralSoundEngine {
  private ctx: AudioContext | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  public muted = false;
  private lastWhooshTime = 0;
  private unlocked = false;

  constructor() {
    if (typeof window !== 'undefined') {
      window.addEventListener('pointerdown', this.handleGestureUnlock, { passive: true });
      window.addEventListener('keydown', this.handleGestureUnlock, { passive: true });
    }
  }

  private handleGestureUnlock = (): void => {
    this.unlocked = true;
    const ctx = this.ensureContext();
    if (ctx && ctx.state === 'suspended') {
      void ctx.resume();
    }
  };

  private ensureContext(): AudioContext | null {
    if (this.muted || !this.unlocked || typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!AudioCtor) return null;
      this.ctx = new AudioCtor();
      this.noiseBuffer = this.createNoiseBuffer(this.ctx);
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  private createNoiseBuffer(ctx: AudioContext): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * 0.45);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    return buffer;
  }

  /**
   * Play velocity-gated filtered noise blade whoosh when a weapon swings fast.
   */
  public updateBladeWhoosh(maxTipSpeed: number): void {
    if (maxTipSpeed < 5.6) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.noiseBuffer) return;

    const now = ctx.currentTime;
    if (now - this.lastWhooshTime < 0.26) return;
    this.lastWhooshTime = now;

    const strength = Math.min(1, (maxTipSpeed - 5.2) / 9.0);
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(340 + strength * 420, now);
    filter.frequency.exponentialRampToValueAtTime(980 + strength * 900, now + 0.08);
    filter.frequency.exponentialRampToValueAtTime(260, now + 0.19);
    filter.Q.value = 2.4;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.055 * strength, now + 0.045);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.21);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    src.start(now);
    src.stop(now + 0.22);
  }

  /**
   * Synthesize a physics-driven sound for a CombatEvent scaled by impulse & velocity.
   */
  public playCombatEvent(ev: CombatEvent): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const impScale = Math.min(1.0, Math.max(0.2, ev.impulse / 18));

    if (ev.type === 'PARRY') {
      if (ev.label.includes('BUCKLER')) {
        // Steel Buckler dome ring (rich bell-like metallic resonance)
        this.playMetallicChord(ctx, now, [520, 1140, 1890, 2760], 0.11 * impScale, 0.36);
      } else {
        // Inharmonic FM steel-on-steel blade clang + bind shimmer
        const base = 1150 + Math.min(900, ev.impactSpeed * 75);
        this.playMetallicChord(
          ctx,
          now,
          [base, base * 1.41, base * 2.76, base * 3.89],
          0.095 * impScale,
          0.26 + impScale * 0.18,
        );
      }
      return;
    }

    if (ev.type === 'DISARM') {
      // Dramatic high steel clatter + secondary ring
      this.playMetallicChord(ctx, now, [980, 1520, 2410, 3650], 0.14, 0.48);
      this.playMetallicChord(ctx, now + 0.09, [760, 1280, 2110], 0.09, 0.34);
      return;
    }

    if (ev.type === 'ARMOR_DEFLECT') {
      // Crisp high-Q plate armor ricochet ping
      this.playMetallicChord(ctx, now, [1680, 2540, 4120], 0.08 * impScale, 0.2);
      return;
    }

    if (ev.type === 'CUT' || ev.type === 'THRUST') {
      // Crisp high-frequency slice burst + deep physical thump
      this.playImpactThud(ctx, now, 135, 42, 0.13 * impScale, 0.16);
      if (this.noiseBuffer) {
        const src = ctx.createBufferSource();
        src.buffer = this.noiseBuffer;
        const bp = ctx.createBiquadFilter();
        bp.type = 'highpass';
        bp.frequency.setValueAtTime(1400, now);
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.08 * impScale, now);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 0.1);
        src.connect(bp);
        bp.connect(g);
        g.connect(ctx.destination);
        src.start(now);
        src.stop(now + 0.11);
      }
      return;
    }

    if (ev.type === 'BLUNT') {
      if (ev.label.includes('MACE')) {
        // Heavy flanged mace anti-armor crunch: sub-bass shock + low metallic plate dent
        this.playImpactThud(ctx, now, 118, 34, 0.19 * impScale, 0.24);
        this.playMetallicChord(ctx, now, [310, 615, 1190], 0.095 * impScale, 0.22);
      } else if (ev.label.includes('PROP') || ev.label.includes('SHAFT')) {
        // Hollow woody knock / crate clatter
        this.playMetallicChord(ctx, now, [210, 345, 580], 0.12 * impScale, 0.15);
      } else {
        this.playImpactThud(ctx, now, 150, 46, 0.14 * impScale, 0.17);
      }
      return;
    }

    if (ev.type === 'FRACTURE') {
      // Dry bone snap: sharp mid-high transient crack + deep impact thud
      this.playImpactThud(ctx, now, 105, 36, 0.18 * impScale, 0.2);
      if (this.noiseBuffer) {
        const src = ctx.createBufferSource();
        src.buffer = this.noiseBuffer;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.setValueAtTime(1250, now);
        bp.Q.value = 3.2;
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.14 * Math.max(0.55, impScale), now);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 0.065);
        src.connect(bp);
        bp.connect(g);
        g.connect(ctx.destination);
        src.start(now);
        src.stop(now + 0.075);
      }
      return;
    }

    if (ev.type === 'CRITICAL_BLEED') {
      // Subtle low double heartbeat thud for critical arterial trauma
      this.playImpactThud(ctx, now, 72, 36, 0.12, 0.14);
      this.playImpactThud(ctx, now + 0.16, 66, 34, 0.1, 0.15);
      return;
    }

    if (ev.type === 'BLEED_START') {
      // Quiet damp laceration hiss
      if (this.noiseBuffer) {
        const src = ctx.createBufferSource();
        src.buffer = this.noiseBuffer;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.setValueAtTime(920, now);
        bp.Q.value = 1.6;
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.055 * impScale, now);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 0.12);
        src.connect(bp);
        bp.connect(g);
        g.connect(ctx.destination);
        src.start(now);
        src.stop(now + 0.13);
      }
      return;
    }

    if (ev.type === 'FRIENDLY_FIRE') {
      // Sharp dissonant metallic clash + urgent mid-low friendly impact thud
      this.playImpactThud(ctx, now, 165, 52, 0.16 * impScale, 0.19);
      this.playMetallicChord(ctx, now, [580, 625, 1180, 1790], 0.1 * impScale, 0.24);
      return;
    }

    if (ev.type === 'TRIPPED') {
      // Gravel/stone scrape noise burst + low ankle stumble thud
      if (this.noiseBuffer) {
        const src = ctx.createBufferSource();
        src.buffer = this.noiseBuffer;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.setValueAtTime(600, now);
        bp.frequency.exponentialRampToValueAtTime(280, now + 0.14);
        bp.Q.value = 1.8;
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.0001, now);
        g.gain.linearRampToValueAtTime(0.095, now + 0.015);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 0.15);
        src.connect(bp);
        bp.connect(g);
        g.connect(ctx.destination);
        src.start(now);
        src.stop(now + 0.16);
      }
      this.playImpactThud(ctx, now + 0.03, 95, 38, 0.13, 0.15);
      return;
    }

    if (ev.type === 'YIELD') {
      // Weapon drop clatter + soft descending surrender cadence
      this.playMetallicChord(ctx, now, [640, 960, 1440], 0.08, 0.28);
      this.playMetallicChord(ctx, now + 0.12, [440, 554], 0.06, 0.25);
      return;
    }

    if (ev.type === 'SURRENDER_ACCEPTED') {
      // Clean consonant two-tone resolution
      this.playMetallicChord(ctx, now, [523, 659, 784], 0.075, 0.36);
      return;
    }

    if (ev.type === 'SURRENDER_EXECUTED') {
      // Heavy dramatic low dissonant impact
      this.playImpactThud(ctx, now, 110, 34, 0.18, 0.26);
      this.playMetallicChord(ctx, now, [220, 233, 440], 0.1, 0.34);
      return;
    }

    if (ev.type === 'RESTRAINT_VIOLATION' || ev.type === 'PERFIDY') {
      // Crisp urgent dissonant two-pulse warning tone
      this.playMetallicChord(ctx, now, [415, 587], 0.09, 0.16);
      this.playMetallicChord(ctx, now + 0.14, [370, 523], 0.08, 0.18);
      return;
    }

    if (ev.type === 'ESCALATION') {
      // Rising tension chord for mid-bout conflict escalation
      this.playMetallicChord(ctx, now, [293, 440, 622], 0.095, 0.35);
      return;
    }

    if (ev.type === 'ESCAPED') {
      // Quick airy sweep + light bell
      this.playMetallicChord(ctx, now, [587, 880], 0.065, 0.22);
      return;
    }

    // FLAT_SLAP: dull metallic slap
    this.playMetallicChord(ctx, now, [420, 690], 0.055 * impScale, 0.11);
  }

  private playMetallicChord(
    ctx: AudioContext,
    startTime: number,
    freqs: number[],
    peakGain: number,
    duration: number,
  ): void {
    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, startTime);
    master.gain.linearRampToValueAtTime(Math.min(0.22, peakGain), startTime + 0.004);
    master.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);
    master.connect(ctx.destination);

    freqs.forEach((f, idx) => {
      const osc = ctx.createOscillator();
      osc.type = idx % 2 === 0 ? 'triangle' : 'sine';
      osc.frequency.setValueAtTime(f, startTime);
      osc.frequency.exponentialRampToValueAtTime(f * 0.96, startTime + duration);
      const partialGain = ctx.createGain();
      partialGain.gain.value = 1 / (idx + 1.2);
      osc.connect(partialGain);
      partialGain.connect(master);
      osc.start(startTime);
      osc.stop(startTime + duration + 0.02);
    });
  }

  private playImpactThud(
    ctx: AudioContext,
    startTime: number,
    startFreq: number,
    endFreq: number,
    peakGain: number,
    duration: number,
  ): void {
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(startFreq, startTime);
    osc.frequency.exponentialRampToValueAtTime(endFreq, startTime + duration);

    g.gain.setValueAtTime(0.0001, startTime);
    g.gain.linearRampToValueAtTime(Math.min(0.22, peakGain), startTime + 0.005);
    g.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(startTime);
    osc.stop(startTime + duration + 0.02);
  }

  public dispose(): void {
    if (typeof window !== 'undefined') {
      window.removeEventListener('pointerdown', this.handleGestureUnlock);
      window.removeEventListener('keydown', this.handleGestureUnlock);
    }
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
