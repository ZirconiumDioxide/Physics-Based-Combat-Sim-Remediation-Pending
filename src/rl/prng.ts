// Deterministic Mulberry32 PRNG and Box-Muller Gaussian sampler (zero dependencies)

export class SeededRng {
  private state: number;
  private spareGaussian: number | null = null;

  constructor(seed: number) {
    this.state = (seed >>> 0) || 1;
  }

  public next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /**
   * Standard normal N(0, 1) sample via Box-Muller transform.
   */
  public randn(): number {
    if (this.spareGaussian !== null) {
      const g = this.spareGaussian;
      this.spareGaussian = null;
      return g;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-7) u = this.next();
    v = this.next();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const angle = 2.0 * Math.PI * v;
    this.spareGaussian = mag * Math.sin(angle);
    return mag * Math.cos(angle);
  }

  /**
   * Alias for randn() returning standard normal N(0, 1).
   */
  public nextGaussian(): number {
    return this.randn();
  }

  /**
   * Fill an existing Float32Array with deterministic N(0, 1) noise (zero allocations).
   */
  public fillGaussian(out: Float32Array): void {
    for (let i = 0; i < out.length; i++) {
      out[i] = this.randn();
    }
  }
}

export { SeededRng as SeededPRNG };

/**
 * Derive a deterministic perturbation vector from (seed, paramCount) so workers
 * only need a lightweight integer seed or compact weight buffer.
 */
export function fillPerturbationFromSeed(seed: number, out: Float32Array): void {
  const rng = new SeededRng(seed);
  rng.fillGaussian(out);
}
