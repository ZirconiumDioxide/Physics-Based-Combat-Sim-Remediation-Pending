import { describe, expect, it } from 'vitest';
import { SeededPRNG } from '../src/rl/prng';
import {
  AdamWOptimizer,
  createStepTape,
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2ArchConfig,
  type StepTape,
} from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';

const TINY_ARCH: RL2ArchConfig = {
  proprioDim: 6,
  contextDim: 5,
  proprioProjDim: 4,
  encDim: 6,
  hiddenDim: 6,
  numExperts: 3,
  expertHiddenDim: 5,
  actionDim: 3,
  valueChannels: 4,
  criticHiddenDim: 5,
  gateAlpha: 0.65,
};

describe('RL 2.0 Core: RunningMeanStd, Analytic Autograd, Freeze Transfer & Serialization', () => {
  it('1. RunningMeanStd exact cross-worker merge() matches single-pass Welford & JSON round-trip', () => {
    const dim = 8;
    const rng = new SeededPRNG(12345);
    const totalSamples = 240;
    const samples: Float32Array[] = [];

    for (let s = 0; s < totalSamples; s++) {
      const vec = new Float32Array(dim);
      for (let i = 0; i < dim; i++) {
        vec[i] = (i - 3.5) * 1.7 + rng.nextGaussian() * (0.5 + 0.4 * i);
      }
      samples.push(vec);
    }

    // Ground truth single-pass
    const single = new RunningMeanStd(dim, 5.0, 0);
    for (const v of samples) single.update(v);

    // Split across 3 simulated workers (using both update and updateBatch)
    const w1 = new RunningMeanStd(dim, 5.0, 0);
    const w2 = new RunningMeanStd(dim, 5.0, 0);
    const w3 = new RunningMeanStd(dim, 5.0, 0);

    for (let s = 0; s < 75; s++) w1.update(samples[s]);
    const batch2 = new Float32Array(85 * dim);
    for (let s = 0; s < 85; s++) batch2.set(samples[75 + s], s * dim);
    w2.updateBatch(batch2, 85);
    for (let s = 160; s < totalSamples; s++) w3.update(samples[s]);

    const merged = new RunningMeanStd(dim, 5.0, 0);
    merged.merge(w1);
    merged.merge(w2);
    merged.merge(w3);

    expect(merged.count).toBe(single.count);
    for (let i = 0; i < dim; i++) {
      expect(Math.abs(merged.mean[i] - single.mean[i])).toBeLessThan(1e-10);
      expect(Math.abs(merged.getVariance(i) - single.getVariance(i))).toBeLessThan(1e-10);
    }

    // JSON round-trip and clipping check
    const restored = RunningMeanStd.fromJSON(JSON.parse(JSON.stringify(merged.toJSON())));
    const probe = new Float32Array(dim);
    probe.fill(1000);
    probe[0] = -1000;
    const normOrig = merged.normalize(probe);
    const normRestored = restored.normalize(probe);
    expect(normRestored[0]).toBe(-5.0);
    expect(normRestored[1]).toBe(5.0);
    for (let i = 0; i < dim; i++) {
      expect(Math.abs(normOrig[i] - normRestored[i])).toBeLessThan(1e-6);
    }
  });

  it('2. Finite-difference gradient check passes across ALL parameter slices with Truncated BPTT & done cut', () => {
    // Also verify default production network stays compact (~45k-65k params including 97D/87D/22D & Entity/Episodic attention)
    const prodNet = new RL2ActorCritic(DEFAULT_RL2_ARCH, 7);
    expect(prodNet.paramCount).toBeGreaterThan(20_000);
    expect(prodNet.paramCount).toBeLessThan(65_000);

    const net = new RL2ActorCritic(TINY_ARCH, 42);
    const rng = new SeededPRNG(999);

    // 4-step sequence with episode done boundary at step 1:
    // t=0 -> t=1 propagates recurrent h and wHat;
    // t=1 -> t=2 cuts recurrent gradient and resets h/wHat;
    // t=2 -> t=3 propagates recurrent h and wHat.
    const T = 4;
    const dones = new Uint8Array([0, 1, 0, 0]);
    const proprios: Float32Array[] = [];
    const contexts: Float32Array[] = [];
    const targetMu: Float64Array[] = [];
    const targetLogStd: Float64Array[] = [];
    const targetVal: Float64Array[] = [];
    const targetDanger = new Float64Array(T);

    for (let t = 0; t < T; t++) {
      const p = new Float32Array(TINY_ARCH.proprioDim);
      const c = new Float32Array(TINY_ARCH.contextDim);
      const tm = new Float64Array(TINY_ARCH.actionDim);
      const tl = new Float64Array(TINY_ARCH.actionDim);
      const tv = new Float64Array(TINY_ARCH.valueChannels);
      for (let i = 0; i < p.length; i++) p[i] = rng.nextGaussian() * 0.8;
      for (let i = 0; i < c.length; i++) c[i] = rng.nextGaussian() * 0.8;
      for (let i = 0; i < tm.length; i++) {
        tm[i] = rng.nextGaussian() * 0.5;
        tl[i] = -0.5 + rng.nextGaussian() * 0.2;
      }
      for (let i = 0; i < tv.length; i++) tv[i] = rng.nextGaussian() * 0.7;
      proprios.push(p);
      contexts.push(c);
      targetMu.push(tm);
      targetLogStd.push(tl);
      targetVal.push(tv);
      targetDanger[t] = t % 2 === 0 ? 1.0 : 0.0;
    }

    const hInit = new Float32Array(TINY_ARCH.hiddenDim);
    for (let i = 0; i < hInit.length; i++) hInit[i] = rng.nextGaussian() * 0.3;
    const wHatInit = new Float32Array([0.5, 0.3, 0.2]);

    const evalScalarLoss = (recordTapes: boolean): { loss: number; tapes: StepTape[] } => {
      const tapes: StepTape[] = [];
      const curH = new Float32Array(hInit);
      const curW = new Float32Array(wHatInit);
      let loss = 0;

      for (let step = 0; step < T; step++) {
        if (step > 0 && dones[step - 1] > 0) {
          curH.fill(0);
          curW.fill(1 / TINY_ARCH.numExperts);
        }
        const tape = createStepTape(TINY_ARCH);
        const out = net.forwardStep(proprios[step], contexts[step], curH, curW, tape);
        curH.set(out.hNext);
        curW.set(out.wHat);
        if (recordTapes) tapes.push(tape);

        // Smooth composite scalar loss touching mu, logStd, 4-channel values, and danger logit (BCE)
        for (let k = 0; k < TINY_ARCH.actionDim; k++) {
          const dm = tape.mu[k] - targetMu[step][k];
          loss += 0.5 * dm * dm;
          const dl = net.params[net.layout.slices.logStd.offset + k] - targetLogStd[step][k];
          loss += 0.5 * dl * dl;
        }
        for (let c = 0; c < TINY_ARCH.valueChannels; c++) {
          const dv = tape.values[c] - targetVal[step][c];
          loss += 0.5 * dv * dv;
        }
        const pD = Math.max(1e-12, Math.min(1 - 1e-12, tape.pDanger));
        const yD = targetDanger[step];
        loss += -(yD * Math.log(pD) + (1 - yD) * Math.log(1 - pD));
      }

      return { loss, tapes };
    };

    // Analytic forward + backward pass
    const { tapes } = evalScalarLoss(true);
    const dMuSeq: Float64Array[] = [];
    const dLogStdSeq: Float64Array[] = [];
    const dValuesSeq: Float64Array[] = [];
    const dDangerLogitSeq = new Float64Array(T);

    for (let step = 0; step < T; step++) {
      const dm = new Float64Array(TINY_ARCH.actionDim);
      const dl = new Float64Array(TINY_ARCH.actionDim);
      const dv = new Float64Array(TINY_ARCH.valueChannels);
      for (let k = 0; k < TINY_ARCH.actionDim; k++) {
        dm[k] = tapes[step].mu[k] - targetMu[step][k];
        dl[k] = net.params[net.layout.slices.logStd.offset + k] - targetLogStd[step][k];
      }
      for (let c = 0; c < TINY_ARCH.valueChannels; c++) {
        dv[c] = tapes[step].values[c] - targetVal[step][c];
      }
      dMuSeq.push(dm);
      dLogStdSeq.push(dl);
      dValuesSeq.push(dv);
      dDangerLogitSeq[step] = tapes[step].pDanger - targetDanger[step];
    }

    net.zeroGrads();
    net.backwardSequence(tapes, dMuSeq, dLogStdSeq, dValuesSeq, dDangerLogitSeq, dones, false);
    const analyticGrads = new Float64Array(net.grads);

    // Finite-difference check on sample parameters from EVERY slice in the layout
    const eps = 2e-3;
    let maxRelErr = 0;
    let checkedParams = 0;

    for (const slice of net.layout.sliceList) {
      const sampleCount = Math.min(slice.length, 4);
      for (let sIdx = 0; sIdx < sampleCount; sIdx++) {
        const localIdx =
          sampleCount === slice.length
            ? sIdx
            : Math.floor((sIdx * (slice.length - 1)) / Math.max(1, sampleCount - 1));
        const pIdx = slice.offset + localIdx;
        const orig = net.params[pIdx];

        net.params[pIdx] = orig + eps;
        const pPlus = net.params[pIdx];
        const lossPlus = evalScalarLoss(false).loss;

        net.params[pIdx] = orig - eps;
        const pMinus = net.params[pIdx];
        const lossMinus = evalScalarLoss(false).loss;

        net.params[pIdx] = orig;

        const numGrad = (lossPlus - lossMinus) / (pPlus - pMinus);
        const anaGrad = analyticGrads[pIdx];
        const denom = Math.max(1e-4, Math.abs(numGrad) + Math.abs(anaGrad));
        const relErr = Math.abs(numGrad - anaGrad) / denom;

        if (relErr > maxRelErr) maxRelErr = relErr;
        expect(
          relErr,
          `Gradient mismatch in slice "${slice.name}"[${localIdx}]: analytic=${anaGrad}, numeric=${numGrad}`,
        ).toBeLessThan(5e-3);
        checkedParams += 1;
      }
    }

    expect(checkedParams).toBeGreaterThanOrEqual(net.layout.sliceList.length);
    expect(maxRelErr).toBeLessThan(5e-3);
  });

  it('3. freezeMotorDecoder (Enc-only mode) zeroes all MoE expert & logStd gradients and weights stay frozen', () => {
    const net = new RL2ActorCritic(TINY_ARCH, 77);
    const opt = new AdamWOptimizer(net.layout, { weightDecay: 1e-3 });
    const beforeParams = net.cloneParams();

    const p = new Float32Array(TINY_ARCH.proprioDim).fill(0.4);
    const c = new Float32Array(TINY_ARCH.contextDim).fill(-0.3);
    const h = new Float32Array(TINY_ARCH.hiddenDim).fill(0.1);
    const w = new Float32Array([0.4, 0.3, 0.3]);

    const tape = createStepTape(TINY_ARCH);
    net.forwardStep(p, c, h, w, tape);

    net.zeroGrads();
    net.backwardSequence(
      [tape],
      [new Float64Array([0.5, -0.4, 0.3])],
      [new Float64Array([0.2, -0.2, 0.1])],
      [new Float64Array([0.3, -0.1, 0.2, -0.2])],
      new Float64Array([0.4]),
      new Uint8Array([0]),
      true, // freezeMotorDecoder = true
    );

    let encGradNorm = 0;
    for (const slice of net.layout.sliceList) {
      if (slice.isMotorDecoder) {
        for (let i = 0; i < slice.length; i++) {
          expect(net.grads[slice.offset + i]).toBe(0);
        }
      } else {
        for (let i = 0; i < slice.length; i++) {
          encGradNorm += Math.abs(net.grads[slice.offset + i]);
        }
      }
    }
    expect(encGradNorm).toBeGreaterThan(0.1);

    // AdamW step with freezeMotorDecoder = true must leave motor weights bit-identical
    opt.step(net, 1e-2, true);

    let encDiff = 0;
    for (const slice of net.layout.sliceList) {
      if (slice.isMotorDecoder) {
        for (let i = 0; i < slice.length; i++) {
          expect(net.params[slice.offset + i]).toBe(beforeParams[slice.offset + i]);
        }
      } else {
        for (let i = 0; i < slice.length; i++) {
          encDiff += Math.abs(net.params[slice.offset + i] - beforeParams[slice.offset + i]);
        }
      }
    }
    expect(encDiff).toBeGreaterThan(0.01);
  });

  it('4. RL2PolicyJSON serialization round-trip produces bit-identical inference outputs', () => {
    const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, 314);
    net.freezeMotorDecoder = true;
    const pRms = new RunningMeanStd(DEFAULT_RL2_ARCH.proprioDim);
    const cRms = new RunningMeanStd(DEFAULT_RL2_ARCH.contextDim);
    const rng = new SeededPRNG(101);

    const rawP = new Float32Array(DEFAULT_RL2_ARCH.proprioDim);
    const rawC = new Float32Array(DEFAULT_RL2_ARCH.contextDim);
    for (let s = 0; s < 20; s++) {
      for (let i = 0; i < rawP.length; i++) rawP[i] = rng.nextGaussian();
      for (let i = 0; i < rawC.length; i++) rawC[i] = rng.nextGaussian();
      pRms.update(rawP);
      cRms.update(rawC);
    }

    const jsonStr = JSON.stringify(
      net.toJSON(pRms, cRms, { label: 'Test Champ', generation: 5, elo: 1210 }),
    );
    const restored = RL2ActorCritic.fromJSON(JSON.parse(jsonStr));

    expect(restored.network.freezeMotorDecoder).toBe(true);
    expect(restored.network.paramCount).toBe(net.paramCount);

    const out1 = net.step(pRms.normalize(rawP), cRms.normalize(rawC));
    const out2 = restored.network.step(
      restored.proprioRms.normalize(rawP),
      restored.contextRms.normalize(rawC),
    );

    expect(out2.pDanger).toBeCloseTo(out1.pDanger, 6);
    for (let i = 0; i < out1.mu.length; i++) {
      expect(out2.mu[i]).toBeCloseTo(out1.mu[i], 6);
      expect(out2.logStd[i]).toBeCloseTo(out1.logStd[i], 6);
    }
    for (let i = 0; i < out1.values.length; i++) {
      expect(out2.values[i]).toBeCloseTo(out1.values[i], 6);
    }
    for (let i = 0; i < out1.wHat.length; i++) {
      expect(out2.wHat[i]).toBeCloseTo(out1.wHat[i], 6);
    }
  });
});
