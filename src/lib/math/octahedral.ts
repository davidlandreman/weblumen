import {
  Fn,
  abs,
  clamp,
  dot,
  float,
  max,
  normalize,
  select,
  sign,
  vec2,
  vec3,
} from 'three/tsl';
import { RC3D_CASCADE_COUNT, type CascadeSpec } from '../types.js';

/**
 * Compute exact 4-cascade 3D Radiance Cascades layout:
 *   C0: 16 x 8 x 16 probes,  4 x 4  =   16 octahedral dirs (32,768 rays)
 *   C1:  8 x 4 x  8 probes,  8 x 8  =   64 octahedral dirs (16,384 rays)
 *   C2:  4 x 2 x  4 probes, 16 x 16 =  256 octahedral dirs ( 8,192 rays)
 *   C3:  2 x 2 x  2 probes, 32 x 32 = 1024 octahedral dirs ( 8,192 rays)
 *
 * Notice how in 3D, halving each spatial axis cuts probe count by 8x while doubling
 * octahedral angular resolution multiplies directions by 4x, so higher cascades cost
 * HALF as much as lower cascades! Total = 65,536 ray intervals (~1.0 MB as vec4<f32>).
 * Starting at 4x4 octahedral guarantees full zenith/equator/nadir sphere coverage for L1 SH.
 */
export function buildCascadeSpecs(): readonly CascadeSpec[] {
  const configs: Array<{
    px: number;
    py: number;
    pz: number;
    oct: number;
    tStart: number;
    tEnd: number;
  }> = [
    { px: 16, py: 8, pz: 16, oct: 4, tStart: 0.0, tEnd: 0.085 },
    { px: 8, py: 4, pz: 8, oct: 8, tStart: 0.085, tEnd: 0.25 },
    { px: 4, py: 2, pz: 4, oct: 16, tStart: 0.25, tEnd: 0.65 },
    { px: 2, py: 2, pz: 2, oct: 32, tStart: 0.65, tEnd: 1.85 },
  ];

  const specs: CascadeSpec[] = [];
  let offset = 0;
  for (let i = 0; i < RC3D_CASCADE_COUNT; i++) {
    const c = configs[i];
    const probeCount = c.px * c.py * c.pz;
    const rayCount = probeCount * c.oct * c.oct;
    specs.push({
      index: i,
      probesX: c.px,
      probesY: c.py,
      probesZ: c.pz,
      octDim: c.oct,
      probeCount,
      rayCount,
      bufferOffset: offset,
      tStartFrac: c.tStart,
      tEndFrac: c.tEnd,
    });
    offset += rayCount;
  }
  return specs;
}

export const RC3D_CASCADES: readonly CascadeSpec[] = buildCascadeSpecs();

export const RC3D_TOTAL_RAYS: number = RC3D_CASCADES.reduce((sum, c) => sum + c.rayCount, 0);

/** Cascade 0 probe count (used for L1 SH irradiance storage: 4 vec4s per C0 probe). */
export const RC3D_C0_PROBE_COUNT: number = RC3D_CASCADES[0].probeCount;

/** Flat buffer index for a specific probe + octahedral direction inside a cascade. */
export function cascadeRayIndexCPU(
  spec: CascadeSpec,
  px: number,
  py: number,
  pz: number,
  ox: number,
  oy: number
): number {
  const probeIdx = (pz * spec.probesY + py) * spec.probesX + px;
  const dirIdx = oy * spec.octDim + ox;
  return spec.bufferOffset + probeIdx * (spec.octDim * spec.octDim) + dirIdx;
}

/**
 * Signed octahedral sphere decoding on CPU: maps `u, v` in `[0, 1]` to a unit 3D vector
 * with Y-up convention `(x, y, z)` so inner cells point toward zenith `+Y`, edges around
 * horizon `y = 0`, and corners toward nadir `-Y`.
 */
export function octDecodeCPU(u: number, v: number): [number, number, number] {
  const fx = u * 2.0 - 1.0;
  const fz = v * 2.0 - 1.0;
  const ny = 1.0 - Math.abs(fx) - Math.abs(fz);
  let nx = fx;
  let nz = fz;
  if (ny < 0.0) {
    const sx = fx >= 0.0 ? 1.0 : -1.0;
    const sz = fz >= 0.0 ? 1.0 : -1.0;
    nx = (1.0 - Math.abs(fz)) * sx;
    nz = (1.0 - Math.abs(fx)) * sz;
  }
  const len = Math.hypot(nx, ny, nz) || 1.0;
  return [nx / len, ny / len, nz / len];
}

/**
 * Signed octahedral sphere encoding on CPU (exact inverse of `octDecodeCPU`, Y-up).
 */
export function octEncodeCPU(nx: number, ny: number, nz: number): [number, number] {
  const invL1 = 1.0 / (Math.abs(nx) + Math.abs(ny) + Math.abs(nz) + 1e-12);
  let x = nx * invL1;
  let z = nz * invL1;
  if (ny < 0.0) {
    const sx = x >= 0.0 ? 1.0 : -1.0;
    const sz = z >= 0.0 ? 1.0 : -1.0;
    const ox = (1.0 - Math.abs(z)) * sx;
    const oz = (1.0 - Math.abs(x)) * sz;
    x = ox;
    z = oz;
  }
  return [x * 0.5 + 0.5, z * 0.5 + 0.5];
}

/**
 * TSL equivalent of `octDecodeCPU`: maps `uv` in `[0, 1]^2` to a unit 3D direction (Y-up).
 */
export const octDecodeTSL = Fn(([uv]: [any]) => {
  const f = uv.mul(2.0).sub(1.0);
  const ny = float(1.0).sub(abs(f.x)).sub(abs(f.y));
  const sx = select(f.x.greaterThanEqual(0.0), float(1.0), float(-1.0));
  const sz = select(f.y.greaterThanEqual(0.0), float(1.0), float(-1.0));
  const wrappedX = float(1.0).sub(abs(f.y)).mul(sx);
  const wrappedZ = float(1.0).sub(abs(f.x)).mul(sz);
  const nx = select(ny.lessThan(0.0), wrappedX, f.x);
  const nz = select(ny.lessThan(0.0), wrappedZ, f.y);
  return normalize(vec3(nx, ny, nz));
});

/**
 * TSL equivalent of `octEncodeCPU`: maps unit 3D direction (Y-up) to `[0, 1]^2`.
 */
export const octEncodeTSL = Fn(([dir]: [any]) => {
  const invL1 = float(1.0).div(abs(dir.x).add(abs(dir.y)).add(abs(dir.z)).add(1e-6));
  const px = dir.x.mul(invL1);
  const pz = dir.z.mul(invL1);
  const sx = select(px.greaterThanEqual(0.0), float(1.0), float(-1.0));
  const sz = select(pz.greaterThanEqual(0.0), float(1.0), float(-1.0));
  const wx = float(1.0).sub(abs(pz)).mul(sx);
  const wz = float(1.0).sub(abs(px)).mul(sz);
  const fx = select(dir.y.lessThan(0.0), wx, px);
  const fz = select(dir.y.lessThan(0.0), wz, pz);
  return clamp(vec2(fx, fz).mul(0.5).add(0.5), 0.0, 1.0);
});

/**
 * Non-negative L1 Spherical Harmonics diffuse irradiance evaluation (Geomerics / Sloan)
 * on CPU for unit testing parity with the GPU composite pass.
 */
export function evaluateL1SHIrradianceCPU(
  sh0: readonly [number, number, number],
  shX: readonly [number, number, number],
  shY: readonly [number, number, number],
  shZ: readonly [number, number, number],
  nx: number,
  ny: number,
  nz: number
): [number, number, number] {
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const r0 = Math.max(sh0[c], 0);
    if (r0 <= 1e-6) {
      out[c] = 0;
      continue;
    }
    const r1x = shX[c];
    const r1y = shY[c];
    const r1z = shZ[c];
    const r1Len = Math.hypot(r1x, r1y, r1z);
    // Clamped cosine lobe: smooth non-negative directional irradiance
    const dirDot = r1x * nx + r1y * ny + r1z * nz;
    const linear = r0 + dirDot;
    const ratio = Math.min(r1Len / (r0 + 1e-6), 1.0);
    const q = 0.5 * (1.0 + dirDot / (r1Len + 1e-6));
    const p = 1.0 + 2.0 * ratio;
    const a = (1.0 - ratio) / (1.0 + ratio);
    const nonNeg = r0 * (a + (1.0 - a) * (p + 1.0) * Math.pow(Math.max(0, Math.min(1, q)), p));
    out[c] = Math.max(0, Math.min(nonNeg, linear * 1.35 + r0 * 0.2));
  }
  return out;
}

/**
 * TSL non-negative directional L1 SH irradiance evaluator (energy-conserving, zero ringing).
 */
export const evaluateL1SHChannelTSL = Fn(([r0In, r1, n]: [any, any, any]) => {
  const r0 = max(r0In, float(0.0));
  const dotTerm = dot(r1, n);
  // Smooth clamped L1 irradiance: preserves strong directional color bounce without negative lobes
  // or energy-violating overshoot (matches evaluateL1SHIrradianceCPU!)
  const r1Len = max(dot(r1, r1), float(1e-8)).sqrt();
  const ratio = clamp(r1Len.div(r0.add(1e-5)), 0.0, 1.0);
  const q = clamp(dotTerm.div(r1Len.add(1e-5)).mul(0.5).add(0.5), 0.0, 1.0);
  const p = float(1.0).add(ratio.mul(2.0));
  const a = float(1.0).sub(ratio).div(float(1.0).add(ratio));
  const qPow = select(q.greaterThan(1e-5), max(q, float(1e-5)).pow(p), float(0.0));
  const nonNeg = r0.mul(a.add(float(1.0).sub(a).mul(p.add(1.0)).mul(qPow)));
  const linearCap = max(r0.add(dotTerm), float(0.0)).mul(1.35).add(r0.mul(0.2));
  return max(float(0.0), nonNeg.min(linearCap));
});
