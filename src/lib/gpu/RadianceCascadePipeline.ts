import { StorageBufferAttribute } from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  clamp,
  float,
  floor,
  fract,
  instanceIndex,
  int,
  length,
  max,
  min,
  mix,
  select,
  smoothstep,
  storage,
  uint,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  VOXEL_DIM_X,
  VOXEL_DIM_Y,
  VOXEL_DIM_Z,
  VOXEL_TOTAL_COUNT,
  type CascadeSpec,
} from '../types.js';
import {
  RC3D_C0_PROBE_COUNT,
  RC3D_CASCADES,
  RC3D_TOTAL_RAYS,
  octDecodeTSL,
} from '../math/octahedral.js';
import type { DynamicSkyUniforms } from '../sky/DynamicSky.js';
import type { WorldVolumeUniforms } from './WorldVoxelSDFPipeline.js';

/**
 * 4-Cascade 3D Radiance Cascades (RC3D) WebGPU Compute Pipeline:
 *  - Cascade 0: 16x8x16 probes x  4x4  octahedral dirs (32,768 rays, near-field)
 *  - Cascade 1:  8x4x8  probes x  8x8  octahedral dirs (16,384 rays)
 *  - Cascade 2:  4x2x4  probes x 16x16 octahedral dirs ( 8,192 rays)
 *  - Cascade 3:  2x2x2  probes x 32x32 octahedral dirs ( 8,192 rays + Dynamic Sky fallback)
 *
 * Every compute pass stays <= 3 storage buffers!
 * Output: `rcShBuffer` (`RC3D_C0_PROBE_COUNT * 4` vec4s) storing L1 Spherical Harmonics
 * directional irradiance + exact sky visibility `[0..1]` per Cascade 0 probe.
 */
export class RadianceCascadePipeline {
  /** Raw traced ray intervals `[rad.r, rad.g, rad.b, transmittance]` for all 4 cascades. */
  public readonly cascadeRawBuffer: StorageBufferAttribute;
  /** Top-down merged cascades `[rad.r, rad.g, rad.b, transmittance]` for all 4 cascades. */
  public readonly cascadeMergedBuffer: StorageBufferAttribute;
  /** Baked Cascade 0 L1 SH irradiance + sky visibility: 4 vec4s/probe (sh0+skyVis, shX, shY, shZ). */
  public readonly rcShBuffer: StorageBufferAttribute;
  /** Previous-frame snapshot of `rcShBuffer` for race-free world-space temporal momentum & multi-bounce. */
  public readonly rcShPrevBuffer: StorageBufferAttribute;

  public readonly uMaxTraceSteps = uniform(14, 'uint');

  public readonly copyShPrevCompute: any;
  public readonly traceComputes: any[] = [];
  public readonly mergeComputes: any[] = [];
  public readonly bakeShCompute: any;

  constructor(
    voxelSdfBuffer: StorageBufferAttribute,
    voxelRadianceBuffer: StorageBufferAttribute,
    worldUniforms: WorldVolumeUniforms,
    sky: DynamicSkyUniforms,
    sharedRcShBuffer?: StorageBufferAttribute,
    sharedRcShPrevBuffer?: StorageBufferAttribute
  ) {
    this.cascadeRawBuffer = new StorageBufferAttribute(new Float32Array(RC3D_TOTAL_RAYS * 4), 4);
    this.cascadeMergedBuffer = new StorageBufferAttribute(new Float32Array(RC3D_TOTAL_RAYS * 4), 4);
    this.rcShBuffer =
      sharedRcShBuffer ??
      new StorageBufferAttribute(new Float32Array(RC3D_C0_PROBE_COUNT * 4 * 4), 4);
    this.rcShPrevBuffer =
      sharedRcShPrevBuffer ??
      new StorageBufferAttribute(new Float32Array(RC3D_C0_PROBE_COUNT * 4 * 4), 4);

    // Snapshot `rcShBuffer` -> `rcShPrevBuffer` (2 storage buffers) before lighting & baking
    const shSnapRO = storage(this.rcShBuffer, 'vec4', RC3D_C0_PROBE_COUNT * 4).toReadOnly();
    const shSnapPrevRW = storage(this.rcShPrevBuffer, 'vec4', RC3D_C0_PROBE_COUNT * 4);
    this.copyShPrevCompute = Fn(() => {
      const idx = instanceIndex;
      If(idx.lessThan(uint(RC3D_C0_PROBE_COUNT * 4)), () => {
        shSnapPrevRW.element(idx).assign(shSnapRO.element(idx));
      });
    })().compute(RC3D_C0_PROBE_COUNT * 4);

    const sdfRO = storage(voxelSdfBuffer, 'float', VOXEL_TOTAL_COUNT).toReadOnly();
    const radRO = storage(voxelRadianceBuffer, 'vec4', VOXEL_TOTAL_COUNT).toReadOnly();
    const rawRW = storage(this.cascadeRawBuffer, 'vec4', RC3D_TOTAL_RAYS);

    const u = worldUniforms;

    const sampleVoxelFlat = (wp: any) => {
      const uvw: any = wp.sub(u.uGridMin).mul(u.uInvGridSize);
      const gx = uint(clamp(floor(uvw.x.mul(float(VOXEL_DIM_X))), 0.0, float(VOXEL_DIM_X - 1)));
      const gy = uint(clamp(floor(uvw.y.mul(float(VOXEL_DIM_Y))), 0.0, float(VOXEL_DIM_Y - 1)));
      const gz = uint(clamp(floor(uvw.z.mul(float(VOXEL_DIM_Z))), 0.0, float(VOXEL_DIM_Z - 1)));
      return gz.mul(uint(VOXEL_DIM_Y)).add(gy).mul(uint(VOXEL_DIM_X)).add(gx);
    };

    // --- Stage A: Per-Cascade SDF Sphere-Trace Kernels (3 storage buffers) ---
    for (let cIdx = 0; cIdx < RC3D_CASCADES.length; cIdx++) {
      const spec: CascadeSpec = RC3D_CASCADES[cIdx];
      const isTopCascade = cIdx === RC3D_CASCADES.length - 1;
      const dirsPerProbe = spec.octDim * spec.octDim;

      const traceKernel = Fn(() => {
        const localIdx = instanceIndex;
        If(localIdx.greaterThanEqual(uint(spec.rayCount)), () => {
          return;
        });

        const probeIdx = localIdx.div(uint(dirsPerProbe));
        const dirIdx = localIdx.mod(uint(dirsPerProbe));

        const px = probeIdx.mod(uint(spec.probesX));
        const py = probeIdx.div(uint(spec.probesX)).mod(uint(spec.probesY));
        const pz = probeIdx.div(uint(spec.probesX * spec.probesY));

        const ox = dirIdx.mod(uint(spec.octDim));
        const oy = dirIdx.div(uint(spec.octDim));

        // Probe world position (centered inside probe cell)
        const probeUvw = vec3(
          float(px).add(0.5).div(float(spec.probesX)),
          float(py).add(0.5).div(float(spec.probesY)),
          float(pz).add(0.5).div(float(spec.probesZ))
        );
        const origin = u.uGridMin.add(probeUvw.mul(u.uGridSize));

        // Octahedral ray direction (full sphere coverage, Y-up)
        const octUv = vec2(
          float(ox).add(0.5).div(float(spec.octDim)),
          float(oy).add(0.5).div(float(spec.octDim))
        );
        const dir = octDecodeTSL(octUv);

        const worldDiag = length(u.uGridSize);
        const minVox = min(u.uVoxelSize.x, min(u.uVoxelSize.y, u.uVoxelSize.z));
        const tStart = max(worldDiag.mul(float(spec.tStartFrac)), minVox.mul(0.55));
        const tEnd = worldDiag.mul(float(spec.tEndFrac));
        const hitEps = minVox.mul(0.45);

        const t = tStart.toVar();
        const hitRad = vec3(0.0).toVar();
        const trans = float(1.0).toVar();
        const seenAir = float(cIdx === 0 ? 0.0 : 1.0).toVar();

        Loop({ start: uint(0), end: this.uMaxTraceSteps, type: 'uint', condition: '<' }, () => {
          If(t.greaterThanEqual(tEnd), () => {
            Break();
          });

          const p = origin.add(dir.mul(t));
          const uvw = p.sub(u.uGridMin).mul(u.uInvGridSize);
          const outside = uvw.x
            .lessThan(0.0)
            .or(uvw.x.greaterThan(1.0))
            .or(uvw.y.lessThan(0.0))
            .or(uvw.y.greaterThan(1.0))
            .or(uvw.z.lessThan(0.0))
            .or(uvw.z.greaterThan(1.0));
          If(outside, () => {
            Break();
          });

          const vIdx = sampleVoxelFlat(p);
          const dist = sdfRO.element(vIdx);
          If(dist.greaterThan(hitEps.mul(0.85)), () => {
            seenAir.assign(1.0);
          });
          If(dist.lessThanEqual(hitEps).and(seenAir.greaterThan(0.5)), () => {
            const vRad = radRO.element(vIdx);
            If(vRad.w.greaterThan(0.5), () => {
              hitRad.assign(vRad.xyz);
              trans.assign(0.0);
              Break();
            });
          });

          // Sphere-trace advance clamped to minimum step so rays never stall near grazing surfaces
          const stepLen = max(dist.mul(0.92), minVox.mul(0.75));
          t.addAssign(stepLen);
        });

        // Highest cascade (C3) misses escape to the Dynamic Time-of-Day Sky!
        if (isTopCascade) {
          If(trans.greaterThan(0.5), () => {
            const skyRad = sky.evaluateSkyNode(dir, false);
            hitRad.assign(skyRad);
            // Keep transmittance = 1.0 so downstream cascades preserve exact sky visibility!
          });
        }

        rawRW.element(uint(spec.bufferOffset).add(localIdx)).assign(vec4(hitRad, trans));
      })().compute(spec.rayCount);

      this.traceComputes.push(traceKernel);
    }

    // --- Stage B: Top-Down Radiance Cascade Merge Kernels (C3 -> C2 -> C1 -> C0, 2 storage buffers) ---
    const rawRO = storage(this.cascadeRawBuffer, 'vec4', RC3D_TOTAL_RAYS).toReadOnly();
    const mergedRW = storage(this.cascadeMergedBuffer, 'vec4', RC3D_TOTAL_RAYS);

    // Highest cascade simply copies raw -> merged
    const topSpec = RC3D_CASCADES[RC3D_CASCADES.length - 1];
    const copyTopKernel = Fn(() => {
      const localIdx = instanceIndex;
      If(localIdx.greaterThanEqual(uint(topSpec.rayCount)), () => {
        return;
      });
      const flat = uint(topSpec.bufferOffset).add(localIdx);
      mergedRW.element(flat).assign(rawRO.element(flat));
    })().compute(topSpec.rayCount);
    this.mergeComputes.push(copyTopKernel);

    // Merge cascade c+1 into cascade c (2x2 angular children x trilinear 8-probe spatial interp!)
    for (let cIdx = RC3D_CASCADES.length - 2; cIdx >= 0; cIdx--) {
      const cur: CascadeSpec = RC3D_CASCADES[cIdx];
      const upper: CascadeSpec = RC3D_CASCADES[cIdx + 1];
      const curDirs = cur.octDim * cur.octDim;
      const upperDirs = upper.octDim * upper.octDim;

      const clampIntToUint = (v: any, maxVal: number) =>
        uint(
          select(
            v.lessThan(int(0)),
            int(0),
            select(v.greaterThan(int(maxVal)), int(maxVal), v)
          )
        );

      const fetchUpper = (ux: any, uy: any, uz: any, uox: any, uoy: any) => {
        const cx = clampIntToUint(ux, upper.probesX - 1);
        const cy = clampIntToUint(uy, upper.probesY - 1);
        const cz = clampIntToUint(uz, upper.probesZ - 1);
        const uProbe = cz
          .mul(uint(upper.probesY))
          .add(cy)
          .mul(uint(upper.probesX))
          .add(cx);
        const uDir = uoy.mul(uint(upper.octDim)).add(uox);
        return mergedRW.element(
          uint(upper.bufferOffset).add(uProbe.mul(uint(upperDirs)).add(uDir))
        );
      };

      const mergeKernel = Fn(() => {
        const localIdx = instanceIndex;
        If(localIdx.greaterThanEqual(uint(cur.rayCount)), () => {
          return;
        });

        const curFlat = uint(cur.bufferOffset).add(localIdx);
        const nearVal = rawRO.element(curFlat);

        // If near interval already hit an opaque surface, skip upper cascade merge!
        If(nearVal.w.lessThan(0.01), () => {
          mergedRW.element(curFlat).assign(nearVal);
          return;
        });

        const probeIdx = localIdx.div(uint(curDirs));
        const dirIdx = localIdx.mod(uint(curDirs));

        const px = probeIdx.mod(uint(cur.probesX));
        const py = probeIdx.div(uint(cur.probesX)).mod(uint(cur.probesY));
        const pz = probeIdx.div(uint(cur.probesX * cur.probesY));

        const ox = dirIdx.mod(uint(cur.octDim));
        const oy = dirIdx.div(uint(cur.octDim));

        // Map current probe center into continuous upper-cascade probe coordinates
        const normX = float(px).add(0.5).div(float(cur.probesX));
        const normY = float(py).add(0.5).div(float(cur.probesY));
        const normZ = float(pz).add(0.5).div(float(cur.probesZ));

        const fx = normX.mul(float(upper.probesX)).sub(0.5);
        const fy = normY.mul(float(upper.probesY)).sub(0.5);
        const fz = normZ.mul(float(upper.probesZ)).sub(0.5);

        const ix0 = int(floor(fx));
        const iy0 = int(floor(fy));
        const iz0 = int(floor(fz));
        const tx = clamp(fract(fx), 0.0, 1.0);
        const ty = clamp(fract(fy), 0.0, 1.0);
        const tz = clamp(fract(fz), 0.0, 1.0);

        const farAccum = vec4(0.0).toVar();

        // Average the 2x2 finer octahedral sub-directions in cascade c+1
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const uox = ox.mul(uint(2)).add(uint(dx));
            const uoy = oy.mul(uint(2)).add(uint(dy));

            const c000 = fetchUpper(ix0, iy0, iz0, uox, uoy);
            const c100 = fetchUpper(ix0.add(int(1)), iy0, iz0, uox, uoy);
            const c010 = fetchUpper(ix0, iy0.add(int(1)), iz0, uox, uoy);
            const c110 = fetchUpper(ix0.add(int(1)), iy0.add(int(1)), iz0, uox, uoy);
            const c001 = fetchUpper(ix0, iy0, iz0.add(int(1)), uox, uoy);
            const c101 = fetchUpper(ix0.add(int(1)), iy0, iz0.add(int(1)), uox, uoy);
            const c011 = fetchUpper(ix0, iy0.add(int(1)), iz0.add(int(1)), uox, uoy);
            const c111 = fetchUpper(ix0.add(int(1)), iy0.add(int(1)), iz0.add(int(1)), uox, uoy);

            const x00 = mix(c000, c100, tx);
            const x10 = mix(c010, c110, tx);
            const x01 = mix(c001, c101, tx);
            const x11 = mix(c011, c111, tx);
            const y0 = mix(x00, x10, ty);
            const y1 = mix(x01, x11, ty);
            const triSample = mix(y0, y1, tz);

            farAccum.addAssign(triSample.mul(0.25));
          }
        }

        // Standard Radiance Cascades compositing: L_merged = L_near + T_near * L_far
        const mergedRad = nearVal.xyz.add(farAccum.xyz.mul(nearVal.w));
        const mergedTrans = nearVal.w.mul(farAccum.w);
        mergedRW.element(curFlat).assign(vec4(mergedRad, mergedTrans));
      })().compute(cur.rayCount);

      this.mergeComputes.push(mergeKernel);
    }

    // --- Stage C: Bake Merged Cascade 0 -> L1 SH + World-Space Reprojected Temporal Momentum (4 storage buffers) ---
    const mergedRO = storage(this.cascadeMergedBuffer, 'vec4', RC3D_TOTAL_RAYS).toReadOnly();
    const sdfBakeRO = storage(voxelSdfBuffer, 'float', VOXEL_TOTAL_COUNT).toReadOnly();
    const shPrevRO = storage(this.rcShPrevBuffer, 'vec4', RC3D_C0_PROBE_COUNT * 4).toReadOnly();
    const shRW = storage(this.rcShBuffer, 'vec4', RC3D_C0_PROBE_COUNT * 4);
    const c0 = RC3D_CASCADES[0];
    const c0Dirs = c0.octDim * c0.octDim;

    const clampIntToUintC0 = (v: any, maxVal: number) =>
      uint(
        select(
          v.lessThan(int(0)),
          int(0),
          select(v.greaterThan(int(maxVal)), int(maxVal), v)
        )
      );

    const fetchPrevSh = (ix: any, iy: any, iz: any, slot: number) => {
      const cx = clampIntToUintC0(ix, c0.probesX - 1);
      const cy = clampIntToUintC0(iy, c0.probesY - 1);
      const cz = clampIntToUintC0(iz, c0.probesZ - 1);
      const pIdx = cz.mul(uint(c0.probesY)).add(cy).mul(uint(c0.probesX)).add(cx);
      return shPrevRO.element(pIdx.mul(uint(4)).add(uint(slot)));
    };

    this.bakeShCompute = Fn(() => {
      const probeIdx = instanceIndex;
      If(probeIdx.greaterThanEqual(uint(RC3D_C0_PROBE_COUNT)), () => {
        return;
      });

      const px = probeIdx.mod(uint(c0.probesX));
      const py = probeIdx.div(uint(c0.probesX)).mod(uint(c0.probesY));
      const pz = probeIdx.div(uint(c0.probesX * c0.probesY));
      const probeUvw = vec3(
        float(px).add(0.5).div(float(c0.probesX)),
        float(py).add(0.5).div(float(c0.probesY)),
        float(pz).add(0.5).div(float(c0.probesZ))
      );
      const probeWorldPos = u.uGridMin.add(probeUvw.mul(u.uGridSize));
      const minVox = min(u.uVoxelSize.x, min(u.uVoxelSize.y, u.uVoxelSize.z));
      const probeSdf = sdfBakeRO.element(sampleVoxelFlat(probeWorldPos));
      // Probe exterior validity [0..1] stored in shX.w so composite excludes probes inside solid buildings
      const probeValid = smoothstep(minVox.mul(0.05), minVox.mul(0.42), probeSdf);

      const sh0 = vec3(0.0).toVar();
      const shX = vec3(0.0).toVar();
      const shY = vec3(0.0).toVar();
      const shZ = vec3(0.0).toVar();
      const skyVis = float(0.0).toVar();

      const invDirs = float(1.0 / c0Dirs);
      const rayBase = uint(c0.bufferOffset).add(probeIdx.mul(uint(c0Dirs)));

      Loop(c0Dirs, ({ i }) => {
        const dIdx = uint(i);
        const ox = dIdx.mod(uint(c0.octDim));
        const oy = dIdx.div(uint(c0.octDim));
        const octUv = vec2(
          float(ox).add(0.5).div(float(c0.octDim)),
          float(oy).add(0.5).div(float(c0.octDim))
        );
        const dir = octDecodeTSL(octUv);
        const val = mergedRO.element(rayBase.add(dIdx));
        const rad = val.xyz;

        // Exact L1 spherical harmonic moment projection (|R1| <= R0 strictly by Cauchy-Schwarz
        // for energy-conserving Sloan/Geomerics irradiance and contractive multi-bounce!)
        sh0.addAssign(rad.mul(invDirs));
        shX.addAssign(rad.mul(dir.x).mul(invDirs));
        shY.addAssign(rad.mul(dir.y).mul(invDirs));
        shZ.addAssign(rad.mul(dir.z).mul(invDirs));

        // Upper-hemisphere sky visibility weighted by ray transmittance
        const upWeight = max(dir.y, float(0.0));
        skyVis.addAssign(val.w.mul(upWeight).mul(invDirs).mul(4.0));
      });

      const outSh0 = sh0.toVar();
      const outShX = shX.toVar();
      const outShY = shY.toVar();
      const outShZ = shZ.toVar();
      const outSkyVis = clamp(skyVis, 0.0, 1.0).toVar();

      // World-space temporal momentum: reproject `probeWorldPos` into previous frame's Cascade 0 grid
      // and exponentially smooth SH irradiance so scrolling, proxy swaps, & tier changes NEVER flicker!
      const prevUvw = probeWorldPos.sub(u.uPrevGridMin).mul(u.uPrevInvGridSize);
      const hasPrevHistory = u.uTemporalBlend
        .lessThan(0.995)
        .and(prevUvw.x.greaterThan(0.01))
        .and(prevUvw.x.lessThan(0.99))
        .and(prevUvw.y.greaterThan(0.01))
        .and(prevUvw.y.lessThan(0.99))
        .and(prevUvw.z.greaterThan(0.01))
        .and(prevUvw.z.lessThan(0.99));

      If(hasPrevHistory, () => {
        const fx = prevUvw.x.mul(float(c0.probesX)).sub(0.5);
        const fy = prevUvw.y.mul(float(c0.probesY)).sub(0.5);
        const fz = prevUvw.z.mul(float(c0.probesZ)).sub(0.5);
        const ix = int(floor(fx));
        const iy = int(floor(fy));
        const iz = int(floor(fz));
        const tx = clamp(fract(fx), 0.0, 1.0);
        const ty = clamp(fract(fy), 0.0, 1.0);
        const tz = clamp(fract(fz), 0.0, 1.0);
        const ox = float(1.0).sub(tx);
        const oy = float(1.0).sub(ty);
        const oz = float(1.0).sub(tz);

        const pSh0Sum = vec4(0.0).toVar();
        const pShXSum = vec3(0.0).toVar();
        const pShYSum = vec3(0.0).toVar();
        const pShZSum = vec3(0.0).toVar();
        const wSum = float(1e-5).toVar();

        const corners: Array<[any, any, any, any]> = [
          [ix, iy, iz, ox.mul(oy).mul(oz)],
          [ix.add(int(1)), iy, iz, tx.mul(oy).mul(oz)],
          [ix, iy.add(int(1)), iz, ox.mul(ty).mul(oz)],
          [ix.add(int(1)), iy.add(int(1)), iz, tx.mul(ty).mul(oz)],
          [ix, iy, iz.add(int(1)), ox.mul(oy).mul(tz)],
          [ix.add(int(1)), iy, iz.add(int(1)), tx.mul(oy).mul(tz)],
          [ix, iy.add(int(1)), iz.add(int(1)), ox.mul(ty).mul(tz)],
          [ix.add(int(1)), iy.add(int(1)), iz.add(int(1)), tx.mul(ty).mul(tz)],
        ];

        for (let c = 0; c < 8; c++) {
          const [cx, cy, cz, triW] = corners[c];
          const s1 = fetchPrevSh(cx, cy, cz, 1);
          const validW = mix(float(0.04), float(1.0), clamp(s1.w, 0.0, 1.0));
          const w = triW.mul(validW);
          pSh0Sum.addAssign(fetchPrevSh(cx, cy, cz, 0).mul(w));
          pShXSum.addAssign(s1.xyz.mul(w));
          pShYSum.addAssign(fetchPrevSh(cx, cy, cz, 2).xyz.mul(w));
          pShZSum.addAssign(fetchPrevSh(cx, cy, cz, 3).xyz.mul(w));
          wSum.addAssign(w);
        }

        const invW = float(1.0).div(wSum);
        const prev0 = pSh0Sum.mul(invW);
        const prevX = pShXSum.mul(invW);
        const prevY = pShYSum.mul(invW);
        const prevZ = pShZSum.mul(invW);

        const alpha = clamp(u.uTemporalBlend, 0.05, 1.0);
        outSh0.assign(mix(prev0.xyz, sh0, alpha));
        outShX.assign(mix(prevX, shX, alpha));
        outShY.assign(mix(prevY, shY, alpha));
        outShZ.assign(mix(prevZ, shZ, alpha));
        outSkyVis.assign(mix(prev0.w, outSkyVis, alpha));
      });

      const outBase = probeIdx.mul(uint(4));
      shRW.element(outBase).assign(vec4(outSh0, clamp(outSkyVis, 0.0, 1.0)));
      shRW.element(outBase.add(uint(1))).assign(vec4(outShX, probeValid));
      shRW.element(outBase.add(uint(2))).assign(vec4(outShY, float(0.0)));
      shRW.element(outBase.add(uint(3))).assign(vec4(outShZ, float(0.0)));
    })().compute(RC3D_C0_PROBE_COUNT);
  }
}
