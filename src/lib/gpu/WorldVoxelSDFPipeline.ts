import * as THREE from 'three';
import { StorageBufferAttribute } from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  clamp,
  cross,
  dot,
  float,
  floor,
  instanceIndex,
  int,
  length,
  max,
  min,
  normalize,
  pow,
  select,
  sqrt,
  storage,
  uint,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import {
  MAX_LUMEN_LIGHTS,
  MAX_LUMEN_PROXIES,
  VOXEL_DIM_X,
  VOXEL_DIM_Y,
  VOXEL_DIM_Z,
  VOXEL_TOTAL_COUNT,
} from '../types.js';
import { LIGHT_VEC4_STRIDE } from '../scene/LightRegistry.js';
import { PROXY_VEC4_STRIDE } from '../scene/ProxyRegistry.js';
import { RC3D_C0_PROBE_COUNT, RC3D_CASCADES, evaluateL1SHChannelTSL } from '../math/octahedral.js';
import type { DynamicSkyUniforms } from '../sky/DynamicSky.js';

/**
 * Shared world-space bounds uniforms used by Voxelizer, 3D SDF, Radiance Cascades,
 * and Hybrid Composite shaders.
 */
export interface WorldVolumeUniforms {
  readonly uGridMin: any;
  readonly uGridSize: any;
  readonly uVoxelSize: any;
  readonly uInvGridSize: any;
  /** Previous RC-bake grid origin & inverse size for world-space reprojected multi-bounce & momentum. */
  readonly uPrevGridMin: any;
  readonly uPrevInvGridSize: any;
  /** Exponential temporal smoothing factor `(0..1]` for Cascade 0 L1 SH updates (1.0 = instant). */
  readonly uTemporalBlend: any;
  readonly uProxyCount: any;
  readonly uLightCount: any;
  readonly uMultiBounceGain: any;
}

/**
 * GPU Compute Pipeline maintaining the camera/focus-centered 3D World Scene Representation:
 *  - Pass 1 (Voxelize, 3 storage buffers): Stamps static/dynamic OBB & sphere proxies into
 *    `voxelAlbedoOccBuffer` (albedo.rgb + occupancy) and `voxelEmissiveBuffer`.
 *  - Pass 2a/2b/2c (Exact 3D EDT SDF, 2 storage buffers each): Computes the exact 3-axis
 *    Euclidean Distance Field in world meters (`voxelSdfBuffer`).
 *  - Pass 3 (Surface Radiance + Multi-Bounce, 6 storage buffers): Evaluates direct sunlit
 *    bounce (tracing 1 sun shadow ray through the 3D SDF!), analytic night lights, emissive
 *    surfaces, and attenuated previous-frame RC0 L1 SH irradiance for infinite multi-bounce GI.
 */
export class WorldVoxelSDFPipeline {
  public readonly voxelAlbedoOccBuffer: StorageBufferAttribute;
  public readonly voxelEmissiveBuffer: StorageBufferAttribute;
  public readonly sdfTempABuffer: StorageBufferAttribute;
  public readonly sdfTempBBuffer: StorageBufferAttribute;
  public readonly voxelSdfBuffer: StorageBufferAttribute;
  public readonly voxelRadianceBuffer: StorageBufferAttribute;

  public readonly uniforms: WorldVolumeUniforms;

  public readonly voxelizeCompute: any;
  public readonly sdfPassXCompute: any;
  public readonly sdfPassYCompute: any;
  public readonly sdfPassZCompute: any;
  public readonly lightVoxelsCompute: any;

  constructor(
    proxyBuffer: StorageBufferAttribute,
    lightBuffer: StorageBufferAttribute,
    rcShBuffer: StorageBufferAttribute,
    sky: DynamicSkyUniforms,
    initialCenter: readonly [number, number, number],
    halfExtentXZ: number,
    heightY: number
  ) {
    this.voxelAlbedoOccBuffer = new StorageBufferAttribute(
      new Float32Array(VOXEL_TOTAL_COUNT * 4),
      4
    );
    this.voxelEmissiveBuffer = new StorageBufferAttribute(
      new Float32Array(VOXEL_TOTAL_COUNT * 4),
      4
    );
    this.sdfTempABuffer = new StorageBufferAttribute(new Float32Array(VOXEL_TOTAL_COUNT), 1);
    this.sdfTempBBuffer = new StorageBufferAttribute(new Float32Array(VOXEL_TOTAL_COUNT), 1);
    const initSdf = new Float32Array(VOXEL_TOTAL_COUNT);
    initSdf.fill(100.0);
    this.voxelSdfBuffer = new StorageBufferAttribute(initSdf, 1);
    this.voxelRadianceBuffer = new StorageBufferAttribute(
      new Float32Array(VOXEL_TOTAL_COUNT * 4),
      4
    );

    const sizeX = halfExtentXZ * 2;
    const sizeY = heightY;
    const sizeZ = halfExtentXZ * 2;
    const minVec = new THREE.Vector3(
      initialCenter[0] - halfExtentXZ,
      initialCenter[1] - heightY * 0.5,
      initialCenter[2] - halfExtentXZ
    );
    const sizeVec = new THREE.Vector3(sizeX, sizeY, sizeZ);
    const voxVec = new THREE.Vector3(sizeX / VOXEL_DIM_X, sizeY / VOXEL_DIM_Y, sizeZ / VOXEL_DIM_Z);
    const invVec = new THREE.Vector3(1 / sizeX, 1 / sizeY, 1 / sizeZ);

    this.uniforms = {
      uGridMin: uniform(minVec),
      uGridSize: uniform(sizeVec),
      uVoxelSize: uniform(voxVec),
      uInvGridSize: uniform(invVec),
      uPrevGridMin: uniform(minVec.clone()),
      uPrevInvGridSize: uniform(invVec.clone()),
      uTemporalBlend: uniform(1.0),
      uProxyCount: uniform(0, 'uint'),
      uLightCount: uniform(0, 'uint'),
      uMultiBounceGain: uniform(0.55),
    };

    const u = this.uniforms;

    // --- Pass 1: Voxelizer (3 storage buffers) ---
    const proxyRO = storage(proxyBuffer, 'vec4', MAX_LUMEN_PROXIES * PROXY_VEC4_STRIDE).toReadOnly();
    const albedoOccRW = storage(this.voxelAlbedoOccBuffer, 'vec4', VOXEL_TOTAL_COUNT);
    const emissiveRW = storage(this.voxelEmissiveBuffer, 'vec4', VOXEL_TOTAL_COUNT);

    this.voxelizeCompute = Fn(() => {
      const idx = instanceIndex;
      If(idx.greaterThanEqual(uint(VOXEL_TOTAL_COUNT)), () => {
        return;
      });

      const nx = uint(VOXEL_DIM_X);
      const ny = uint(VOXEL_DIM_Y);
      const vx = idx.mod(nx);
      const vy = idx.div(nx).mod(ny);
      const vz = idx.div(nx.mul(ny));

      const worldPos = u.uGridMin.add(
        vec3(float(vx).add(0.5), float(vy).add(0.5), float(vz).add(0.5)).mul(u.uVoxelSize)
      );

      // Conservative half-diagonal pad so thin walls/floors never drop out between voxel centers
      const pad = max(u.uVoxelSize.x, max(u.uVoxelSize.y, u.uVoxelSize.z)).mul(0.52);

      const bestDist = float(1e6).toVar();
      const occ = float(0.0).toVar();
      const outAlbedo = vec3(0.0).toVar();
      const outEmissive = vec3(0.0).toVar();
      const outRough = float(0.8).toVar();

      Loop({ start: uint(0), end: u.uProxyCount, type: 'uint', condition: '<' }, ({ i }: any) => {
        const base = uint(i).mul(uint(PROXY_VEC4_STRIDE));
        const p0 = proxyRO.element(base);
        const p1 = proxyRO.element(base.add(uint(1)));
        const center = p0.xyz;
        const kind = p0.w;
        const halfExt = p1.xyz;
        const rel = worldPos.sub(center);

        // Quick bounding-sphere reject before full OBB projection
        const maxBound = length(halfExt).add(pad);
        const distSq = dot(rel, rel);
        If(distSq.lessThanEqual(maxBound.mul(maxBound)), () => {
          const d = float(1e6).toVar();
          If(kind.greaterThan(0.5), () => {
            // Sphere proxy
            d.assign(length(rel).sub(halfExt.x));
          }).Else(() => {
            // OBB proxy
            const ax = proxyRO.element(base.add(uint(2))).xyz;
            const ay = proxyRO.element(base.add(uint(3))).xyz;
            const az = cross(ax, ay);
            const q = vec3(abs(dot(rel, ax)), abs(dot(rel, ay)), abs(dot(rel, az))).sub(halfExt);
            const outside = length(max(q, vec3(0.0)));
            const inside = min(max(q.x, max(q.y, q.z)), float(0.0));
            d.assign(outside.add(inside));
          });

          If(d.lessThanEqual(pad), () => {
            const pAlbedo = proxyRO.element(base.add(uint(4))).xyz;
            const pEmissive = proxyRO.element(base.add(uint(5))).xyz;
            occ.assign(1.0);
            outEmissive.assign(max(outEmissive, pEmissive));
            If(d.lessThan(bestDist), () => {
              bestDist.assign(d);
              outAlbedo.assign(pAlbedo);
              outRough.assign(p1.w);
            });
          });
        });
      });

      albedoOccRW.element(idx).assign(vec4(outAlbedo, occ));
      emissiveRW.element(idx).assign(vec4(outEmissive, outRough));
    })().compute(VOXEL_TOTAL_COUNT);

    // --- Pass 2a: Exact 3D EDT - X Sweep (2 storage buffers) ---
    const albedoOccRO2a = storage(this.voxelAlbedoOccBuffer, 'vec4', VOXEL_TOTAL_COUNT).toReadOnly();
    const sdfTempARW = storage(this.sdfTempABuffer, 'float', VOXEL_TOTAL_COUNT);
    const numLinesX = VOXEL_DIM_Y * VOXEL_DIM_Z;

    this.sdfPassXCompute = Fn(() => {
      const lineIdx = instanceIndex;
      If(lineIdx.greaterThanEqual(uint(numLinesX)), () => {
        return;
      });
      const vy = lineIdx.mod(uint(VOXEL_DIM_Y));
      const vz = lineIdx.div(uint(VOXEL_DIM_Y));
      const rowBase = vz.mul(uint(VOXEL_DIM_Y)).add(vy).mul(uint(VOXEL_DIM_X));
      const vx2 = u.uVoxelSize.x.mul(u.uVoxelSize.x);
      const INF = float(1e12);

      // Forward sweep
      const lastOcc = int(-100000).toVar();
      Loop(VOXEL_DIM_X, ({ i }) => {
        const x = uint(i);
        const xi = int(i);
        const idx = rowBase.add(x);
        const isSolid = albedoOccRO2a.element(idx).w.greaterThan(0.5);
        If(isSolid, () => {
          lastOcc.assign(xi);
          sdfTempARW.element(idx).assign(float(0.0));
        }).Else(() => {
          const dx = float(xi.sub(lastOcc));
          const d2 = select(lastOcc.greaterThan(int(-50000)), dx.mul(dx).mul(vx2), INF);
          sdfTempARW.element(idx).assign(d2);
        });
      });

      // Backward sweep
      lastOcc.assign(int(100000));
      Loop(VOXEL_DIM_X, ({ i }) => {
        const xi = int(VOXEL_DIM_X - 1).sub(int(i));
        const idx = rowBase.add(uint(xi));
        const isSolid = albedoOccRO2a.element(idx).w.greaterThan(0.5);
        If(isSolid, () => {
          lastOcc.assign(xi);
          sdfTempARW.element(idx).assign(float(0.0));
        }).Else(() => {
          If(lastOcc.lessThan(int(50000)), () => {
            const dx = float(lastOcc.sub(xi));
            const d2 = dx.mul(dx).mul(vx2);
            const prev = sdfTempARW.element(idx);
            If(d2.lessThan(prev), () => {
              sdfTempARW.element(idx).assign(d2);
            });
          });
        });
      });
    })().compute(numLinesX);

    // --- Pass 2b: Exact 3D EDT - Y Sweep (2 storage buffers) ---
    const sdfTempARO = storage(this.sdfTempABuffer, 'float', VOXEL_TOTAL_COUNT).toReadOnly();
    const sdfTempBRW = storage(this.sdfTempBBuffer, 'float', VOXEL_TOTAL_COUNT);

    this.sdfPassYCompute = Fn(() => {
      const idx = instanceIndex;
      If(idx.greaterThanEqual(uint(VOXEL_TOTAL_COUNT)), () => {
        return;
      });
      const nx = uint(VOXEL_DIM_X);
      const ny = uint(VOXEL_DIM_Y);
      const vx = idx.mod(nx);
      const vy = idx.div(nx).mod(ny);
      const vz = idx.div(nx.mul(ny));
      const vy2 = u.uVoxelSize.y.mul(u.uVoxelSize.y);
      const best = float(1e12).toVar();
      const zStride = vz.mul(ny);

      Loop(VOXEL_DIM_Y, ({ i }) => {
        const j = uint(i);
        const sampleIdx = zStride.add(j).mul(nx).add(vx);
        const dy = float(int(vy).sub(int(j)));
        const d2 = sdfTempARO.element(sampleIdx).add(dy.mul(dy).mul(vy2));
        If(d2.lessThan(best), () => {
          best.assign(d2);
        });
      });

      sdfTempBRW.element(idx).assign(best);
    })().compute(VOXEL_TOTAL_COUNT);

    // --- Pass 2c: Exact 3D EDT - Z Sweep -> world-meter SDF (2 storage buffers) ---
    const sdfTempBRO = storage(this.sdfTempBBuffer, 'float', VOXEL_TOTAL_COUNT).toReadOnly();
    const sdfOutRW = storage(this.voxelSdfBuffer, 'float', VOXEL_TOTAL_COUNT);

    this.sdfPassZCompute = Fn(() => {
      const idx = instanceIndex;
      If(idx.greaterThanEqual(uint(VOXEL_TOTAL_COUNT)), () => {
        return;
      });
      const nx = uint(VOXEL_DIM_X);
      const ny = uint(VOXEL_DIM_Y);
      const vx = idx.mod(nx);
      const vy = idx.div(nx).mod(ny);
      const vz = idx.div(nx.mul(ny));
      const vz2 = u.uVoxelSize.z.mul(u.uVoxelSize.z);
      const best = float(1e12).toVar();
      const xyStride = nx.mul(ny);
      const xyOff = vy.mul(nx).add(vx);

      Loop(VOXEL_DIM_Z, ({ i }) => {
        const k = uint(i);
        const sampleIdx = k.mul(xyStride).add(xyOff);
        const dz = float(int(vz).sub(int(k)));
        const d2 = sdfTempBRO.element(sampleIdx).add(dz.mul(dz).mul(vz2));
        If(d2.lessThan(best), () => {
          best.assign(d2);
        });
      });

      const distMeters = select(best.lessThan(float(5e11)), sqrt(best), float(100.0));
      sdfOutRW.element(idx).assign(distMeters);
    })().compute(VOXEL_TOTAL_COUNT);

    // --- Pass 3: Surface Radiance + SDF Sun Shadow + Emissives + Multi-Bounce (6 storage buffers) ---
    const albedoOccRO3 = storage(this.voxelAlbedoOccBuffer, 'vec4', VOXEL_TOTAL_COUNT).toReadOnly();
    const emissiveRO3 = storage(this.voxelEmissiveBuffer, 'vec4', VOXEL_TOTAL_COUNT).toReadOnly();
    const sdfRO3 = storage(this.voxelSdfBuffer, 'float', VOXEL_TOTAL_COUNT).toReadOnly();
    const lightRO3 = storage(lightBuffer, 'vec4', MAX_LUMEN_LIGHTS * LIGHT_VEC4_STRIDE).toReadOnly();
    const rcShRO3 = storage(rcShBuffer, 'vec4', RC3D_C0_PROBE_COUNT * 4).toReadOnly();
    const radRW3 = storage(this.voxelRadianceBuffer, 'vec4', VOXEL_TOTAL_COUNT);

    const clampIntToUint = (v: any, maxVal: number) =>
      uint(
        select(
          v.lessThan(int(0)),
          int(0),
          select(v.greaterThan(int(maxVal)), int(maxVal), v)
        )
      );

    const sampleSdfIdx = (ix: any, iy: any, iz: any) => {
      const cx = clampIntToUint(ix, VOXEL_DIM_X - 1);
      const cy = clampIntToUint(iy, VOXEL_DIM_Y - 1);
      const cz = clampIntToUint(iz, VOXEL_DIM_Z - 1);
      const flat = cz.mul(uint(VOXEL_DIM_Y)).add(cy).mul(uint(VOXEL_DIM_X)).add(cx);
      return sdfRO3.element(flat);
    };

    const sampleSdfWorld = (wp: any) => {
      const uvw = wp.sub(u.uGridMin).mul(u.uInvGridSize);
      const gx = int(floor(uvw.x.mul(float(VOXEL_DIM_X))));
      const gy = int(floor(uvw.y.mul(float(VOXEL_DIM_Y))));
      const gz = int(floor(uvw.z.mul(float(VOXEL_DIM_Z))));
      return sampleSdfIdx(gx, gy, gz);
    };

    const c0 = RC3D_CASCADES[0];

    this.lightVoxelsCompute = Fn(() => {
      const idx = instanceIndex;
      If(idx.greaterThanEqual(uint(VOXEL_TOTAL_COUNT)), () => {
        return;
      });

      const ao = albedoOccRO3.element(idx);
      const occ = ao.w;
      const em = emissiveRO3.element(idx).xyz;

      If(occ.lessThan(0.5), () => {
        // Empty air voxel: still check if a nearby emissive light injects volumetric point radiance
        radRW3.element(idx).assign(vec4(em, float(0.0)));
        return;
      });

      const nx = uint(VOXEL_DIM_X);
      const ny = uint(VOXEL_DIM_Y);
      const vx = int(idx.mod(nx));
      const vy = int(idx.div(nx).mod(ny));
      const vz = int(idx.div(nx.mul(ny)));

      const worldPos = u.uGridMin.add(
        vec3(float(vx).add(0.5), float(vy).add(0.5), float(vz).add(0.5)).mul(u.uVoxelSize)
      );
      const albedo = ao.xyz;
      const minVox = min(u.uVoxelSize.x, min(u.uVoxelSize.y, u.uVoxelSize.z));

      // Recover smooth outward surface normal from 3D SDF gradient
      const gx = sampleSdfIdx(vx.add(int(1)), vy, vz).sub(sampleSdfIdx(vx.sub(int(1)), vy, vz));
      const gy = sampleSdfIdx(vx, vy.add(int(1)), vz).sub(sampleSdfIdx(vx, vy.sub(int(1)), vz));
      const gz = sampleSdfIdx(vx, vy, vz.add(int(1))).sub(sampleSdfIdx(vx, vy, vz.sub(int(1))));
      const grad = vec3(gx, gy, gz);
      const gradLen = length(grad);
      const surfN = select(gradLen.greaterThan(1e-4), grad.div(gradLen), vec3(0.0, 1.0, 0.0));

      // 1. Direct Sun illumination with 3D SDF shadow ray
      const sunDir = sky.uSunDir;
      const ndl = max(dot(surfN, sunDir), float(0.18)); // gentle wrap for thin voxel edges
      const sunVis = float(1.0).toVar();
      If(sky.uSunIntensity.greaterThan(0.01), () => {
        const t = minVox.mul(2.1).toVar();
        const maxT = max(u.uGridSize.x, u.uGridSize.z).mul(0.85);
        Loop(14, () => {
          const p = worldPos.add(surfN.mul(minVox.mul(0.9))).add(sunDir.mul(t));
          const uvw = p.sub(u.uGridMin).mul(u.uInvGridSize);
          const outOfBounds = uvw.x
            .lessThan(0.0)
            .or(uvw.x.greaterThan(1.0))
            .or(uvw.y.lessThan(0.0))
            .or(uvw.y.greaterThan(1.0))
            .or(uvw.z.lessThan(0.0))
            .or(uvw.z.greaterThan(1.0));
          If(outOfBounds, () => {
            Break();
          });
          const d = sampleSdfWorld(p);
          If(d.lessThan(minVox.mul(0.35)), () => {
            sunVis.assign(0.0);
            Break();
          });
          t.addAssign(max(d, minVox.mul(0.85)));
          If(t.greaterThan(maxT), () => {
            Break();
          });
        });
      });

      const directSun = albedo
        .mul(sky.uSunColor)
        .mul(sky.uSunIntensity)
        .mul(ndl)
        .mul(sunVis)
        .mul(0.55);

      // 2. Analytic dynamic night lights injected directly into lit voxel surface radiance
      const lightAccum = vec3(0.0).toVar();
      Loop({ start: uint(0), end: u.uLightCount, type: 'uint', condition: '<' }, ({ i }: any) => {
        const lBase = uint(i).mul(uint(LIGHT_VEC4_STRIDE));
        const l0 = lightRO3.element(lBase);
        const l1 = lightRO3.element(lBase.add(uint(1)));
        const l2 = lightRO3.element(lBase.add(uint(2)));
        const l3 = lightRO3.element(lBase.add(uint(3)));

        // Check contributeGI flag (bit 1 -> >= 2.0)
        If(l3.w.greaterThanEqual(1.5), () => {
          const lPos = l0.xyz.toVar();
          const lRange = l0.w;
          const lKind = l2.w;

          // For tube light, closest point on segment [l0.xyz, l2.xyz]
          If(lKind.greaterThan(1.5).and(lKind.lessThan(2.5)), () => {
            const seg = l2.xyz.sub(l0.xyz);
            const segLenSq = max(dot(seg, seg), float(1e-5));
            const proj = clamp(dot(worldPos.sub(l0.xyz), seg).div(segLenSq), 0.0, 1.0);
            lPos.assign(l0.xyz.add(seg.mul(proj)));
          });

          const toL = lPos.sub(worldPos);
          const distSq = dot(toL, toL);
          If(distSq.lessThan(lRange.mul(lRange)), () => {
            const dist = sqrt(max(distSq, float(0.08)));
            const lDir = toL.div(dist);
            const normDist = clamp(dist.div(max(lRange, float(0.01))), 0.0, 1.0);
            const distFalloff = max(float(1.0).sub(normDist.mul(normDist)), float(0.0));
            const atten = distFalloff.mul(distFalloff).div(distSq.add(0.45));

            const coneFactor = float(1.0).toVar();
            // Spot light cone attenuation
            If(lKind.greaterThan(0.5).and(lKind.lessThan(1.5)), () => {
              const spotCos = dot(lDir.negate(), l2.xyz);
              coneFactor.assign(
                clamp(spotCos.sub(l3.y).div(max(l3.x.sub(l3.y), float(0.01))), 0.0, 1.0)
              );
            });
            // Rect light forward hemisphere
            If(lKind.greaterThan(2.5), () => {
              coneFactor.assign(max(dot(lDir.negate(), l2.xyz), float(0.0)));
            });

            const lNdl = max(dot(surfN, lDir), float(0.25));
            lightAccum.addAssign(
              albedo.mul(l1.xyz).mul(l1.w).mul(atten).mul(coneFactor).mul(lNdl).mul(0.65)
            );
          });
        });
      });

      // 3. World-space reprojected multi-bounce feedback from previous-frame Cascade 0 L1 SH!
      //    Sampling via `uPrevGridMin`/`uPrevInvGridSize` prevents misaligned bounce flashes when scrolling.
      const prevUvw: any = worldPos.sub(u.uPrevGridMin).mul(u.uPrevInvGridSize);
      const prevInBounds = prevUvw.x
        .greaterThan(0.002)
        .and(prevUvw.x.lessThan(0.998))
        .and(prevUvw.y.greaterThan(0.002))
        .and(prevUvw.y.lessThan(0.998))
        .and(prevUvw.z.greaterThan(0.002))
        .and(prevUvw.z.lessThan(0.998));

      const multiBounce = vec3(0.0).toVar();
      If(prevInBounds, () => {
        const px = uint(clamp(floor(prevUvw.x.mul(float(c0.probesX))), 0.0, float(c0.probesX - 1)));
        const py = uint(clamp(floor(prevUvw.y.mul(float(c0.probesY))), 0.0, float(c0.probesY - 1)));
        const pz = uint(clamp(floor(prevUvw.z.mul(float(c0.probesZ))), 0.0, float(c0.probesZ - 1)));
        const shBase = pz
          .mul(uint(c0.probesY))
          .add(py)
          .mul(uint(c0.probesX))
          .add(px)
          .mul(uint(4));

        const sh0 = rcShRO3.element(shBase).xyz;
        const shX = rcShRO3.element(shBase.add(uint(1))).xyz;
        const shY = rcShRO3.element(shBase.add(uint(2))).xyz;
        const shZ = rcShRO3.element(shBase.add(uint(3))).xyz;

        const prevR = evaluateL1SHChannelTSL(sh0.x, vec3(shX.x, shY.x, shZ.x), surfN);
        const prevG = evaluateL1SHChannelTSL(sh0.y, vec3(shX.y, shY.y, shZ.y), surfN);
        const prevB = evaluateL1SHChannelTSL(sh0.z, vec3(shX.z, shY.z, shZ.z), surfN);
        // Provably contractive energy-conserving multi-bounce feedback (zero runaway white-out!)
        const safeAlbedo = min(albedo, vec3(0.82));
        const safePrev = min(vec3(prevR, prevG, prevB), vec3(3.0));
        multiBounce.assign(safeAlbedo.mul(safePrev).mul(u.uMultiBounceGain).mul(0.65));
      });

      const totalRad = directSun.add(lightAccum).add(em).add(multiBounce);
      radRW3.element(idx).assign(vec4(totalRad, float(1.0)));
    })().compute(VOXEL_TOTAL_COUNT);
  }

  public setWorldBounds(
    center: readonly [number, number, number],
    halfExtentXZ: number,
    heightY: number
  ): void {
    const sizeX = halfExtentXZ * 2;
    const sizeY = heightY;
    const sizeZ = halfExtentXZ * 2;
    (this.uniforms.uGridMin.value as THREE.Vector3).set(
      center[0] - halfExtentXZ,
      center[1] - heightY * 0.5,
      center[2] - halfExtentXZ
    );
    (this.uniforms.uGridSize.value as THREE.Vector3).set(sizeX, sizeY, sizeZ);
    (this.uniforms.uVoxelSize.value as THREE.Vector3).set(
      sizeX / VOXEL_DIM_X,
      sizeY / VOXEL_DIM_Y,
      sizeZ / VOXEL_DIM_Z
    );
    (this.uniforms.uInvGridSize.value as THREE.Vector3).set(1 / sizeX, 1 / sizeY, 1 / sizeZ);
  }
}
