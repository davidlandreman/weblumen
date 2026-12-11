import * as THREE from 'three';
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  clamp,
  convertToTexture,
  cos,
  dFdx,
  dFdy,
  diffuseColor,
  dot,
  exp,
  float,
  floor,
  fract,
  getScreenPosition,
  getViewPosition,
  int,
  length,
  max,
  metalness,
  min,
  mix,
  mrt,
  normalView,
  normalize,
  output,
  pass,
  pow,
  reflect,
  roughness,
  screenCoordinate,
  screenUV,
  select,
  sin,
  smoothstep,
  sqrt,
  storage,
  uint,
  uniform,
  vec2,
  vec3,
  vec4,
  velocity,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { smaa } from 'three/addons/tsl/display/SMAANode.js';
import type { StorageBufferAttribute } from 'three/webgpu';
import {
  MAX_LIGHTS_PER_TILE,
  MAX_LUMEN_LIGHTS,
  MAX_SCREEN_TILES_X,
  MAX_SCREEN_TILES_Y,
  VOXEL_DIM_X,
  VOXEL_DIM_Y,
  VOXEL_DIM_Z,
  VOXEL_TOTAL_COUNT,
  type LumenRenderMode,
  type LumenVizMode,
} from '../types.js';
import { RC3D_C0_PROBE_COUNT, RC3D_CASCADES, evaluateL1SHChannelTSL } from '../math/octahedral.js';
import { LIGHT_VEC4_STRIDE } from '../scene/LightRegistry.js';
import type { DynamicSkyUniforms } from '../sky/DynamicSky.js';
import type { WorldVolumeUniforms } from './WorldVoxelSDFPipeline.js';
import {
  createHairWboitPass,
  createSeparableSSSNode,
  type SeparableSSSNodeHandle,
  type SeparableSSSOptions,
} from './ScreenSpaceSSSNode.js';

export const LUMEN_RENDER_MODE_TO_INT: Record<LumenRenderMode, number> = {
  hybrid: 0,
  'screen-only': 1,
  'world-only': 2,
  off: 3,
};

export const LUMEN_VIZ_MODE_TO_INT: Record<LumenVizMode, number> = {
  final: 0,
  direct: 1,
  'rc-indirect': 2,
  'ss-near': 3,
  reflections: 4,
  'tiled-lights': 5,
  'sdf-voxels': 6,
  'sky-occlusion': 7,
  velocity: 8,
};

export interface HybridCompositeHandle {
  readonly scenePass: any;
  readonly transparentPass: any;
  readonly outputNode: any;
  readonly bloomNode: any;
  readonly sssHandle?: SeparableSSSNodeHandle;
  readonly uniforms: {
    readonly uProjMatrix: any;
    readonly uProjMatrixInv: any;
    readonly uCameraWorldMatrix: any;
    readonly uCameraViewMatrix: any;
    readonly uCameraPos: any;
    readonly uProjScaleX: any;
    readonly uTilesX: any;
    readonly uTilesY: any;
    readonly uRenderMode: any;
    readonly uVizMode: any;
    readonly uGiIntensity: any;
    readonly uReflectionIntensity: any;
    readonly uScreenSpaceStrength: any;
    readonly uDirectLightIntensity: any;
    readonly uUseSkyBackground: any;
    readonly uSsSteps: any;
    readonly uSsrSteps: any;
    readonly uSsrStepGrowth: any;
    readonly uWorldReflSteps: any;
    readonly uDirectShadowSteps: any;
    readonly uDirectContactShadowSteps: any;
    readonly uDirectContactShadowMaxDist: any;
    readonly uDirectContactShadowViewMaxDist: any;
    readonly uSunContactShadowSteps: any;
    readonly uSunContactShadowMaxDist: any;
    readonly uFrameIndex: any;
    readonly uFogMode: any;
    readonly uFogNear: any;
    readonly uFogFar: any;
    readonly uFogDensity: any;
    readonly uAutoExposureEnabled: any;
  };
}

const MAX_TOTAL_TILES = MAX_SCREEN_TILES_X * MAX_SCREEN_TILES_Y;

/**
 * Builds the unified TSL `PostProcessing` MRT Hybrid Composite node graph for WebLumen:
 *  - 4 lean HalfFloat MRT attachments (`output`, `albedoMetal`, `normalRough`, `velocity`) + depth
 *  - 7 read-only storage buffers (<= WebGPU 8-buffer limit!):
 *      1. `rcShBuffer` (Cascade 0 L1 SH + sky visibility)
 *      2. `voxelSdfBuffer` (exact 3D world SDF)
 *      3. `voxelRadianceBuffer` (lit multi-bounce 3D world radiance)
 *      4. `lightBuffer` (dynamic point/spot/tube/rect lights)
 *      5. `tileLightIndicesBuffer` (16x16 tile active light list)
 *      6. `tileLightCountsBuffer` (16x16 tile light count)
 *      7. `exposureBuffer` (1-element GPU eye-adaptation state)
 */
export function buildHybridCompositeGraph(
  scene: THREE.Scene,
  camera: THREE.PerspectiveCamera,
  buffers: {
    rcShBuffer: StorageBufferAttribute;
    voxelSdfBuffer: StorageBufferAttribute;
    voxelRadianceBuffer: StorageBufferAttribute;
    lightBuffer: StorageBufferAttribute;
    tileLightIndicesBuffer: StorageBufferAttribute;
    tileLightCountsBuffer: StorageBufferAttribute;
    exposureBuffer: StorageBufferAttribute;
  },
  worldUniforms: WorldVolumeUniforms,
  sky: DynamicSkyUniforms,
  bloomStrength = 0.22,
  sssOptions?: SeparableSSSOptions & { enabled?: boolean }
): HybridCompositeHandle {
  const scenePass = pass(scene, camera);
  // Render strictly opaque geometry into the 4-attachment G-buffer MRT (32 bytes/sample <= WebGPU limit)
  // so transparent overlays, glass, leaves, and grid lines never clobber opaque G-buffer channels!
  scenePass.transparent = false;
  scenePass.setMRT(
    mrt({
      output,
      albedoMetal: vec4(diffuseColor.rgb, metalness),
      normalRough: vec4(normalView.xyz, roughness),
      velocity,
    })
  );

  // Dedicated transparent overlay pass sharing the exact opaque depth buffer (zero extra depth pass)
  const transparentPass = pass(scene, camera, {
    depthTexture: scenePass.renderTarget.depthTexture,
  } as any);
  transparentPass.opaque = false;
  transparentPass.transparent = true;
  transparentPass.autoClearDepth = false;
  transparentPass.autoClearStencil = false;
  transparentPass.autoClearColor = true;

  const tmpClearColor = new THREE.Color();
  const origTransparentUpdateBefore = transparentPass.updateBefore.bind(transparentPass);
  transparentPass.updateBefore = (frame: any) => {
    const renderer = frame.renderer;
    const prevBg = scene.background;
    renderer.getClearColor(tmpClearColor);
    const prevClearAlpha = renderer.getClearAlpha();
    scene.background = null;
    renderer.setClearColor(0x000000, 0);
    try {
      return origTransparentUpdateBefore(frame);
    } finally {
      scene.background = prevBg;
      renderer.setClearColor(tmpClearColor, prevClearAlpha);
    }
  };

  const beautyTex = scenePass.getTextureNode('output');
  const albedoMetalTex = scenePass.getTextureNode('albedoMetal');
  const normalRoughTex = scenePass.getTextureNode('normalRough');
  const velocityTex = scenePass.getTextureNode('velocity');
  const depthTex = scenePass.getTextureNode('depth');
  const transparentTex = transparentPass.getTextureNode('output');

  // Single-pass exact log-transmittance WBOIT hair pass (renders silky translucent strands over WebLumen GI!)
  const hairOit = createHairWboitPass(
    scene,
    camera,
    scenePass.renderTarget.depthTexture,
    transparentPass,
  );

  // 6 read-only storage buffers (comfortably <= WebGPU's 8-storage-buffer-per-stage limit!)
  const rcShRO = storage(buffers.rcShBuffer, 'vec4', RC3D_C0_PROBE_COUNT * 4).toReadOnly();
  const sdfRO = storage(buffers.voxelSdfBuffer, 'float', VOXEL_TOTAL_COUNT).toReadOnly();
  const radRO = storage(buffers.voxelRadianceBuffer, 'vec4', VOXEL_TOTAL_COUNT).toReadOnly();
  const lightRO = storage(
    buffers.lightBuffer,
    'vec4',
    MAX_LUMEN_LIGHTS * LIGHT_VEC4_STRIDE
  ).toReadOnly();
  const tileIndicesRO = storage(
    buffers.tileLightIndicesBuffer,
    'uint',
    MAX_TOTAL_TILES * MAX_LIGHTS_PER_TILE
  ).toReadOnly();
  const tileCountsRO = storage(buffers.tileLightCountsBuffer, 'uint', MAX_TOTAL_TILES).toReadOnly();
  const exposureRO = storage(buffers.exposureBuffer, 'vec4', 1).toReadOnly();

  const uniforms = {
    uProjMatrix: uniform(new THREE.Matrix4()),
    uProjMatrixInv: uniform(new THREE.Matrix4()),
    uCameraWorldMatrix: uniform(new THREE.Matrix4()),
    uCameraViewMatrix: uniform(new THREE.Matrix4()),
    uCameraPos: uniform(new THREE.Vector3()),
    uProjScaleX: uniform(1.5),
    uTilesX: uniform(80, 'uint'),
    uTilesY: uniform(45, 'uint'),
    uRenderMode: uniform(0, 'uint'),
    uVizMode: uniform(0, 'uint'),
    uGiIntensity: uniform(1.0),
    uReflectionIntensity: uniform(1.0),
    uScreenSpaceStrength: uniform(0.85),
    uDirectLightIntensity: uniform(1.0),
    uUseSkyBackground: uniform(1.0),
    uSsSteps: uniform(6, 'uint'),
    uSsrSteps: uniform(20, 'uint'),
    uSsrStepGrowth: uniform(1.21),
    uWorldReflSteps: uniform(18, 'uint'),
    uDirectShadowSteps: uniform(8, 'uint'),
    uDirectContactShadowSteps: uniform(4, 'uint'),
    uDirectContactShadowMaxDist: uniform(8.5),
    uDirectContactShadowViewMaxDist: uniform(36.0),
    uSunContactShadowSteps: uniform(10, 'uint'),
    uSunContactShadowMaxDist: uniform(85.0),
    uFrameIndex: uniform(0, 'uint'),
    uFogMode: uniform(0, 'uint'),
    uFogNear: uniform(260.0),
    uFogFar: uniform(780.0),
    uFogDensity: uniform(0.0),
    uAutoExposureEnabled: uniform(1.0),
  };

  const u = worldUniforms;
  const c0 = RC3D_CASCADES[0];

  // Helper: map world pos -> flat voxel index (clamped)
  const sampleVoxelIdx = (wp: any) => {
    const uvw: any = wp.sub(u.uGridMin).mul(u.uInvGridSize);
    const gx = uint(clamp(floor(uvw.x.mul(float(VOXEL_DIM_X))), 0.0, float(VOXEL_DIM_X - 1)));
    const gy = uint(clamp(floor(uvw.y.mul(float(VOXEL_DIM_Y))), 0.0, float(VOXEL_DIM_Y - 1)));
    const gz = uint(clamp(floor(uvw.z.mul(float(VOXEL_DIM_Z))), 0.0, float(VOXEL_DIM_Z - 1)));
    return gz.mul(uint(VOXEL_DIM_Y)).add(gy).mul(uint(VOXEL_DIM_X)).add(gx);
  };

  const clampIntToUint = (v: any, maxVal: number) => uint(clamp(float(v), 0.0, float(maxVal)));

  // Helper: fetch exact voxel SDF at integer coordinate (clamped)
  const fetchSdfInt = (ix: any, iy: any, iz: any) => {
    const cx = clampIntToUint(ix, VOXEL_DIM_X - 1);
    const cy = clampIntToUint(iy, VOXEL_DIM_Y - 1);
    const cz = clampIntToUint(iz, VOXEL_DIM_Z - 1);
    const flat = cz.mul(uint(VOXEL_DIM_Y)).add(cy).mul(uint(VOXEL_DIM_X)).add(cx);
    return sdfRO.element(flat);
  };

  // Smooth trilinearly interpolated 3D SDF lookup (eliminates discrete voxel stair-stepping in soft shadows!)
  const sampleTrilinearSdf = (wp: any) => {
    const uvw: any = clamp(wp.sub(u.uGridMin).mul(u.uInvGridSize), vec3(0.0), vec3(1.0));
    const fx = uvw.x.mul(float(VOXEL_DIM_X)).sub(0.5);
    const fy = uvw.y.mul(float(VOXEL_DIM_Y)).sub(0.5);
    const fz = uvw.z.mul(float(VOXEL_DIM_Z)).sub(0.5);
    const ix = int(floor(fx));
    const iy = int(floor(fy));
    const iz = int(floor(fz));
    const tx = clamp(fract(fx), 0.0, 1.0);
    const ty = clamp(fract(fy), 0.0, 1.0);
    const tz = clamp(fract(fz), 0.0, 1.0);

    const d000 = fetchSdfInt(ix, iy, iz);
    const d100 = fetchSdfInt(ix.add(int(1)), iy, iz);
    const d010 = fetchSdfInt(ix, iy.add(int(1)), iz);
    const d110 = fetchSdfInt(ix.add(int(1)), iy.add(int(1)), iz);
    const d001 = fetchSdfInt(ix, iy, iz.add(int(1)));
    const d101 = fetchSdfInt(ix.add(int(1)), iy, iz.add(int(1)));
    const d011 = fetchSdfInt(ix, iy.add(int(1)), iz.add(int(1)));
    const d111 = fetchSdfInt(ix.add(int(1)), iy.add(int(1)), iz.add(int(1)));

    const x00 = mix(d000, d100, tx);
    const x10 = mix(d010, d110, tx);
    const x01 = mix(d001, d101, tx);
    const x11 = mix(d011, d111, tx);
    return mix(mix(x00, x10, ty), mix(x01, x11, ty), tz);
  };

  // Smooth trilinearly interpolated 3D voxel radiance (eliminates blocky voxel jumps on moving objects!)
  const fetchRadInt = (ix: any, iy: any, iz: any) => {
    const cx = clampIntToUint(ix, VOXEL_DIM_X - 1);
    const cy = clampIntToUint(iy, VOXEL_DIM_Y - 1);
    const cz = clampIntToUint(iz, VOXEL_DIM_Z - 1);
    const flat = cz.mul(uint(VOXEL_DIM_Y)).add(cy).mul(uint(VOXEL_DIM_X)).add(cx);
    return radRO.element(flat);
  };

  const sampleTrilinearRadiance = (wp: any) => {
    const uvw: any = clamp(wp.sub(u.uGridMin).mul(u.uInvGridSize), vec3(0.0), vec3(1.0));
    const fx = uvw.x.mul(float(VOXEL_DIM_X)).sub(0.5);
    const fy = uvw.y.mul(float(VOXEL_DIM_Y)).sub(0.5);
    const fz = uvw.z.mul(float(VOXEL_DIM_Z)).sub(0.5);
    const ix = int(floor(fx));
    const iy = int(floor(fy));
    const iz = int(floor(fz));
    const tx = clamp(fract(fx), 0.0, 1.0);
    const ty = clamp(fract(fy), 0.0, 1.0);
    const tz = clamp(fract(fz), 0.0, 1.0);

    const r000 = fetchRadInt(ix, iy, iz);
    const r100 = fetchRadInt(ix.add(int(1)), iy, iz);
    const r010 = fetchRadInt(ix, iy.add(int(1)), iz);
    const r110 = fetchRadInt(ix.add(int(1)), iy.add(int(1)), iz);
    const r001 = fetchRadInt(ix, iy, iz.add(int(1)));
    const r101 = fetchRadInt(ix.add(int(1)), iy, iz.add(int(1)));
    const r011 = fetchRadInt(ix, iy.add(int(1)), iz.add(int(1)));
    const r111 = fetchRadInt(ix.add(int(1)), iy.add(int(1)), iz.add(int(1)));

    const x00 = mix(r000, r100, tx);
    const x10 = mix(r010, r110, tx);
    const x01 = mix(r001, r101, tx);
    const x11 = mix(r011, r111, tx);
    const blended = mix(mix(x00, x10, ty), mix(x01, x11, ty), tz);
    // Normalize by occupancy weight so air voxels don't darken surface radiance
    return vec4(blended.xyz.div(max(blended.w, float(0.15))), blended.w);
  };

  // Helper: visibility-weighted trilinear sample of Cascade 0 L1 SH (all 4 slots together),
  // automatically excluding probes trapped inside solid buildings (`probeValid` in shX.w)
  // so exterior walls never suffer dark probe-inside-geometry leaking!
  const sampleWeightedShAll = (wp: any) => {
    const uvw: any = clamp(wp.sub(u.uGridMin).mul(u.uInvGridSize), vec3(0.0), vec3(1.0));
    const fx = uvw.x.mul(float(c0.probesX)).sub(0.5);
    const fy = uvw.y.mul(float(c0.probesY)).sub(0.5);
    const fz = uvw.z.mul(float(c0.probesZ)).sub(0.5);
    const ix = int(floor(fx));
    const iy = int(floor(fy));
    const iz = int(floor(fz));
    const tx = clamp(fract(fx), 0.0, 1.0);
    const ty = clamp(fract(fy), 0.0, 1.0);
    const tz = clamp(fract(fz), 0.0, 1.0);
    const ox = float(1.0).sub(tx);
    const oy = float(1.0).sub(ty);
    const oz = float(1.0).sub(tz);

    const sh0Sum = vec4(0.0).toVar();
    const shXSum = vec3(0.0).toVar();
    const shYSum = vec3(0.0).toVar();
    const shZSum = vec3(0.0).toVar();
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
      const ux = clampIntToUint(cx, c0.probesX - 1);
      const uy = clampIntToUint(cy, c0.probesY - 1);
      const uz = clampIntToUint(cz, c0.probesZ - 1);
      const baseIdx = uz.mul(uint(c0.probesY)).add(uy).mul(uint(c0.probesX)).add(ux).mul(uint(4));
      const s1 = rcShRO.element(baseIdx.add(uint(1)));
      const validW = mix(float(0.015), float(1.0), clamp(s1.w, 0.0, 1.0));
      const w = triW.mul(validW);
      sh0Sum.addAssign(rcShRO.element(baseIdx).mul(w));
      shXSum.addAssign(s1.xyz.mul(w));
      shYSum.addAssign(rcShRO.element(baseIdx.add(uint(2))).xyz.mul(w));
      shZSum.addAssign(rcShRO.element(baseIdx.add(uint(3))).xyz.mul(w));
      wSum.addAssign(w);
    }

    const invW = float(1.0).div(wSum);
    return {
      sh0v: sh0Sum.mul(invW),
      shXv: shXSum.mul(invW),
      shYv: shYSum.mul(invW),
      shZv: shZSum.mul(invW),
    };
  };

  // Helper: Band-free continuous normalized-segment 3D SDF cone shadow from `origin` to `light`
  // Samples are spaced continuously across [0..1] of the segment so no sample ever pops in/out
  // with distance (eliminating concentric step rings and near-light circular cutoffs completely!).
  const traceSdfSoftShadow = Fn(([origin, dir, maxDist]: [any, any, any]) => {
    const minVox = min(u.uVoxelSize.x, min(u.uVoxelSize.y, u.uVoxelSize.z));
    // Smoothly ramp shadows in only when light is far enough away that an occluder can fit between
    const distEnable = smoothstep(minVox.mul(1.6), minVox.mul(3.6), maxDist);
    const startT = minVox.mul(0.85);
    const endT = max(maxDist.sub(minVox.mul(1.15)), startT.add(0.01));
    const span = max(endT.sub(startT), float(0.01));

    const fSteps = max(float(uniforms.uDirectShadowSteps), float(4.0));
    const transmittance = float(1.0).toVar();

    Loop({ start: uint(0), end: uniforms.uDirectShadowSteps, type: 'uint', condition: '<' }, ({ i }: any) => {
      const uFrac = float(i).add(0.5).div(fSteps);
      const t = startT.add(span.mul(uFrac));
      const p = origin.add(dir.mul(t));

      const uvw = p.sub(u.uGridMin).mul(u.uInvGridSize);
      const inBounds = uvw.x
        .greaterThan(0.0)
        .and(uvw.x.lessThan(1.0))
        .and(uvw.y.greaterThan(0.0))
        .and(uvw.y.lessThan(1.0))
        .and(uvw.z.greaterThan(0.0))
        .and(uvw.z.lessThan(1.0));

      If(inBounds, () => {
        const d = sampleTrilinearSdf(p);
        // Smooth cone radius grows softly with distance from the surface, capped so grazing beams
        // (e.g. headlights skimming flat ground) never self-shadow against the receiver's own voxel layer
        const coneR = min(
          max(minVox.mul(0.55), min(t, maxDist.sub(t)).mul(0.24)),
          minVox.mul(0.95)
        );
        // Fade gently at both ends so the receiver wall & light fixture never self-occlude
        const endFade = smoothstep(0.0, 0.24, uFrac).mul(
          float(1.0).sub(smoothstep(0.72, 1.0, uFrac))
        );
        // Continuous smooth occlusion inside the cone (0 = blocked, 1 = clear)
        const clearFactor = smoothstep(minVox.mul(0.18), minVox.mul(0.18).add(coneR), d);
        const occ = float(1.0).sub(clearFactor).mul(endFade);
        // Smooth optical absorption across the segment (C-infinity smooth, zero step lines!)
        const stepAbsorption = clamp(occ.mul(float(3.8).div(fSteps)), 0.0, 0.85);
        transmittance.mulAssign(float(1.0).sub(stepAbsorption));
      });
    });

    const shadow = mix(float(1.0), clamp(transmittance, 0.06, 1.0), distEnable);
    return shadow;
  });

  // Helper: World-space smooth trilinear 3D SDF reflection ray trace with isosurface refinement
  // (eliminates topographic contour swirls when SSR falls back to off-screen world reflections!)
  const traceWorldReflection = Fn(([origin, dir, maxSteps]: [any, any, any]) => {
    const minVox = min(u.uVoxelSize.x, min(u.uVoxelSize.y, u.uVoxelSize.z));
    const hitIso = minVox.mul(0.34);
    const prevT = minVox.mul(1.0).toVar();
    const prevD = float(100.0).toVar();
    const t = minVox.mul(1.6).toVar();
    const maxT = length(u.uGridSize).mul(1.1);
    const outCol = sky.evaluateSkyNode(dir, true).toVar();

    Loop({ start: uint(0), end: maxSteps, type: 'uint', condition: '<' }, () => {
      If(t.greaterThan(maxT), () => {
        Break();
      });
      const p = origin.add(dir.mul(t));
      const uvw = p.sub(u.uGridMin).mul(u.uInvGridSize);
      const outB = uvw.x
        .lessThan(0.0)
        .or(uvw.x.greaterThan(1.0))
        .or(uvw.y.lessThan(0.0))
        .or(uvw.y.greaterThan(1.0))
        .or(uvw.z.lessThan(0.0))
        .or(uvw.z.greaterThan(1.0));
      If(outB, () => {
        Break();
      });

      const d = sampleTrilinearSdf(p);
      // Require the ray to be approaching the surface (d < prevD) so horizontal rays grazing
      // parallel above the ground/curbs never falsely collide with ground voxel padding!
      const isApproaching = d.lessThan(prevD.sub(0.015)).or(d.lessThan(minVox.mul(0.1)));
      If(d.lessThan(hitIso).and(isApproaching), () => {
        // 3-step bisection lands smoothly on the exact SDF isosurface (zero contour rings!)
        const lo = prevT.toVar();
        const hi = t.toVar();
        Loop(3, () => {
          const mid = lo.add(hi).mul(0.5);
          const mD = sampleTrilinearSdf(origin.add(dir.mul(mid)));
          If(mD.lessThan(hitIso), () => {
            hi.assign(mid);
          }).Else(() => {
            lo.assign(mid);
          });
        });
        const hitP = origin.add(dir.mul(hi));
        const vRad = sampleTrilinearRadiance(hitP);
        If(vRad.w.greaterThan(0.14), () => {
          outCol.assign(vRad.xyz);
          Break();
        });
      });
      prevT.assign(t);
      prevD.assign(d);
      t.addAssign(max(d.sub(hitIso).mul(0.85), minVox.mul(0.55)));
    });
    return outCol;
  });

  // Main unified Hybrid Lumen Composite shader
  const compositeNode = Fn(() => {
    const uvCoord = screenUV;
    const beauty = beautyTex.sample(uvCoord);
    const depth = depthTex.sample(uvCoord).r;

    // Evaluate screen-space normal derivatives in uniform control flow (WGSL requirement)
    // for Kaplanyan/UE5 specular anti-aliasing along sharp 1px box edges & silhouettes
    const nrTop = normalRoughTex.sample(uvCoord);
    const dNdx = dFdx(nrTop.xyz);
    const dNdy = dFdy(nrTop.xyz);
    const normalVar = dot(dNdx, dNdx).add(dot(dNdy, dNdy));
    const edgeSmooth = float(1.0).div(float(1.0).add(normalVar.mul(3.5)));

    // True hardware framebuffer pixel IGN (eliminates Retina Moiré / interlacing patterns)
    const ign = fract(
      float(52.9829189).mul(fract(dot(screenCoordinate.xy, vec2(0.06711056, 0.00583715))))
    );

    const outColor = beauty.rgb.toVar();
    const isSky = depth.greaterThanEqual(0.9999);

    // Background sky evaluation
    If(isSky, () => {
      const viewFar = getViewPosition(uvCoord, float(0.999), uniforms.uProjMatrixInv);
      const worldRay = normalize(uniforms.uCameraWorldMatrix.mul(vec4(viewFar, float(0.0))).xyz);
      const dynSky = sky.evaluateSkyNode(worldRay, true);
      const bg = mix(beauty.rgb, dynSky, uniforms.uUseSkyBackground);

      If(uniforms.uVizMode.equal(uint(0)), () => {
        outColor.assign(bg);
      }).ElseIf(uniforms.uVizMode.equal(uint(1)), () => {
        outColor.assign(beauty.rgb);
      }).ElseIf(uniforms.uVizMode.equal(uint(6)), () => {
        // SDF Voxel visualizer works even on sky rays so you can inspect the entire 3D volume!
        const sdfVis = traceWorldReflection(uniforms.uCameraPos, worldRay, uint(36));
        outColor.assign(sdfVis);
      }).ElseIf(uniforms.uVizMode.equal(uint(7)), () => {
        outColor.assign(vec3(1.0));
      }).Else(() => {
        outColor.assign(vec3(0.0));
      });
    }).Else(() => {
      // Unpack G-buffer MRTs
      const am = albedoMetalTex.sample(uvCoord);
      const nr = normalRoughTex.sample(uvCoord);
      const vel = velocityTex.sample(uvCoord).xy;

      // Three.js PBR materials always write Roughness >= 0.045 and a unit view normal.
      // Unlit materials (MeshBasicMaterial, LineBasicMaterial / GridHelper, overlays, heatmaps)
      // leave Roughness = 0.0 (or zero normal) -> pass beauty through cleanly with zero NaN/SSR!
      const nLenSq = dot(nr.xyz, nr.xyz);
      const isUnlit = nLenSq.lessThan(1e-4).or(nr.a.lessThan(0.01));

      If(isUnlit, () => {
        const vizU = uniforms.uVizMode;
        If(vizU.equal(uint(0)).or(vizU.equal(uint(1))), () => {
          outColor.assign(beauty.rgb);
        }).ElseIf(vizU.equal(uint(8)), () => {
          outColor.assign(vec3(abs(vel.x).mul(18.0), abs(vel.y).mul(18.0), float(0.08)));
        }).Else(() => {
          outColor.assign(vec3(0.0));
        });
      }).Else(() => {
        const albedo = am.rgb;
        const metal = clamp(am.a, 0.0, 1.0);
        const rawRough = clamp(nr.a, 0.04, 1.0);
        // Specular AA: widen roughness strictly on sharp 1px edges/creases (0 impact on flat surfaces)
        const rough = sqrt(
          clamp(rawRough.mul(rawRough).add(min(normalVar.mul(0.45), float(0.28))), 0.002, 1.0)
        );
        const viewN = normalize(nr.xyz);

        const viewPos = getViewPosition(uvCoord, depth, uniforms.uProjMatrixInv);
        const worldPos = uniforms.uCameraWorldMatrix.mul(vec4(viewPos, float(1.0))).xyz;
        const worldN = normalize(uniforms.uCameraWorldMatrix.mul(vec4(viewN, float(0.0))).xyz);
        const viewDirW = normalize(uniforms.uCameraPos.sub(worldPos));
        const viewDirV = normalize(viewPos.negate());

        // Match Three.js scene.fog attenuation so distant fogged objects never glow through fog
        const viewDistFog = length(viewPos);
        const linFog = clamp(
          viewDistFog.sub(uniforms.uFogNear).div(max(uniforms.uFogFar.sub(uniforms.uFogNear), float(0.001))),
          0.0,
          1.0
        );
        const dFog = uniforms.uFogDensity.mul(viewDistFog);
        const expFog = float(1.0).sub(exp(dFog.mul(dFog).negate()));
        const fogFactor = select(
          uniforms.uFogMode.equal(uint(1)),
          linFog,
          select(uniforms.uFogMode.equal(uint(2)), expFog, float(0.0))
        );
        const fogTrans = float(1.0).sub(fogFactor);

      const mode = uniforms.uRenderMode;
      const useWorld = mode.equal(uint(0)).or(mode.equal(uint(2)));
      const useScreen = mode.equal(uint(0)).or(mode.equal(uint(1)));
      const isOff = mode.equal(uint(3));

      const minVox = min(u.uVoxelSize.x, min(u.uVoxelSize.y, u.uVoxelSize.z));
      const biasedWorldPos = worldPos.add(worldN.mul(minVox.mul(0.85)));

      // --- 1. World-Space 3D Radiance Cascades (L1 SH Diffuse GI + Sky Visibility) ---
      const rcIrradiance = vec3(0.0).toVar();
      const skyVisibility = float(1.0).toVar();

      If(useWorld, () => {
        const { sh0v, shXv, shYv, shZv } = sampleWeightedShAll(biasedWorldPos);

        const rIr = evaluateL1SHChannelTSL(sh0v.x, vec3(shXv.x, shYv.x, shZv.x), worldN);
        const gIr = evaluateL1SHChannelTSL(sh0v.y, vec3(shXv.y, shYv.y, shZv.y), worldN);
        const bIr = evaluateL1SHChannelTSL(sh0v.z, vec3(shXv.z, shYv.z, shZv.z), worldN);

        // Smooth fade to open-sky hemisphere irradiance outside the world volume box
        // (averages horizon + zenith so shadows stay natural airy daylight instead of cobalt blue!)
        const uvwCheck = worldPos.sub(u.uGridMin).mul(u.uInvGridSize);
        const edgeDist = min(
          min(uvwCheck.x, float(1.0).sub(uvwCheck.x)),
          min(
            min(uvwCheck.y, float(1.0).sub(uvwCheck.y)),
            min(uvwCheck.z, float(1.0).sub(uvwCheck.z))
          )
        );
        const insideWeight = smoothstep(0.0, 0.24, edgeDist);
        const horizDir = normalize(vec3(worldN.x, float(0.22), worldN.z));
        const fallbackSky = mix(
          sky.evaluateSkyNode(horizDir, false),
          sky.evaluateSkyNode(vec3(0.0, 1.0, 0.0), false),
          float(0.44)
        ).mul(0.74);

        rcIrradiance.assign(mix(fallbackSky, vec3(rIr, gIr, bIr), insideWeight));
        skyVisibility.assign(mix(float(1.0), sh0v.w, insideWeight));
      });

      // --- 2. Dual-Scale Screen-Space AO (Tight 0.42m Contact + 2.6m Crevice) + Contact Shadows + 1-Bounce GI ---
      const ssAo = float(1.0).toVar();
      const ssGi = vec3(0.0).toVar();
      const contactShadow = float(1.0).toVar();

      If(useScreen.and(uniforms.uScreenSpaceStrength.greaterThan(0.001)), () => {
        const projScale = uniforms.uProjScaleX; // 1 / tan(fovX/2)
        const invDepthV = float(1.0).div(max(viewPos.z.negate(), float(0.5)));

        // 2a. Tight Contact AO (0.42 m world radius): grounds curbs, car tires, window trims & brackets
        const tightOcc = float(0.0).toVar();
        const tightWeightSum = float(0.001).toVar();
        const tightRadiusWorld = float(0.42);
        const tightUvRadius = clamp(tightRadiusWorld.mul(projScale).mul(invDepthV), 0.0025, 0.022);

        Loop(5, ({ i }) => {
          const fi = float(i);
          const angle = fi.add(ign.mul(1.7)).div(float(5.0)).mul(6.2831853);
          const radial = fi.add(0.45).div(float(5.0));
          const sampleUv = uvCoord.add(vec2(cos(angle), sin(angle)).mul(tightUvRadius).mul(radial));
          const inScreen = sampleUv.x
            .greaterThan(0.002)
            .and(sampleUv.x.lessThan(0.998))
            .and(sampleUv.y.greaterThan(0.002))
            .and(sampleUv.y.lessThan(0.998));
          If(inScreen, () => {
            const sDepth = depthTex.sample(sampleUv).r;
            If(sDepth.lessThan(0.9999), () => {
              const sViewPos = getViewPosition(sampleUv, sDepth, uniforms.uProjMatrixInv);
              const diff = sViewPos.sub(viewPos);
              const dist = length(diff);
              const rangeAtten = float(1.0).sub(clamp(dist.div(tightRadiusWorld), 0.0, 1.0));
              If(dist.greaterThan(0.015).and(rangeAtten.greaterThan(0.0)), () => {
                const nds = max(dot(viewN, diff.div(dist)).sub(0.14), float(0.0));
                tightOcc.addAssign(nds.mul(rangeAtten));
              });
            });
            tightWeightSum.addAssign(1.0);
          });
        });

        // 2b. Medium Architectural Crevice AO (2.6 m radius) + 1-Bounce Screen-Space GI
        const occAccum = float(0.0).toVar();
        const giAccum = vec3(0.0).toVar();
        const sampleWeightSum = float(0.001).toVar();
        const ssRadiusWorld = float(2.6);
        const baseUvRadius = clamp(ssRadiusWorld.mul(projScale).mul(invDepthV), 0.006, 0.075);

        Loop({ start: uint(0), end: uniforms.uSsSteps, type: 'uint', condition: '<' }, ({ i }) => {
          const fi = float(i);
          const fTotal = max(float(uniforms.uSsSteps), float(1.0));
          const angle = fi.add(ign).div(fTotal).mul(6.2831853);
          const radial = fi.add(0.5).div(fTotal);
          const dir2 = vec2(cos(angle), sin(angle));
          const sampleUv = uvCoord.add(dir2.mul(baseUvRadius).mul(radial));

          const inScreen = sampleUv.x
            .greaterThan(0.002)
            .and(sampleUv.x.lessThan(0.998))
            .and(sampleUv.y.greaterThan(0.002))
            .and(sampleUv.y.lessThan(0.998));

          If(inScreen, () => {
            const sDepth = depthTex.sample(sampleUv).r;
            If(sDepth.lessThan(0.9999), () => {
              const sViewPos = getViewPosition(sampleUv, sDepth, uniforms.uProjMatrixInv);
              const diff = sViewPos.sub(viewPos);
              const dist = length(diff);
              const rangeAtten = float(1.0).sub(clamp(dist.div(ssRadiusWorld), 0.0, 1.0));
              If(dist.greaterThan(0.04).and(rangeAtten.greaterThan(0.0)), () => {
                const sampleDir = diff.div(dist);
                const nds = max(dot(viewN, sampleDir).sub(0.08), float(0.0));
                occAccum.addAssign(nds.mul(rangeAtten));

                // Screen-space 1-bounce radiance from nearby bright/emissive surfaces!
                const sColor = beautyTex.sample(sampleUv).rgb;
                giAccum.addAssign(sColor.mul(nds).mul(rangeAtten).mul(0.85));
              });
            });
            sampleWeightSum.addAssign(1.0);
          });
        });

        const rawTight = clamp(tightOcc.div(tightWeightSum).mul(2.15), 0.0, 0.8);
        const rawWide = clamp(occAccum.div(sampleWeightSum).mul(1.85), 0.0, 0.9);
        const tightAo = float(1.0).sub(rawTight.mul(uniforms.uScreenSpaceStrength).mul(0.85));
        const wideAo = float(1.0).sub(rawWide.mul(uniforms.uScreenSpaceStrength));
        ssAo.assign(clamp(tightAo.mul(wideAo), 0.16, 1.0));
        ssGi.assign(giAccum.div(sampleWeightSum).mul(uniforms.uScreenSpaceStrength));

        // 2c. Screen-Space Sun Contact Shadows (near-field depth raymarch toward sun)
        //     Captures razor-crisp 2cm-1.65m grounding on pole bases, curbs, feet, bikes & window reveals!
        //     Skipped at night (faint moonlight < 0.55) or when uSunContactShadowSteps == 0.
        const sunNdl = dot(worldN, sky.uSunDir);
        const wantsContact = uniforms.uSunContactShadowSteps
          .greaterThan(uint(0))
          .and(sky.uSunIntensity.greaterThan(0.55))
          .and(sunNdl.greaterThan(0.04))
          .and(viewDistFog.lessThan(uniforms.uSunContactShadowMaxDist));
        If(wantsContact, () => {
          const sunDirV = normalize(uniforms.uCameraViewMatrix.mul(vec4(sky.uSunDir, float(0.0))).xyz);
          const nearBias = max(float(0.018), viewDistFog.mul(0.0012));
          const rayStartV = viewPos.add(viewN.mul(nearBias));
          const maxContactHit = float(0.0).toVar();
          const reachM = mix(float(1.65), float(1.15), smoothstep(14.0, 48.0, viewDistFog));
          const fSunSteps = max(float(uniforms.uSunContactShadowSteps), float(1.0));
          Loop(
            { start: uint(0), end: uniforms.uSunContactShadowSteps, type: 'uint', condition: '<' },
            ({ i }: any) => {
              const frac = float(i).add(0.3).add(ign.mul(0.55)).div(fSunSteps);
              const t = float(0.028).add(frac.mul(frac).mul(reachM));
              const pView = rayStartV.add(sunDirV.mul(t));
              // Guard against projecting rays behind the camera near plane when sun is behind camera
              If(pView.z.lessThan(-0.15), () => {
                const pUv = getScreenPosition(pView, uniforms.uProjMatrix);
                const inBounds = pUv.x
                  .greaterThan(0.002)
                  .and(pUv.x.lessThan(0.998))
                  .and(pUv.y.greaterThan(0.002))
                  .and(pUv.y.lessThan(0.998));
                If(inBounds, () => {
                  const sDepth = depthTex.sample(pUv).r;
                  If(sDepth.lessThan(0.9999), () => {
                    const hitView = getViewPosition(pUv, sDepth, uniforms.uProjMatrixInv);
                    const zDiff = hitView.z.sub(pView.z);
                    const zLo = max(float(0.016), viewDistFog.mul(0.0011)).add(t.mul(0.01));
                    const thickness = max(float(0.14), t.mul(0.54));
                    const hitWeight = smoothstep(zLo, zLo.mul(2.5), zDiff).mul(
                      float(1.0).sub(smoothstep(thickness.mul(0.45), thickness, zDiff))
                    );
                    const endFade = float(1.0).sub(smoothstep(0.62, 1.0, frac));
                    maxContactHit.assign(max(maxContactHit, hitWeight.mul(endFade)));
                  });
                });
              });
            }
          );
          const sunFadeStart = uniforms.uSunContactShadowMaxDist.mul(0.4);
          const distFade = float(1.0).sub(
            smoothstep(sunFadeStart, uniforms.uSunContactShadowMaxDist, viewDistFog)
          );
          const grazingFade = smoothstep(0.04, 0.2, sunNdl);
          const closeBoost = mix(float(0.78), float(0.64), smoothstep(14.0, 42.0, viewDistFog));
          const shadowStrength = maxContactHit.mul(distFade).mul(grazingFade).mul(closeBoost);
          contactShadow.assign(float(1.0).sub(shadowStrength));
        });
      });

      // --- 3. Hybrid Glossy Reflections (SSR -> World 3D SDF Trace -> Dynamic Sky) ---
      const reflRadiance = vec3(0.0).toVar();
      const reflDirW = reflect(viewDirW.negate(), worldN);
      const reflDirV = reflect(viewDirV.negate(), viewN);
      const f0 = mix(vec3(0.04), albedo, metal);
      const ndv = max(dot(worldN, viewDirW), float(0.045));
      // Roughness-attenuated Schlick Fresnel (Lagarde / Frostbite PBR):
      // Prevents matte concrete, brick & asphalt from turning into glossy grazing sky mirrors
      // while preserving crisp Fresnel sheen on car clearcoat, glass & wet puddles!
      const maxFresnel = max(vec3(float(1.0).sub(rough)), f0);
      const omNdv = clamp(float(1.0).sub(ndv), 0.0, 1.0);
      const omNdv2 = omNdv.mul(omNdv);
      const fresnel = f0.add(
        maxFresnel
          .sub(f0)
          .mul(omNdv2.mul(omNdv2).mul(omNdv))
          .mul(edgeSmooth)
      );
      const matteCut = float(1.0).sub(smoothstep(0.45, 0.92, rough));
      const oneMinusRough = clamp(float(1.0).sub(rough), 0.0, 1.0);
      const glossWeight = oneMinusRough
        .mul(oneMinusRough)
        .mul(mix(float(0.18), float(1.0), matteCut))
        .mul(mix(float(0.35), float(1.0), edgeSmooth));

      If(isOff.not().and(uniforms.uReflectionIntensity.greaterThan(0.001)), () => {
        const ssrHit = float(0.0).toVar();
        const ssrColor = vec3(0.0).toVar();

        // Progressive-step Screen-Space Reflections with normal-offset start & 5-step binary refinement:
        // - Fine initial steps (0.05 m) prevent skipping or popping across moving car/curb silhouettes
        // - Exponential growth (1.14x/step) reaches >20 m cleanly in ~20 steps
        // - Post-refinement zDiff + thickness fade smoothly cross-fades silhouettes into trilinear world SDF
        If(useScreen.and(rough.lessThan(0.62)), () => {
          const viewDist = max(viewPos.z.negate(), float(0.25));
          const rayOriginV = viewPos.add(viewN.mul(max(float(0.045), viewDist.mul(0.005))));
          const stepLen = max(float(0.05), viewDist.mul(0.0055)).toVar();
          const prevT = float(0.0).toVar();
          const marchT = stepLen.toVar();

          Loop({ start: uint(0), end: uniforms.uSsrSteps, type: 'uint', condition: '<' }, () => {
            const pView = rayOriginV.add(reflDirV.mul(marchT));
            If(pView.z.greaterThan(-0.15), () => {
              Break();
            });
            const pUv = getScreenPosition(pView, uniforms.uProjMatrix);
            const inBounds = pUv.x
              .greaterThan(0.003)
              .and(pUv.x.lessThan(0.997))
              .and(pUv.y.greaterThan(0.003))
              .and(pUv.y.lessThan(0.997));
            If(inBounds.not(), () => {
              Break();
            });

            const hitDepth = depthTex.sample(pUv).r;
            If(hitDepth.lessThan(0.9999), () => {
              const hitView = getViewPosition(pUv, hitDepth, uniforms.uProjMatrixInv);
              const zDiff = hitView.z.sub(pView.z); // positive when ray passed behind surface
              const thickness = max(float(0.36), stepLen.mul(2.2));
              If(zDiff.greaterThan(0.004).and(zDiff.lessThan(thickness)), () => {
                // 5-step binary search pinpoints exact sub-pixel reflection hit
                const lo = prevT.toVar();
                const hi = marchT.toVar();
                const refinedT = marchT.toVar();
                const refinedUv = pUv.toVar();
                Loop(5, () => {
                  const mid = lo.add(hi).mul(0.5);
                  const mView = rayOriginV.add(reflDirV.mul(mid));
                  const mUv = getScreenPosition(mView, uniforms.uProjMatrix);
                  const clampedMUv = clamp(mUv, vec2(0.002), vec2(0.998));
                  const mDepth = depthTex.sample(clampedMUv).r;
                  const mHitView = getViewPosition(clampedMUv, mDepth, uniforms.uProjMatrixInv);
                  const mDiff = mHitView.z.sub(mView.z);
                  If(mDiff.greaterThan(0.0), () => {
                    hi.assign(mid);
                    refinedT.assign(mid);
                    refinedUv.assign(clampedMUv);
                  }).Else(() => {
                    lo.assign(mid);
                  });
                });

                // Re-validate refined hit against depth & thickness for rock-solid moving silhouettes
                const finalUv = clamp(refinedUv, vec2(0.002), vec2(0.998));
                const finalDepth = depthTex.sample(finalUv).r;
                If(finalDepth.lessThan(0.9999), () => {
                  const finalRayView = rayOriginV.add(reflDirV.mul(refinedT));
                  const finalHitView = getViewPosition(finalUv, finalDepth, uniforms.uProjMatrixInv);
                  const finalZDiff = abs(finalHitView.z.sub(finalRayView.z));
                  const maxRefineErr = max(float(0.35), thickness);
                  const thicknessFade = float(1.0).sub(
                    smoothstep(maxRefineErr.mul(0.25), maxRefineErr, finalZDiff)
                  );

                  // Reject strong back-face hits when rays graze behind thin moving geometry
                  const hitN = normalize(normalRoughTex.sample(finalUv).xyz);
                  const facingFade = float(1.0).sub(smoothstep(-0.05, 0.45, dot(reflDirV, hitN)));

                  const edgeFade = smoothstep(
                    0.0,
                    0.08,
                    min(
                      min(finalUv.x, float(1.0).sub(finalUv.x)),
                      min(finalUv.y, float(1.0).sub(finalUv.y))
                    )
                  );
                  const roughFade = float(1.0).sub(smoothstep(0.14, 0.62, rough));
                  const conf = edgeFade.mul(roughFade).mul(thicknessFade).mul(facingFade);
                  If(conf.greaterThan(0.02), () => {
                    ssrColor.assign(beautyTex.sample(finalUv).rgb);
                    ssrHit.assign(conf);
                    Break();
                  });
                });
              });
            });
            prevT.assign(marchT);
            stepLen.assign(stepLen.mul(uniforms.uSsrStepGrowth));
            marchT.addAssign(stepLen);
          });
        });

        // Seamless fallback to World 3D SDF Radiance Trace -> Dynamic Sky!
        const worldRefl = vec3(0.0).toVar();
        If(useWorld.and(ssrHit.lessThan(0.99)), () => {
          const sdfRefl = traceWorldReflection(
            biasedWorldPos,
            reflDirW,
            uniforms.uWorldReflSteps
          );
          // Smoothly soften world-SDF fallback toward RC3D irradiance so off-screen glossy
          // reflections stay cohesive while SSR keeps crisp mirror detail
          worldRefl.assign(mix(sdfRefl, rcIrradiance, clamp(rough.mul(1.4), 0.18, 0.88)));
        }).ElseIf(useWorld.not(), () => {
          worldRefl.assign(sky.evaluateSkyNode(reflDirW, true).mul(0.55));
        });

        const combinedRefl = mix(worldRefl, ssrColor, ssrHit);
        reflRadiance.assign(
          combinedRefl.mul(fresnel).mul(glossWeight).mul(uniforms.uReflectionIntensity)
        );
      });

      // --- 4. Tiled Analytic Many-Light Direct Pass (Point / Spot / Tube / Rect + SDF Soft Shadows!) ---
      const tiledDirect = vec3(0.0).toVar();
      If(isOff.not().and(uniforms.uDirectLightIntensity.greaterThan(0.001)), () => {
        const tx = uint(
          clamp(floor(uvCoord.x.mul(float(uniforms.uTilesX))), 0.0, float(uniforms.uTilesX).sub(1.0))
        );
        const ty = uint(
          clamp(floor(uvCoord.y.mul(float(uniforms.uTilesY))), 0.0, float(uniforms.uTilesY).sub(1.0))
        );
        const tileIdx = ty.mul(uniforms.uTilesX).add(tx);
        const tileCount = tileCountsRO.element(tileIdx);
        const tileBase = tileIdx.mul(uint(MAX_LIGHTS_PER_TILE));

        const alphaR = max(rough.mul(rough), float(0.02));
        const alpha2 = alphaR.mul(alphaR);
        const diffAlbedo = albedo.mul(float(1.0).sub(metal)).mul(0.31830989);

        Loop({ start: uint(0), end: tileCount, type: 'uint', condition: '<' }, ({ i }: any) => {
          const lightIdx = tileIndicesRO.element(tileBase.add(uint(i)));
          const lBase = lightIdx.mul(uint(LIGHT_VEC4_STRIDE));
          const l0 = lightRO.element(lBase);
          const l1 = lightRO.element(lBase.add(uint(1)));
          const l2 = lightRO.element(lBase.add(uint(2)));
          const l3 = lightRO.element(lBase.add(uint(3)));

          const lPos = l0.xyz.toVar();
          const lPosSpec = l0.xyz.toVar();
          const lRange = l0.w;
          const lCol = l1.xyz.mul(l1.w);
          const lKind = l2.w;
          const lRad = l3.z;

          // Tube light: closest point on segment [l0.xyz, l2.xyz] for diffuse,
          // and Karis (UE4/5) representative point closest to reflection ray R for glossy specular!
          If(lKind.greaterThan(1.5).and(lKind.lessThan(2.5)), () => {
            const seg = l2.xyz.sub(l0.xyz);
            const segLenSq = max(dot(seg, seg), float(1e-5));
            const proj = clamp(dot(worldPos.sub(l0.xyz), seg).div(segLenSq), 0.0, 1.0);
            lPos.assign(l0.xyz.add(seg.mul(proj)));

            // Karis representative point on segment A->B relative to reflection ray reflDirW
            const L0 = l0.xyz.sub(worldPos);
            const RdotLd = dot(reflDirW, seg);
            const RdotL0 = dot(reflDirW, L0);
            const L0dotLd = dot(L0, seg);
            const num = RdotL0.mul(RdotLd).sub(L0dotLd);
            const denomKaris = max(segLenSq.sub(RdotLd.mul(RdotLd)), float(1e-4));
            const tSpec = clamp(num.div(denomKaris), 0.0, 1.0);
            lPosSpec.assign(l0.xyz.add(seg.mul(tSpec)));
          }).Else(() => {
            lPosSpec.assign(l0.xyz);
          });

          const toL = lPos.sub(worldPos);
          const distSq = dot(toL, toL);
          If(distSq.lessThan(lRange.mul(lRange)), () => {
            const dist = sqrt(max(distSq, float(0.01)));
            const L = toL.div(dist);
            const ndl = max(dot(worldN, L), float(0.0));

            If(ndl.greaterThan(0.001), () => {
              const normDist = clamp(dist.div(max(lRange, float(0.01))), 0.0, 1.0);
              // Use algebraic squaring instead of pow(0, 2) which yields NaN at dist == lRange in WGSL/Metal!
              const distFalloff = max(float(1.0).sub(normDist.mul(normDist)), float(0.0));
              const winAtten = distFalloff.mul(distFalloff);
              const invDist = float(1.0).div(distSq.add(lRad.mul(lRad)).add(0.15));

              const cone = float(1.0).toVar();
              // Spot cone (headlights / streetlamps)
              If(lKind.greaterThan(0.5).and(lKind.lessThan(1.5)), () => {
                const spotCos = dot(L.negate(), l2.xyz);
                cone.assign(
                  smoothstep(l3.y, max(l3.x, l3.y.add(0.01)), spotCos)
                );
              });
              // Rect area forward emitter (building windows / signage)
              If(lKind.greaterThan(2.5), () => {
                cone.assign(smoothstep(0.0, 0.35, dot(L.negate(), l2.xyz)));
              });

              If(cone.greaterThan(0.001), () => {
                // Hybrid 3D SDF + Screen-Space Contact Shadow with continuous per-light shadowStrength [0..1].
                // Early-out shadow raymarching when this light's unshadowed luminance contribution at the
                // pixel is negligible (eliminates wasted SDF & depth taps on dim outer cone fringes).
                const shadow = float(1.0).toVar();
                const shadowStrength = clamp(
                  select(l3.w.greaterThanEqual(1.5), l3.w.sub(2.0), l3.w),
                  0.0,
                  1.0
                );
                const peakLight = max(lCol.x, max(lCol.y, lCol.z));
                const rawLightPower = ndl.mul(winAtten).mul(invDist).mul(cone).mul(peakLight);
                If(shadowStrength.greaterThan(0.01).and(rawLightPower.greaterThan(0.012)), () => {
                  const vis = float(1.0).toVar();
                  If(useWorld, () => {
                    // Lift grazing rays (small N·L) cleanly above the receiver surface's padded SDF voxel
                    const grazeLift = float(1.0).sub(smoothstep(0.05, 0.45, ndl));
                    const sdfOrigin = worldPos.add(
                      worldN.mul(minVox.mul(mix(float(0.85), float(1.48), grazeLift)))
                    );
                    vis.assign(traceSdfSoftShadow(sdfOrigin, L, dist));
                  });
                  If(
                    useScreen
                      .and(uniforms.uDirectContactShadowSteps.greaterThan(uint(0)))
                      .and(uniforms.uDirectContactShadowMaxDist.greaterThan(0.1))
                      .and(viewDistFog.lessThan(uniforms.uDirectContactShadowViewMaxDist))
                      .and(dist.lessThan(24.0))
                      .and(rawLightPower.greaterThan(0.04)),
                    () => {
                      const maxRayLen = min(
                        dist.sub(0.55),
                        uniforms.uDirectContactShadowMaxDist
                      );
                      If(maxRayLen.greaterThan(0.12), () => {
                        const lightDirV = normalize(
                          uniforms.uCameraViewMatrix.mul(vec4(L, float(0.0))).xyz
                        );
                        const rayBias = max(float(0.035), viewDistFog.mul(0.0022));
                        const rayStartV = viewPos.add(viewN.mul(rayBias));
                        const maxHit = float(0.0).toVar();
                        const fSteps = max(float(uniforms.uDirectContactShadowSteps), float(1.0));
                        Loop(
                          {
                            start: uint(0),
                            end: uniforms.uDirectContactShadowSteps,
                            type: 'uint',
                            condition: '<',
                          },
                          ({ i: ci }: any) => {
                            const frac = float(ci).add(0.35).add(ign.mul(0.55)).div(fSteps);
                            const tRay = max(
                              float(0.08),
                              maxRayLen.mul(frac.mul(0.35).add(frac.mul(frac).mul(0.65)))
                            );
                            const pView = rayStartV.add(lightDirV.mul(tRay));
                            // Guard against projecting points behind the camera near plane
                            If(pView.z.lessThan(-0.15), () => {
                              const pUv = getScreenPosition(pView, uniforms.uProjMatrix);
                              const inBounds = pUv.x
                                .greaterThan(0.002)
                                .and(pUv.x.lessThan(0.998))
                                .and(pUv.y.greaterThan(0.002))
                                .and(pUv.y.lessThan(0.998));
                              If(inBounds, () => {
                                const sDepth = depthTex.sample(pUv).r;
                                If(sDepth.lessThan(0.9999), () => {
                                  const hitView = getViewPosition(
                                    pUv,
                                    sDepth,
                                    uniforms.uProjMatrixInv
                                  );
                                  const zDiff = hitView.z.sub(pView.z);
                                  const zBias = max(float(0.03), viewDistFog.mul(0.0025)).add(
                                    tRay.mul(0.015)
                                  );
                                  const thickness = max(float(0.35), tRay.mul(0.48));
                                  const hitW = smoothstep(zBias, zBias.mul(2.4), zDiff).mul(
                                    float(1.0).sub(
                                      smoothstep(thickness.mul(0.55), thickness, zDiff)
                                    )
                                  );
                                  const endFade = float(1.0).sub(smoothstep(0.65, 1.0, frac));
                                  maxHit.assign(max(maxHit, hitW.mul(endFade)));
                                });
                              });
                            });
                          }
                        );
                        const viewMax = uniforms.uDirectContactShadowViewMaxDist;
                        const camFade = float(1.0).sub(
                          smoothstep(viewMax.mul(0.66), viewMax, viewDistFog)
                        );
                        const ssVis = float(1.0).sub(maxHit.mul(camFade).mul(0.88));
                        vis.assign(min(vis, ssVis));
                      });
                    }
                  );
                  shadow.assign(mix(float(1.0), vis, shadowStrength));
                });

                // GGX Cook-Torrance specular (using Karis representative point for tube lights!) + Lambert diffuse
                const toLSpec = lPosSpec.sub(worldPos);
                const toLSpecLen = max(length(toLSpec), float(1e-4));
                const Lspec = toLSpec.div(toLSpecLen);
                const ndlSpec = max(dot(worldN, Lspec), float(0.001));
                const halfVec = Lspec.add(viewDirW);
                const halfLen = max(length(halfVec), float(1e-4));
                const H = halfVec.div(halfLen);
                const ndh = max(dot(worldN, H), float(0.0));
                const vdh = max(dot(viewDirW, H), float(0.0));
                const denom = ndh.mul(ndh).mul(alpha2.sub(1.0)).add(1.0);
                const D = alpha2.div(float(3.14159265).mul(denom).mul(denom).add(1e-5));
                const k = rough.add(1.0).mul(rough.add(1.0)).mul(0.125);
                const gV = ndv.div(ndv.mul(float(1.0).sub(k)).add(k));
                const gL = ndlSpec.div(ndlSpec.mul(float(1.0).sub(k)).add(k));
                const omVdh = clamp(float(1.0).sub(vdh), 0.0, 1.0);
                const omVdh2 = omVdh.mul(omVdh);
                const F = f0.add(vec3(1.0).sub(f0).mul(omVdh2.mul(omVdh2).mul(omVdh)));
                const spec = min(
                  F.mul(D).mul(gV).mul(gL).div(max(ndv.mul(ndlSpec).mul(4.0), float(0.06))),
                  vec3(6.0)
                ).mul(edgeSmooth);

                const brdf = diffAlbedo.add(spec.mul(0.65));
                tiledDirect.addAssign(
                  brdf
                    .mul(lCol)
                    .mul(ndl)
                    .mul(winAtten)
                    .mul(invDist)
                    .mul(cone)
                    .mul(shadow)
                    .mul(uniforms.uDirectLightIntensity)
                );
              });
            });
          });
        });
      });

      // --- 5. Combine Final Hybrid Lighting ---
      const diffuseAlbedo = albedo.mul(float(1.0).sub(metal));
      const worldDiffuseBounce = rcIrradiance.mul(diffuseAlbedo).mul(uniforms.uGiIntensity);
      const screenDiffuseBounce = ssGi.mul(diffuseAlbedo).mul(uniforms.uGiIntensity);

      const indirectDiffuse = select(
        mode.equal(uint(0)),
        worldDiffuseBounce.mul(ssAo).add(screenDiffuseBounce.mul(0.45)),
        select(
          mode.equal(uint(1)),
          screenDiffuseBounce,
          select(mode.equal(uint(2)), worldDiffuseBounce, vec3(0.0))
        )
      );

      // Apply dual-scale crevice AO + sun contact shadows to direct beauty (faded cleanly by fog)
      const effectiveSsAo = mix(float(1.0), ssAo, fogTrans);
      const effectiveContact = mix(float(1.0), contactShadow, fogTrans);
      const directGrounded = select(
        useScreen,
        beauty.rgb.mul(mix(float(1.0), effectiveSsAo, float(0.5))).mul(effectiveContact),
        beauty.rgb
      );

      const addedLighting = tiledDirect.add(indirectDiffuse).add(reflRadiance).mul(fogTrans);
      const litColor = directGrounded.add(addedLighting);

      // Subtle height- & distance-based Rayleigh atmospheric aerial perspective
      // (adds crisp photographic depth across multi-block vistas without washing out foreground!)
      const aerialDist = smoothstep(85.0, 480.0, viewDistFog);
      const aerialHeight = exp(max(worldPos.y, float(0.0)).mul(-0.012));
      const aerialDay = smoothstep(0.25, 1.6, sky.uSunIntensity);
      const toSurf = worldPos.sub(uniforms.uCameraPos);
      const aerialDir = normalize(
        vec3(toSurf.x, max(toSurf.y, float(0.0)).add(viewDistFog.mul(0.08)), toSurf.z)
      );
      const aerialTint = sky.evaluateSkyNode(aerialDir, false);
      const aerialFactor = clamp(
        aerialDist.mul(aerialHeight).mul(float(0.1).add(aerialDay.mul(0.2))),
        0.0,
        0.32
      ).mul(fogTrans);

      const finalHybrid = select(
        isOff,
        beauty.rgb,
        mix(litColor, aerialTint, aerialFactor)
      );

      // --- 6. Lumen Inspector Debug Visualization Switch ---
      const viz = uniforms.uVizMode;
      If(viz.equal(uint(0)), () => {
        outColor.assign(finalHybrid);
      }).ElseIf(viz.equal(uint(1)), () => {
        outColor.assign(beauty.rgb);
      }).ElseIf(viz.equal(uint(2)), () => {
        outColor.assign(rcIrradiance.mul(uniforms.uGiIntensity));
      }).ElseIf(viz.equal(uint(3)), () => {
        outColor.assign(vec3(ssAo).mul(0.45).add(ssGi.mul(1.8)));
      }).ElseIf(viz.equal(uint(4)), () => {
        outColor.assign(reflRadiance.mul(1.5));
      }).ElseIf(viz.equal(uint(5)), () => {
        outColor.assign(tiledDirect.mul(1.6));
      }).ElseIf(viz.equal(uint(6)), () => {
        // Show exact world voxel lit radiance sampled at the hit surface!
        const vRad = radRO.element(sampleVoxelIdx(worldPos)).xyz;
        const dVal = sdfRO.element(sampleVoxelIdx(biasedWorldPos));
        outColor.assign(vRad.add(vec3(0.0, 0.12, 0.2).mul(clamp(dVal.mul(0.15), 0.0, 1.0))));
      }).ElseIf(viz.equal(uint(7)), () => {
        outColor.assign(vec3(skyVisibility.mul(ssAo)));
      }).ElseIf(viz.equal(uint(8)), () => {
        outColor.assign(vec3(abs(vel.x).mul(18.0), abs(vel.y).mul(18.0), float(0.08)));
      });
      });
    });

    // Composite depth-tested transparent layer (glass, leaves, grid, overlays) over final/direct views
    const trans = transparentTex.sample(uvCoord);
    const showTrans = uniforms.uVizMode.equal(uint(0)).or(uniforms.uVizMode.equal(uint(1)));
    const transAlpha = clamp(trans.a, 0.0, 1.0);
    const composited = select(
      showTrans,
      outColor.mul(float(1.0).sub(transAlpha)).add(trans.rgb),
      outColor
    );

    // Apply GPU Eye Adaptation (Auto-Exposure) cleanly on the final lit view before bloom & tonemapping
    const liveExp = clamp(exposureRO.element(uint(0)).x, 0.65, 1.75);
    const applyExp = uniforms.uVizMode
      .equal(uint(0))
      .and(uniforms.uRenderMode.notEqual(uint(3)))
      .and(uniforms.uAutoExposureEnabled.greaterThan(0.5));
    const exposed = select(applyExp, composited.mul(liveExp), composited);

    // Preserve opaque skin SSSSS alpha tag from `beauty.a` when screen-space SSS is enabled
    const outAlpha = sssOptions?.enabled ? beauty.a : float(1.0);
    return vec4(max(exposed, vec3(0.0)), outAlpha);
  })();

  // Materialize the heavy hybrid composite ONCE per frame into a HalfFloat RTT texture.
  const compositeTex = convertToTexture(compositeNode, null, null, { depthBuffer: false });

  // Optional 2-pass Jimenez Separable Screen-Space Subsurface Scattering (zero extra MRT attachments!)
  let sssHandle: SeparableSSSNodeHandle | undefined;
  let postSssTex: any = compositeTex;
  if (sssOptions?.enabled) {
    sssHandle = createSeparableSSSNode(compositeTex, depthTex, sssOptions);
    postSssTex = convertToTexture(sssHandle.outputNode, null, null, { depthBuffer: false });
  }

  // Composite WBOIT hair cleanly AFTER skin SSSSS (so hair strands remain razor-crisp and silky!)
  const hairComposited = Fn(() => {
    const base = postSssTex.sample(screenUV);
    const showHair = uniforms.uVizMode.equal(uint(0)).or(uniforms.uVizMode.equal(uint(1)));
    const withHair = hairOit.compositeOver(base.rgb, screenUV);
    const hairRgb: any = select(showHair, withHair, base.rgb);
    return vec4(hairRgb, float(1.0));
  })();
  const postHairTex = convertToTexture(hairComposited, null, null, { depthBuffer: false });

  // Subtle HDR bloom gated to genuine HDR emissives (threshold 1.35 prevents sunlit plaster glow)
  const bloomNode = bloom(postHairTex, bloomStrength, 0.42, 1.35);
  const preAaOutput = select(
    uniforms.uVizMode.equal(uint(0)).and(uniforms.uRenderMode.notEqual(uint(3))),
    vec4(postHairTex.rgb.add(bloomNode.rgb), float(1.0)),
    postHairTex
  );
  // Full-scene SMAA 1x anti-aliasing restores crisp diagonal silhouettes after offscreen MRT pass
  const finalOutput = smaa(preAaOutput);

  return {
    scenePass,
    transparentPass,
    outputNode: finalOutput,
    bloomNode,
    sssHandle,
    uniforms,
  };
}
