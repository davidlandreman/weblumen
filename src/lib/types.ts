import type * as THREE from 'three';

/** Voxel grid dimensions for the camera-centered world-space SDF & radiance volume. */
export const VOXEL_DIM_X = 64;
export const VOXEL_DIM_Y = 24;
export const VOXEL_DIM_Z = 64;
export const VOXEL_TOTAL_COUNT = VOXEL_DIM_X * VOXEL_DIM_Y * VOXEL_DIM_Z;

/** Screen-space tile size (pixels) for GPU tiled many-light culling. */
export const LIGHT_TILE_SIZE = 16;

/** Maximum dynamic analytic lights supported simultaneously by Tiled Direct + RC3D. */
export const MAX_LUMEN_LIGHTS = 512;

/** Maximum lights stored per 16x16 screen tile. */
export const MAX_LIGHTS_PER_TILE = 64;

/** Maximum scene geometry proxies (OBBs / spheres) voxelized into the 3D SDF volume. */
export const MAX_LUMEN_PROXIES = 1024;

/** Maximum screen tile grid capacity (supports up to 4096x2160 at 16x16 tiles). */
export const MAX_SCREEN_TILES_X = 256;
export const MAX_SCREEN_TILES_Y = 144;

/** 3D Radiance Cascades probe grid dimensions (Cascade 0..3). */
export const RC3D_CASCADE_COUNT = 4;

/** Specification for a single cascade level in 3D Radiance Cascades. */
export interface CascadeSpec {
  readonly index: number;
  readonly probesX: number;
  readonly probesY: number;
  readonly probesZ: number;
  /** Octahedral angular resolution per axis (total directions = octDim * octDim). */
  readonly octDim: number;
  /** Total probes in this cascade. */
  readonly probeCount: number;
  /** Total ray intervals stored in this cascade (probeCount * octDim * octDim). */
  readonly rayCount: number;
  /** Flat element offset into the combined cascade storage buffer. */
  readonly bufferOffset: number;
  /** Ray interval start (fraction of world diagonal, scaled by worldExtent). */
  readonly tStartFrac: number;
  /** Ray interval end (fraction of world diagonal, scaled by worldExtent). */
  readonly tEndFrac: number;
}

/** Light primitive types supported by WebLumen's Tiled Direct + RC3D injector. */
export type LumenLightKind = 'point' | 'spot' | 'tube' | 'rect';

/** Analytic dynamic light / emissive source registered with WebLumenSystem. */
export interface LumenLight {
  readonly id?: string;
  readonly kind: LumenLightKind;
  /** World-space position (or start endpoint for `tube` lights). */
  readonly position: readonly [number, number, number] | THREE.Vector3;
  /** Linear RGB color (can be > 1 for HDR neon/lamps). */
  readonly color: readonly [number, number, number] | THREE.Color;
  /** Radiant intensity multiplier. */
  readonly intensity: number;
  /** Effective falloff range in world meters. */
  readonly range: number;
  /** Direction vector (for `spot` / `rect`) OR end endpoint (for `tube`). */
  readonly directionOrEnd?: readonly [number, number, number] | THREE.Vector3;
  /** Spot inner cone angle in radians (default 0.35). */
  readonly innerAngle?: number;
  /** Spot outer cone angle in radians (default 0.72). */
  readonly outerAngle?: number;
  /** Physical emitter radius / half-width in meters (controls soft specular highlight & tube thickness). */
  readonly radius?: number;
  /** Whether this light traces shadows in the tiled direct pass (default true). */
  readonly castShadows?: boolean;
  /**
   * Continuous per-light shadow opacity in `[0..1]` for smooth distance/LOD shadow fade-in/out
   * without popping (blends both 3D SDF and screen-space contact shadows).
   * When omitted, defaults to `castShadows === false ? 0 : 1`. Setting `castShadows: false`
   * forces `0`. At `0`, shadow raymarching is skipped completely for zero GPU cost.
   */
  readonly shadowStrength?: number;
  /** Whether this light also injects bounced radiance into the 3D Radiance Cascades (default true). */
  readonly contributeGI?: boolean;
}

/** Proxy primitive kind for world-space voxelization & 3D SDF generation. */
export type LumenProxyKind = 'box' | 'sphere';

/** Conservative world-space geometry proxy for GI occlusion & color bounce. */
export interface LumenProxy {
  readonly kind: LumenProxyKind;
  /** World-space center of the OBB or sphere. */
  readonly center: readonly [number, number, number];
  /** Half-extents along local X/Y/Z axes (or [radius, radius, radius] for spheres). */
  readonly halfExtents: readonly [number, number, number];
  /** Orthonormal local X axis in world space (for OBBs; default [1,0,0]). */
  readonly axisX?: readonly [number, number, number];
  /** Orthonormal local Y axis in world space (for OBBs; default [0,1,0]). */
  readonly axisY?: readonly [number, number, number];
  /** Orthonormal local Z axis in world space (for OBBs; default [0,0,1]). */
  readonly axisZ?: readonly [number, number, number];
  /** Linear RGB diffuse albedo for sunlight/emissive bounce. */
  readonly albedo: readonly [number, number, number];
  /** Optional linear RGB self-emission (e.g. neon signs, lit facades). */
  readonly emissive?: readonly [number, number, number];
  /** Roughness [0..1] used by world-space reflections (default 0.8). */
  readonly roughness?: number;
}

/** Axis-aligned world bounds of the active WebLumen voxel/SDF volume. */
export interface LumenVolumeBounds {
  readonly min: readonly [number, number, number];
  readonly max: readonly [number, number, number];
  readonly voxelSize: readonly [number, number, number];
}

/**
 * Duck-typed interface matching `WebniteSystem` (from the sibling `webnite` library)
 * so `weblumen` integrates cleanly with Webnite without a hard runtime dependency.
 */
export interface WebniteProxyProviderLike {
  getRevision(): number;
  /** Optional static-only GI proxy revision (bumped only when static GI batches/enabled state change). */
  getStaticProxyRevision?(): number;
  /** Optional O(1) check whether any active GI-participating batch contains dynamic instances. */
  hasDynamicProxyBatches?(): boolean;
  isEnabled(): boolean;
  /** Optional prewarm helper to reveal 0-instance Webnite batches during MRT shader compilation. */
  setPrewarmVisible?(visible: boolean): void;
  getCoarseProxyBatches(filter?: 'all' | 'static' | 'dynamic'): ReadonlyArray<{
    readonly batchKey: string;
    readonly localBounds: { cx: number; cy: number; cz: number; radius: number };
    readonly coarseClusterBounds: ReadonlyArray<{
      cx: number;
      cy: number;
      cz: number;
      radius: number;
    }>;
    readonly albedoTint: THREE.Color;
    readonly emissiveColor: THREE.Color;
    readonly emissiveIntensity: number;
    readonly useInstanceColor: boolean;
    readonly giProxy?: boolean;
    readonly allStatic?: boolean;
    readonly instances: ReadonlyArray<{
      readonly matrixWorld: THREE.Matrix4;
      readonly color: THREE.Color;
      readonly visible: boolean;
    }>;
  }>;
}

/** Lighting pipeline mode for side-by-side comparisons and Cartoon/low-spec fallbacks. */
export type LumenRenderMode = 'hybrid' | 'screen-only' | 'world-only' | 'off';

/** Lumen Inspector debug visualization modes. */
export type LumenVizMode =
  | 'final'
  | 'direct'
  | 'rc-indirect'
  | 'ss-near'
  | 'reflections'
  | 'tiled-lights'
  | 'sdf-voxels'
  | 'sky-occlusion'
  | 'velocity';

/** Quality preset controlling trace budgets & cascade update cadence. */
export type LumenQualityPreset = 'low' | 'medium' | 'high' | 'adaptive-fps';

/** Dynamic time-of-day sky & sun parameters. */
export interface LumenSunSkyState {
  /** Normalized world-space direction TOWARD the sun (y > 0 = daytime). */
  sunDirection: THREE.Vector3;
  /** Linear HDR sun color. */
  sunColor: THREE.Color;
  /** Sun radiant intensity (0 at night, ~2–4 at midday). */
  sunIntensity: number;
  /** Linear zenith sky color. */
  skyZenithColor: THREE.Color;
  /** Linear horizon sky color. */
  skyHorizonColor: THREE.Color;
  /** Linear ground bounce color. */
  groundColor: THREE.Color;
  /** Sky indirect intensity multiplier. */
  skyIntensity: number;
  /** Hour of day [0..24] for procedural sky preset helper. */
  hour: number;
}

/** Configuration options for `WebLumenSystem`. */
export interface WebLumenOptions {
  /** World-space bounds half-extent (X/Z) covered by the camera/focus volume in meters (default 28). */
  worldHalfExtentXZ?: number;
  /** World-space vertical height covered by the volume in meters (default 18). */
  worldHeightY?: number;
  /** Initial volume world-space center (default [0, 7, 0]). */
  worldCenter?: readonly [number, number, number];
  /** Quality preset (default 'medium'). */
  quality?: LumenQualityPreset;
  /** Target FPS when `quality === 'adaptive-fps'` (default 60). */
  targetFps?: number;
  /** Initial render mode (default 'hybrid'). */
  renderMode?: LumenRenderMode;
  /** Initial inspector visualization mode (default 'final'). */
  visualizationMode?: LumenVizMode;
  /** Diffuse GI bounce strength multiplier (default 1.0). */
  giIntensity?: number;
  /** Multi-bounce feedback gain [0..0.85] (default 0.55). */
  multiBounceGain?: number;
  /** Specular hybrid reflection intensity multiplier (default 1.0). */
  reflectionIntensity?: number;
  /** Near-field screen-space AO/GI strength [0..1.5] (default 0.85). */
  screenSpaceStrength?: number;
  /** Tiled analytic direct light intensity multiplier (default 1.0). */
  directLightIntensity?: number;
  /**
   * Enable near-field screen-space contact shadows for shadow-casting dynamic lights alongside
   * 3D SDF soft shadows, capturing crisp close-up silhouettes (pedestrians, curbs, vehicles, poles).
   * Default `true`.
   */
  directContactShadows?: boolean;
  /** Maximum world-space ray length in meters for dynamic light contact shadows (default `8.5`). */
  directContactShadowMaxDist?: number;
  /** Subtle HDR bloom intensity (default 0.22; set 0 to disable). */
  bloomStrength?: number;
  /** Enable smooth GPU Eye Adaptation / Auto-Exposure (default true). */
  autoExposure?: boolean;
  /**
   * Amortize full-screen GPU auto-exposure luminance reduction every N frames with accumulated dt
   * (default 4; frames 0–1 always run immediately so startup exposure settles instantaneously).
   */
  autoExposureInterval?: number;
  /** Enable velocity-guided temporal stability (default true). */
  temporalStability?: boolean;
  /**
   * Enable 2-pass Jimenez Separable Screen-Space Subsurface Scattering (SSSSS) on skin-tagged
   * pixels (`sssMask` MRT channel written by materials such as `websubstrate`'s skin BSDF).
   * Default `false` (zero MRT overhead when unused).
   */
  enableScreenSpaceSSS?: boolean;
  /** World-space SSSSS dermal scatter width in meters when `enableScreenSpaceSSS` is true (default `0.0085`). */
  sssWidthMeters?: number;
  /** SSSSS diffusion blend strength in `[0..1]` when `enableScreenSpaceSSS` is true (default `0.85`). */
  sssStrength?: number;
  /**
   * Amortize dynamic-proxy voxel/SDF refreshes every N frames when the world volume bounds
   * and static proxies have not changed (default 1; set 2–3 in large dynamic city scenes).
   */
  voxelUpdateInterval?: number;
}

/** Live telemetry reported by `WebLumenSystem.getStats()`. */
export interface LumenStats {
  readonly enabled: boolean;
  readonly renderMode: LumenRenderMode;
  readonly visualizationMode: LumenVizMode;
  readonly quality: LumenQualityPreset;
  readonly activeQualityTier: 'low' | 'medium' | 'high';
  readonly voxelResolution: readonly [number, number, number];
  readonly totalVoxels: number;
  readonly cascadeCount: number;
  readonly totalCascadeRays: number;
  readonly staticProxyCount: number;
  readonly dynamicProxyCount: number;
  readonly activeLightCount: number;
  readonly screenTiles: readonly [number, number];
  readonly smoothedFps: number;
  readonly worldVolumeDirtyCount: number;
}

/** Async prewarm progress event matching Webnite's prewarm callback shape. */
export interface LumenPrewarmProgress {
  readonly stage: 'compute' | 'render';
  readonly completed: number;
  readonly total: number;
  /** Optional granular render sub-phase (`scene_opaque` vs `scene_transparent`). */
  readonly phase?: 'compute' | 'scene_opaque' | 'scene_transparent';
}
