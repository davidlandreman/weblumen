import * as THREE from 'three';
import { RenderPipeline, StorageBufferAttribute } from 'three/webgpu';
import type { WebGPURenderer } from 'three/webgpu';
import {
  RC3D_CASCADE_COUNT,
  VOXEL_DIM_X,
  VOXEL_DIM_Y,
  VOXEL_DIM_Z,
  VOXEL_TOTAL_COUNT,
  type LumenLight,
  type LumenPrewarmProgress,
  type LumenProxy,
  type LumenQualityPreset,
  type LumenRenderMode,
  type LumenStats,
  type LumenSunSkyState,
  type LumenVizMode,
  type LumenVolumeBounds,
  type WebLumenOptions,
  type WebniteProxyProviderLike,
} from '../types.js';
import { RC3D_C0_PROBE_COUNT, RC3D_CASCADES, RC3D_TOTAL_RAYS } from '../math/octahedral.js';
import { DynamicSkyUniforms, sampleTimeOfDaySky } from '../sky/DynamicSky.js';
import { ProxyRegistry } from '../scene/ProxyRegistry.js';
import { LightRegistry } from '../scene/LightRegistry.js';
import { WorldVoxelSDFPipeline } from '../gpu/WorldVoxelSDFPipeline.js';
import { RadianceCascadePipeline } from '../gpu/RadianceCascadePipeline.js';
import { TiledLightPipeline } from '../gpu/TiledLightPipeline.js';
import { AutoExposurePipeline } from '../gpu/AutoExposurePipeline.js';
import {
  LUMEN_RENDER_MODE_TO_INT,
  LUMEN_VIZ_MODE_TO_INT,
  buildHybridCompositeGraph,
  type HybridCompositeHandle,
} from '../gpu/HybridCompositeGraph.js';
import { WebLumenBudgetController } from './WebLumenBudgetController.js';

/**
 * High-level Three.js WebGPU Lumen-style Global Illumination, Reflections & Many-Light
 * Rendering System (`WebLumenSystem`).
 *
 * Combines:
 *  1. World-space 3D Proxy Voxelizer + Exact 3-Axis 3D Euclidean Distance Field (SDF)
 *  2. 4-Cascade 3D Radiance Cascades (RC3D) with Multi-Bounce Feedback + Dynamic Sky
 *  3. 16x16 Screen-Tile Analytic Many-Light Direct Pass (point/spot/tube/rect + SDF Soft Shadows)
 *  4. Hybrid `PostProcessing` MRT Composite (Near-Field Screen-Space AO/GI + RC3D Diffuse +
 *     SSR->World-SDF->Sky Glossy Reflections + Bloom + Lumen Inspector Debug Modes)
 *
 * Operates at the `THREE.Scene` + `WebGPURenderer` level so standard PBR/TSL meshes,
 * `InstancedMesh`es, and sibling `WebniteSystem` virtualized geometry all illuminate and
 * reflect one another seamlessly. Call `setEnabled(false)` for clean bypass (e.g. Cartoon mode).
 */
export class WebLumenSystem {
  public readonly renderer: WebGPURenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly proxies: ProxyRegistry;
  public readonly lights: LightRegistry;
  public readonly sky: DynamicSkyUniforms;
  public readonly budget: WebLumenBudgetController;

  private readonly _rcShBuffer: StorageBufferAttribute;
  private readonly _rcShPrevBuffer: StorageBufferAttribute;
  private readonly _worldPipeline: WorldVoxelSDFPipeline;
  private readonly _rcPipeline: RadianceCascadePipeline;
  private readonly _tiledLightPipeline: TiledLightPipeline;
  private readonly _autoExposurePipeline: AutoExposurePipeline;
  private readonly _composite: HybridCompositeHandle;
  private readonly _renderPipeline: RenderPipeline;

  private _enabled = true;
  private _autoExposureEnabled = true;
  private _autoExposureInterval: number;
  private _autoExposureFrameCounter = 0;
  private _autoExposureAccumDt = 0;
  private _lastExposureTimeMs = 0;
  private _hasRenderedOpaqueDepth = false;
  private _renderMode: LumenRenderMode;
  private _vizMode: LumenVizMode;
  private _worldCenter: [number, number, number];
  private _worldHalfExtentXZ: number;
  private _worldHeightY: number;
  private _worldVolumeDirty = true;
  private _worldDirtyCounter = 0;
  private _frameCounter = 0;
  private _voxelUpdateInterval: number;
  private _directContactShadows: boolean;
  private _directContactShadowMaxDist: number;
  private _directContactShadowViewMaxDist = 36.0;
  private _directContactShadowStepsOverride: number | null = null;
  private _sunContactShadowSteps = 10;
  private _sunContactShadowMaxDist = 85.0;
  private _ssrStepsOverride: number | null = null;
  private _ssrStepGrowthOverride: number | null = null;
  private _worldReflStepsOverride: number | null = null;
  private _rcUpdateIntervalOverride: number | null = null;
  private _sunSkyState: LumenSunSkyState;
  private _temporalBlend = 0.22;
  private _hasBakedShHistory = false;
  private readonly _lastBakedGridMin = new THREE.Vector3();
  private readonly _lastBakedInvGridSize = new THREE.Vector3(1, 1, 1);
  private readonly _lastBakedCenter = new THREE.Vector3();
  private readonly _tmpLightCamPos = new THREE.Vector3();

  private readonly _renderSize = new THREE.Vector2();

  constructor(
    renderer: WebGPURenderer,
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
    options: WebLumenOptions = {}
  ) {
    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;

    this._worldCenter = options.worldCenter
      ? [options.worldCenter[0], options.worldCenter[1], options.worldCenter[2]]
      : [0, 7, 0];
    this._worldHalfExtentXZ = options.worldHalfExtentXZ ?? 28;
    this._worldHeightY = options.worldHeightY ?? 18;
    this._renderMode = options.renderMode ?? 'hybrid';
    this._vizMode = options.visualizationMode ?? 'final';
    this._voxelUpdateInterval = Math.max(1, Math.round(options.voxelUpdateInterval ?? 1));
    this._autoExposureInterval = Math.max(1, Math.round(options.autoExposureInterval ?? 4));
    this._directContactShadows = options.directContactShadows !== false;
    this._directContactShadowMaxDist = Math.max(0, options.directContactShadowMaxDist ?? 8.5);

    this.proxies = new ProxyRegistry();
    this.lights = new LightRegistry();
    this.sky = new DynamicSkyUniforms();
    this.budget = new WebLumenBudgetController(options.quality ?? 'medium', options.targetFps ?? 60);

    this._sunSkyState = sampleTimeOfDaySky(10.5);
    this.sky.sync(this._sunSkyState);

    // Shared Cascade 0 L1 SH ping-pong buffers (written by RC3D Bake, read cleanly via prev snapshot
    // for world-space reprojected multi-bounce & exponential temporal momentum!)
    this._rcShBuffer = new StorageBufferAttribute(
      new Float32Array(RC3D_C0_PROBE_COUNT * 4 * 4),
      4
    );
    this._rcShPrevBuffer = new StorageBufferAttribute(
      new Float32Array(RC3D_C0_PROBE_COUNT * 4 * 4),
      4
    );

    this._worldPipeline = new WorldVoxelSDFPipeline(
      this.proxies.proxyBuffer,
      this.lights.lightBuffer,
      this._rcShPrevBuffer,
      this.sky,
      this._worldCenter,
      this._worldHalfExtentXZ,
      this._worldHeightY
    );
    this._worldPipeline.uniforms.uMultiBounceGain.value = options.multiBounceGain ?? 0.55;

    this._rcPipeline = new RadianceCascadePipeline(
      this._worldPipeline.voxelSdfBuffer,
      this._worldPipeline.voxelRadianceBuffer,
      this._worldPipeline.uniforms,
      this.sky,
      this._rcShBuffer,
      this._rcShPrevBuffer
    );

    this._tiledLightPipeline = new TiledLightPipeline(this.lights.lightBuffer);
    this._autoExposurePipeline = new AutoExposurePipeline();
    this._autoExposureEnabled = options.autoExposure ?? true;

    this._composite = buildHybridCompositeGraph(
      scene,
      camera,
      {
        rcShBuffer: this._rcShBuffer,
        voxelSdfBuffer: this._worldPipeline.voxelSdfBuffer,
        voxelRadianceBuffer: this._worldPipeline.voxelRadianceBuffer,
        lightBuffer: this.lights.lightBuffer,
        tileLightIndicesBuffer: this._tiledLightPipeline.tileLightIndicesBuffer,
        tileLightCountsBuffer: this._tiledLightPipeline.tileLightCountsBuffer,
        exposureBuffer: this._autoExposurePipeline.exposureBuffer,
      },
      this._worldPipeline.uniforms,
      this.sky,
      options.bloomStrength ?? 0.22,
      options.enableScreenSpaceSSS
        ? {
            enabled: true,
            sssWidthMeters: options.sssWidthMeters,
            sssStrength: options.sssStrength,
          }
        : undefined
    );

    this._composite.uniforms.uAutoExposureEnabled.value = this._autoExposureEnabled ? 1.0 : 0.0;

    this._composite.uniforms.uGiIntensity.value = options.giIntensity ?? 1.0;
    this._composite.uniforms.uReflectionIntensity.value = options.reflectionIntensity ?? 1.0;
    this._composite.uniforms.uScreenSpaceStrength.value = options.screenSpaceStrength ?? 0.85;
    this._composite.uniforms.uDirectLightIntensity.value = options.directLightIntensity ?? 1.0;
    this._composite.uniforms.uDirectContactShadowMaxDist.value = this._directContactShadowMaxDist;
    this._composite.uniforms.uRenderMode.value = LUMEN_RENDER_MODE_TO_INT[this._renderMode];
    this._composite.uniforms.uVizMode.value = LUMEN_VIZ_MODE_TO_INT[this._vizMode];

    this._renderPipeline = new RenderPipeline(renderer);
    this._renderPipeline.outputNode = this._composite.outputNode;
  }

  /** Register static scene geometry (extracts conservative OBB proxies for GI & SDF shadows). */
  public addStaticObject(root: THREE.Object3D, minExtent?: number): number {
    const added = this.proxies.addStaticObject(root, minExtent);
    if (added > 0) this._worldVolumeDirty = true;
    return added;
  }

  /** Add a manual static OBB or sphere proxy (e.g. procedural wall/building/ground box). */
  public addStaticProxy(proxy: LumenProxy): this {
    this.proxies.addStaticProxy(proxy);
    this._worldVolumeDirty = true;
    return this;
  }

  public clearStaticProxies(): this {
    this.proxies.clearStaticProxies();
    this._worldVolumeDirty = true;
    return this;
  }

  /** Replace a named static proxy group from a `THREE.Object3D` subtree without clearing other groups. */
  public setStaticObjectGroup(key: string, root: THREE.Object3D, minExtent?: number): number {
    const added = this.proxies.setStaticObjectGroup(key, root, minExtent);
    this._worldVolumeDirty = true;
    return added;
  }

  /** Replace a named group of manual static proxies without clearing other groups. */
  public setStaticProxyGroup(key: string, proxies: readonly LumenProxy[]): this {
    this.proxies.setStaticProxyGroup(key, proxies);
    this._worldVolumeDirty = true;
    return this;
  }

  /** Remove a named static proxy group. */
  public removeStaticGroup(key: string): this {
    this.proxies.removeStaticGroup(key);
    this._worldVolumeDirty = true;
    return this;
  }

  /** Register a moving `THREE.Object3D` whose OBB proxy updates automatically each frame. */
  public addDynamicObject(obj: THREE.Object3D, minExtent?: number): this {
    this.proxies.addDynamicObject(obj, minExtent);
    this._worldVolumeDirty = true;
    return this;
  }

  /** Replace manual per-frame dynamic proxies. */
  public setDynamicProxies(proxies: readonly LumenProxy[]): this {
    this.proxies.setDynamicProxies(proxies);
    this._worldVolumeDirty = true;
    return this;
  }

  /**
   * Attach a sibling `WebniteSystem` so its coarse root clusters automatically stamp
   * occlusion & color bounce into WebLumen's 3D SDF volume.
   */
  public attachWebnite(provider: WebniteProxyProviderLike): this {
    this.proxies.attachWebnite(provider);
    this._worldVolumeDirty = true;
    return this;
  }

  public detachWebnite(provider: WebniteProxyProviderLike): this {
    this.proxies.detachWebnite(provider);
    this._worldVolumeDirty = true;
    return this;
  }

  /** Replace the active set of dynamic analytic lights (point/spot/tube/rect). */
  public setLights(lights: readonly LumenLight[]): this {
    this.camera.getWorldPosition(this._tmpLightCamPos);
    this.lights.setLights(lights, this._tmpLightCamPos);
    return this;
  }

  /** Update sun & procedural sky directly from time-of-day hour `[0..24]`. */
  public setTimeOfDay(hour: number): LumenSunSkyState {
    sampleTimeOfDaySky(hour, this._sunSkyState);
    this.sky.sync(this._sunSkyState);
    return this._sunSkyState;
  }

  /** Manually set sun & sky parameters (e.g. syncing from `neon-city`'s `SceneManager`). */
  public setSunSkyState(state: Partial<LumenSunSkyState>): void {
    if (state.sunDirection) this._sunSkyState.sunDirection.copy(state.sunDirection).normalize();
    if (state.sunColor) this._sunSkyState.sunColor.copy(state.sunColor);
    if (state.sunIntensity !== undefined) this._sunSkyState.sunIntensity = state.sunIntensity;
    if (state.skyZenithColor) this._sunSkyState.skyZenithColor.copy(state.skyZenithColor);
    if (state.skyHorizonColor) this._sunSkyState.skyHorizonColor.copy(state.skyHorizonColor);
    if (state.groundColor) this._sunSkyState.groundColor.copy(state.groundColor);
    if (state.skyIntensity !== undefined) this._sunSkyState.skyIntensity = state.skyIntensity;
    if (state.hour !== undefined) this._sunSkyState.hour = state.hour;
    this.sky.sync(this._sunSkyState);
  }

  public getSunSkyState(): Readonly<LumenSunSkyState> {
    return this._sunSkyState;
  }

  /**
   * Reposition or rescale the world-space GI volume (e.g. tracking the camera focus target
   * in a large city). Snaps translation to whole voxel multiples when `snapToVoxel = true`
   * to prevent voxel shimmering during panning.
   */
  public setWorldBounds(
    center: readonly [number, number, number],
    halfExtentXZ = this._worldHalfExtentXZ,
    heightY = this._worldHeightY,
    snapToVoxel = true
  ): void {
    let cx = center[0];
    let cy = center[1];
    let cz = center[2];
    if (snapToVoxel) {
      // Snap translation to whole Cascade-0 probe multiples (4 voxels in XZ, 3 voxels in Y)
      // so both voxels AND the Cascade-0 GI probe lattice remain world-locked during scrolling!
      const c0 = RC3D_CASCADES[0];
      const px = (halfExtentXZ * 2) / c0.probesX;
      const py = heightY / c0.probesY;
      const pz = (halfExtentXZ * 2) / c0.probesZ;
      cx = Math.round(cx / px) * px;
      cy = Math.round(cy / py) * py;
      cz = Math.round(cz / pz) * pz;
    }

    const changed =
      Math.abs(cx - this._worldCenter[0]) > 1e-4 ||
      Math.abs(cy - this._worldCenter[1]) > 1e-4 ||
      Math.abs(cz - this._worldCenter[2]) > 1e-4 ||
      Math.abs(halfExtentXZ - this._worldHalfExtentXZ) > 1e-4 ||
      Math.abs(heightY - this._worldHeightY) > 1e-4;

    if (!changed) return;
    this._worldCenter = [cx, cy, cz];
    this._worldHalfExtentXZ = halfExtentXZ;
    this._worldHeightY = heightY;
    this._worldPipeline.setWorldBounds(this._worldCenter, halfExtentXZ, heightY);
    this._worldVolumeDirty = true;
  }

  /** Toggle whether background sky pixels render WebLumen's dynamic sky or preserve `scene.background`. */
  public setUseDynamicSkyBackground(use: boolean): void {
    this._composite.uniforms.uUseSkyBackground.value = use ? 1.0 : 0.0;
  }

  public setRenderMode(mode: LumenRenderMode): void {
    this._renderMode = mode;
    this._composite.uniforms.uRenderMode.value = LUMEN_RENDER_MODE_TO_INT[mode];
  }

  public getRenderMode(): LumenRenderMode {
    return this._renderMode;
  }

  public setVisualizationMode(mode: LumenVizMode): void {
    this._vizMode = mode;
    this._composite.uniforms.uVizMode.value = LUMEN_VIZ_MODE_TO_INT[mode];
  }

  public getVisualizationMode(): LumenVizMode {
    return this._vizMode;
  }

  public setQuality(preset: LumenQualityPreset): void {
    this.budget.setPreset(preset);
  }

  public setGiIntensity(value: number): void {
    this._composite.uniforms.uGiIntensity.value = Math.max(0, value);
  }

  public setMultiBounceGain(value: number): void {
    this._worldPipeline.uniforms.uMultiBounceGain.value = Math.max(0, Math.min(0.85, value));
  }

  public setReflectionIntensity(value: number): void {
    this._composite.uniforms.uReflectionIntensity.value = Math.max(0, value);
  }

  public setDirectLightIntensity(value: number): void {
    this._composite.uniforms.uDirectLightIntensity.value = Math.max(0, value);
  }

  /** Enable or disable near-field screen-space contact shadows on shadow-casting dynamic lights. */
  public setDirectContactShadows(enabled: boolean): void {
    this._directContactShadows = enabled;
    const steps = this._directContactShadowStepsOverride ?? this.budget.params.directContactShadowSteps;
    this._composite.uniforms.uDirectContactShadowSteps.value = enabled ? steps : 0;
  }

  /** Set maximum world-space ray length in meters for dynamic light screen-space contact shadows. */
  public setDirectContactShadowMaxDist(meters: number): void {
    this._directContactShadowMaxDist = Math.max(0, meters);
    this._composite.uniforms.uDirectContactShadowMaxDist.value = this._directContactShadowMaxDist;
  }

  /** Configure per-light screen-space contact shadow step count, ray reach, and camera view cutoff. */
  public setDirectContactShadowConfig(
    steps: number | null,
    maxRayDist?: number,
    maxViewDist?: number
  ): void {
    this._directContactShadowStepsOverride = steps === null ? null : Math.max(0, Math.round(steps));
    if (steps !== null) {
      this._directContactShadows = steps > 0;
    }
    if (maxRayDist !== undefined) {
      this._directContactShadowMaxDist = Math.max(0, maxRayDist);
      this._composite.uniforms.uDirectContactShadowMaxDist.value = this._directContactShadowMaxDist;
    }
    if (maxViewDist !== undefined) {
      this._directContactShadowViewMaxDist = Math.max(4, maxViewDist);
      this._composite.uniforms.uDirectContactShadowViewMaxDist.value =
        this._directContactShadowViewMaxDist;
    }
    const resolvedSteps =
      this._directContactShadowStepsOverride ?? this.budget.params.directContactShadowSteps;
    this._composite.uniforms.uDirectContactShadowSteps.value = this._directContactShadows
      ? resolvedSteps
      : 0;
  }

  /** Configure screen-space sun contact shadow step count (`0` = disabled) and max view distance (m). */
  public setSunContactShadows(steps: number, maxDist = 85.0): void {
    this._sunContactShadowSteps = Math.max(0, Math.round(steps));
    this._sunContactShadowMaxDist = Math.max(10, maxDist);
    this._composite.uniforms.uSunContactShadowSteps.value = this._sunContactShadowSteps;
    this._composite.uniforms.uSunContactShadowMaxDist.value = this._sunContactShadowMaxDist;
  }

  /** Override reflection intensity and/or SSR & world-SDF step counts independently of base quality tier. */
  public setReflectionOverrides(opts: {
    intensity?: number;
    ssrSteps?: number | null;
    ssrStepGrowth?: number | null;
    worldReflSteps?: number | null;
  }): void {
    if (opts.intensity !== undefined) {
      this._composite.uniforms.uReflectionIntensity.value = Math.max(0, opts.intensity);
    }
    if (opts.ssrSteps !== undefined) {
      this._ssrStepsOverride = opts.ssrSteps === null ? null : Math.max(0, Math.round(opts.ssrSteps));
    }
    if (opts.ssrStepGrowth !== undefined) {
      this._ssrStepGrowthOverride = opts.ssrStepGrowth;
    }
    if (opts.worldReflSteps !== undefined) {
      this._worldReflStepsOverride =
        opts.worldReflSteps === null ? null : Math.max(0, Math.round(opts.worldReflSteps));
    }
  }

  /** Override RC3D refresh interval (`null` = follow quality tier; `1` = every frame, `2` = every 2nd frame). */
  public setRcUpdateIntervalOverride(interval: number | null): void {
    this._rcUpdateIntervalOverride = interval === null ? null : Math.max(1, Math.round(interval));
  }

  /** Enable or disable smooth GPU Eye Adaptation (Auto-Exposure) for shaded vs sunlit views. */
  public setAutoExposureEnabled(enabled: boolean): void {
    this._autoExposureEnabled = enabled;
    this._autoExposurePipeline.uEnabled.value = enabled ? 1.0 : 0.0;
    this._composite.uniforms.uAutoExposureEnabled.value = enabled ? 1.0 : 0.0;
  }

  public isAutoExposureEnabled(): boolean {
    return this._autoExposureEnabled;
  }

  public setScreenSpaceStrength(value: number): void {
    this._composite.uniforms.uScreenSpaceStrength.value = Math.max(0, Math.min(1.5, value));
  }

  public setBloomStrength(value: number): void {
    if (this._composite.bloomNode?.strength) {
      this._composite.bloomNode.strength.value = Math.max(0, value);
    }
  }

  /** Enable or disable WebLumen cleanly (when false, `render()` falls back to stock `renderer.render()`). */
  /** Set exponential temporal smoothing alpha `(0.05..1.0]` for Cascade 0 GI momentum (`1.0` = instant). */
  public setTemporalBlend(alpha: number): void {
    this._temporalBlend = Math.max(0.05, Math.min(1.0, alpha));
  }

  public setEnabled(enabled: boolean): void {
    this._enabled = enabled;
    if (!enabled) {
      this._hasRenderedOpaqueDepth = false;
      this._hasBakedShHistory = false;
    }
  }

  public isEnabled(): boolean {
    return this._enabled;
  }

  /**
   * Asynchronously precompile all WebLumen compute shaders (Voxelizer, 3D SDF, RC3D, Tiled Lights)
   * and scene render pipelines off the main thread during startup loading screens.
   */
  public async prewarm(onProgress?: (progress: LumenPrewarmProgress) => void): Promise<void> {
    const computeNodes: any[] = [
      this._worldPipeline.voxelizeCompute,
      this._worldPipeline.sdfPassXCompute,
      this._worldPipeline.sdfPassYCompute,
      this._worldPipeline.sdfPassZCompute,
      this._rcPipeline.copyShPrevCompute,
      this._worldPipeline.lightVoxelsCompute,
      ...this._rcPipeline.traceComputes,
      ...this._rcPipeline.mergeComputes,
      this._rcPipeline.bakeShCompute,
      this._tiledLightPipeline.cullCompute,
    ];

    const totalCompute = computeNodes.length;
    onProgress?.({ stage: 'compute', completed: 0, total: totalCompute });

    const anyRenderer = this.renderer as any;
    if (typeof anyRenderer.compileComputeAsync === 'function') {
      for (let i = 0; i < totalCompute; i++) {
        await anyRenderer.compileComputeAsync(computeNodes[i]);
        onProgress?.({ stage: 'compute', completed: i + 1, total: totalCompute });
      }
    }

    onProgress?.({ stage: 'render', phase: 'scene_opaque', completed: 0, total: 1 });
    if (typeof anyRenderer.compileAsync === 'function') {
      const scenePass = this._composite.scenePass;
      const transparentPass = this._composite.transparentPass;
      const webniteProviders = this.proxies.getAttachedWebniteProviders();
      for (const provider of webniteProviders) {
        provider.setPrewarmVisible?.(true);
      }
      const tmpSize = new THREE.Vector2();
      const compileFilteredPassAsync = async (
        passNode: any,
        opaqueEnabled: boolean,
        transparentEnabled: boolean,
        phase: 'scene_opaque' | 'scene_transparent'
      ): Promise<void> => {
        if (!passNode) return;
        const prevRenderTarget = anyRenderer.getRenderTarget?.() ?? null;
        const prevMRT = anyRenderer.getMRT?.() ?? null;
        const prevContextNode = anyRenderer.contextNode;
        const prevOpaque = anyRenderer.opaque;
        const prevTransparent = anyRenderer.transparent;
        try {
          if (passNode.renderTarget) {
            passNode.renderTarget.samples =
              passNode.options?.samples === undefined
                ? anyRenderer.samples
                : passNode.options.samples;
          }
          if (
            typeof anyRenderer.getDrawingBufferSize === 'function' &&
            typeof passNode.setSize === 'function'
          ) {
            anyRenderer.getDrawingBufferSize(tmpSize);
            passNode.setSize(tmpSize.width, tmpSize.height);
          }
          if (passNode.renderTarget && typeof anyRenderer.setRenderTarget === 'function') {
            anyRenderer.setRenderTarget(passNode.renderTarget);
          }
          if (typeof anyRenderer.setMRT === 'function') {
            anyRenderer.setMRT(passNode._mrt ?? null);
          }
          if (passNode.contextNode !== null && passNode.contextNode !== undefined) {
            anyRenderer.contextNode =
              typeof passNode._getContextNode === 'function'
                ? passNode._getContextNode(this.renderer)
                : passNode.contextNode;
          }
          // Three.js PassNode.compileAsync omits opaque/transparent flags & progress forwarding,
          // which otherwise compiles every opaque mesh twice (once for MRT, once for transparentPass).
          anyRenderer.opaque = opaqueEnabled;
          anyRenderer.transparent = transparentEnabled;
          await anyRenderer.compileAsync(
            this.scene,
            this.camera,
            null,
            (ev: { loaded?: number; total?: number }) => {
              const total = Math.max(1, ev?.total ?? 1);
              const loaded = Math.min(total, ev?.loaded ?? 0);
              onProgress?.({ stage: 'render', phase, completed: loaded, total });
            }
          );
        } finally {
          anyRenderer.opaque = prevOpaque;
          anyRenderer.transparent = prevTransparent;
          if (typeof anyRenderer.setRenderTarget === 'function') {
            anyRenderer.setRenderTarget(prevRenderTarget);
          }
          if (typeof anyRenderer.setMRT === 'function') {
            anyRenderer.setMRT(prevMRT);
          }
          anyRenderer.contextNode = prevContextNode;
        }
      };
      try {
        // 1. Opaque MRT G-buffer pass (skip transparent meshes)
        if (scenePass) {
          await compileFilteredPassAsync(scenePass, true, false, 'scene_opaque');
        } else {
          await anyRenderer.compileAsync(this.scene, this.camera);
        }
        // 2. Transparent overlay pass (skip all opaque meshes & Webnite batches!)
        if (transparentPass) {
          onProgress?.({ stage: 'render', phase: 'scene_transparent', completed: 0, total: 1 });
          await compileFilteredPassAsync(transparentPass, false, true, 'scene_transparent');
          onProgress?.({ stage: 'render', phase: 'scene_transparent', completed: 1, total: 1 });
        }
      } finally {
        for (const provider of webniteProviders) {
          provider.setPrewarmVisible?.(false);
        }
      }
    }
    onProgress?.({ stage: 'render', phase: 'scene_transparent', completed: 1, total: 1 });
  }

  /**
   * Dispatch GPU compute passes (Voxel/SDF update if dirty, Surface Multi-Bounce Radiance,
   * 4-Cascade 3D Radiance Cascades Trace + Merge + L1 SH Bake, and 16x16 Tiled Light Culling).
   */
  public update(): void {
    if (!this._enabled) return;

    this.budget.recordFrame(typeof performance !== 'undefined' ? performance.now() : Date.now());
    const q = this.budget.params;

    // Sync quality parameters to GPU uniforms (respecting any explicit per-feature overrides)
    this._rcPipeline.uMaxTraceSteps.value = q.rcMaxSteps;
    this._composite.uniforms.uSsSteps.value = q.ssSteps;
    this._composite.uniforms.uSsrSteps.value = this._ssrStepsOverride ?? q.ssrSteps;
    this._composite.uniforms.uSsrStepGrowth.value = this._ssrStepGrowthOverride ?? q.ssrStepGrowth;
    this._composite.uniforms.uWorldReflSteps.value =
      this._worldReflStepsOverride ?? q.worldReflSteps;
    this._composite.uniforms.uDirectShadowSteps.value = q.directShadowSteps;
    const directContactSteps =
      this._directContactShadowStepsOverride ?? q.directContactShadowSteps;
    this._composite.uniforms.uDirectContactShadowSteps.value = this._directContactShadows
      ? directContactSteps
      : 0;
    this._composite.uniforms.uDirectContactShadowMaxDist.value = this._directContactShadowMaxDist;
    this._composite.uniforms.uDirectContactShadowViewMaxDist.value =
      this._directContactShadowViewMaxDist;
    this._composite.uniforms.uSunContactShadowSteps.value = this._sunContactShadowSteps;
    this._composite.uniforms.uSunContactShadowMaxDist.value = this._sunContactShadowMaxDist;
    this._composite.uniforms.uFrameIndex.value = this._frameCounter;

    // Sync camera matrices for Tiled Lights & Hybrid Composite
    this.camera.updateMatrixWorld();
    this.renderer.getSize(this._renderSize);
    const dpr = this.renderer.getPixelRatio();
    const vpW = Math.max(1, Math.round(this._renderSize.x * dpr));
    const vpH = Math.max(1, Math.round(this._renderSize.y * dpr));

    this._tiledLightPipeline.syncCamera(this.camera, vpW, vpH, this.lights.activeCount);
    (this._composite.uniforms.uProjMatrix.value as THREE.Matrix4).copy(this.camera.projectionMatrix);
    this._composite.uniforms.uProjScaleX.value = this.camera.projectionMatrix.elements[0];
    (this._composite.uniforms.uProjMatrixInv.value as THREE.Matrix4).copy(
      this.camera.projectionMatrixInverse
    );
    (this._composite.uniforms.uCameraWorldMatrix.value as THREE.Matrix4).copy(
      this.camera.matrixWorld
    );
    (this._composite.uniforms.uCameraViewMatrix.value as THREE.Matrix4).copy(
      this.camera.matrixWorldInverse
    );
    this.camera.getWorldPosition(this._composite.uniforms.uCameraPos.value as THREE.Vector3);
    this._composite.uniforms.uTilesX.value = this._tiledLightPipeline.tilesX;
    this._composite.uniforms.uTilesY.value = this._tiledLightPipeline.tilesY;
    this._composite.sssHandle?.updateCamera(this.camera);

    // Sync scene.fog automatically so distant fogged geometry never glows through horizon fog
    const fog = this.scene.fog;
    if (fog instanceof THREE.Fog) {
      this._composite.uniforms.uFogMode.value = 1;
      this._composite.uniforms.uFogNear.value = fog.near;
      this._composite.uniforms.uFogFar.value = fog.far;
    } else if (fog instanceof THREE.FogExp2) {
      this._composite.uniforms.uFogMode.value = 2;
      this._composite.uniforms.uFogDensity.value = fog.density;
    } else {
      this._composite.uniforms.uFogMode.value = 0;
    }

    if (this._renderMode === 'off') {
      this._frameCounter++;
      return;
    }

    const computeQueue: any[] = [];

    // 1. Update world-space Voxel/SDF volume when static/bounds dirty OR on dynamic refresh cadence
    const forceVoxel =
      this._worldVolumeDirty || this.proxies.isDirty || this.proxies.hasStaleWebniteStaticSources();
    const dynamicVoxelDue =
      this.proxies.hasDynamicSources() && this._frameCounter % this._voxelUpdateInterval === 0;
    const needsVoxelUpdate = forceVoxel || dynamicVoxelDue;

    const wantsWorld = this._renderMode === 'hybrid' || this._renderMode === 'world-only';
    const rcInterval = this._rcUpdateIntervalOverride ?? q.rcUpdateInterval;
    const shouldRefreshRC = this._frameCounter % rcInterval === 0 || forceVoxel;

    // Prepare race-free previous-grid uniforms & snapshot before lighting/baking RC3D
    if (wantsWorld && shouldRefreshRC) {
      const currMin = this._worldPipeline.uniforms.uGridMin.value as THREE.Vector3;
      const currInv = this._worldPipeline.uniforms.uInvGridSize.value as THREE.Vector3;
      const jumpDist = Math.hypot(
        this._worldCenter[0] - this._lastBakedCenter.x,
        this._worldCenter[1] - this._lastBakedCenter.y,
        this._worldCenter[2] - this._lastBakedCenter.z
      );
      const isTeleport = !this._hasBakedShHistory || jumpDist > this._worldHalfExtentXZ * 1.5;

      (this._worldPipeline.uniforms.uPrevGridMin.value as THREE.Vector3).copy(
        isTeleport ? currMin : this._lastBakedGridMin
      );
      (this._worldPipeline.uniforms.uPrevInvGridSize.value as THREE.Vector3).copy(
        isTeleport ? currInv : this._lastBakedInvGridSize
      );
      this._worldPipeline.uniforms.uTemporalBlend.value = isTeleport ? 1.0 : this._temporalBlend;
      computeQueue.push(this._rcPipeline.copyShPrevCompute);
    }

    if (wantsWorld && needsVoxelUpdate && shouldRefreshRC) {
      const volumeBounds: LumenVolumeBounds = {
        min: [
          this._worldCenter[0] - this._worldHalfExtentXZ,
          this._worldCenter[1] - this._worldHeightY * 0.5,
          this._worldCenter[2] - this._worldHalfExtentXZ,
        ],
        max: [
          this._worldCenter[0] + this._worldHalfExtentXZ,
          this._worldCenter[1] + this._worldHeightY * 0.5,
          this._worldCenter[2] + this._worldHalfExtentXZ,
        ],
        voxelSize: [
          (this._worldHalfExtentXZ * 2) / VOXEL_DIM_X,
          this._worldHeightY / VOXEL_DIM_Y,
          (this._worldHalfExtentXZ * 2) / VOXEL_DIM_Z,
        ],
      };
      this.proxies.syncToGPU(this._worldVolumeDirty, volumeBounds);
      this._worldPipeline.uniforms.uProxyCount.value = this.proxies.activeCount;
      computeQueue.push(
        this._worldPipeline.voxelizeCompute,
        this._worldPipeline.sdfPassXCompute,
        this._worldPipeline.sdfPassYCompute,
        this._worldPipeline.sdfPassZCompute
      );
      this._worldVolumeDirty = false;
      this._worldDirtyCounter++;
    }

    // 2. Surface Radiance Injection + 4-Cascade 3D Radiance Cascades + Temporal Momentum L1 SH Bake
    if (wantsWorld && shouldRefreshRC) {
      this._worldPipeline.uniforms.uLightCount.value = this.lights.activeCount;
      computeQueue.push(
        this._worldPipeline.lightVoxelsCompute,
        ...this._rcPipeline.traceComputes,
        ...this._rcPipeline.mergeComputes,
        this._rcPipeline.bakeShCompute
      );
    }

    // 3. 16x16 Screen-Tile Analytic Many-Light Culling
    computeQueue.push(this._tiledLightPipeline.cullCompute);

    this.renderer.compute(computeQueue);

    if (wantsWorld && shouldRefreshRC) {
      this._lastBakedGridMin.copy(this._worldPipeline.uniforms.uGridMin.value as THREE.Vector3);
      this._lastBakedInvGridSize.copy(
        this._worldPipeline.uniforms.uInvGridSize.value as THREE.Vector3
      );
      this._lastBakedCenter.set(this._worldCenter[0], this._worldCenter[1], this._worldCenter[2]);
      this._hasBakedShHistory = true;
    }

    this._frameCounter++;
  }

  /**
   * Execute GPU lighting compute passes and render the scene through WebLumen's
   * Hybrid MRT `PostProcessing` pipeline (or stock `renderer.render()` when disabled).
   */
  public render(): void {
    if (!this._enabled) {
      this._hasRenderedOpaqueDepth = false;
      this.renderer.render(this.scene, this.camera);
      return;
    }
    this.update();
    this._renderPipeline.render();
    this._hasRenderedOpaqueDepth = true;
    this._dispatchAutoExposure();
  }

  private _dispatchAutoExposure(): void {
    if (!this._autoExposureEnabled || this._renderMode === 'off') return;
    const sp = this._composite?.scenePass;
    const rt = sp?.renderTarget as THREE.RenderTarget | undefined;
    const textures = (rt as any)?.textures as THREE.Texture[] | undefined;
    const beautyTex =
      (typeof sp?.getTexture === 'function' ? sp.getTexture('output') : null) ??
      textures?.[0] ??
      rt?.texture ??
      null;
    const albedoTex =
      (typeof sp?.getTexture === 'function' ? sp.getTexture('albedoMetal') : null) ??
      textures?.[1] ??
      null;
    const depthTex =
      ((typeof sp?.getTexture === 'function' ? sp.getTexture('depth') : null) as
        | THREE.Texture
        | null) ??
      ((rt?.depthTexture as THREE.Texture | null | undefined) ?? null);
    if (!rt || !beautyTex || !albedoTex || !depthTex || rt.width <= 0 || rt.height <= 0) return;

    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const frameDt =
      this._lastExposureTimeMs > 0
        ? Math.max(0.001, Math.min(0.08, (nowMs - this._lastExposureTimeMs) * 0.001))
        : 0.016;
    this._lastExposureTimeMs = nowMs;
    this._autoExposureAccumDt = Math.min(0.25, this._autoExposureAccumDt + frameDt);

    const exposureFrame = this._autoExposureFrameCounter++;
    if (exposureFrame >= 2 && exposureFrame % this._autoExposureInterval !== 0) {
      return;
    }

    const dt = Math.max(0.001, this._autoExposureAccumDt);
    this._autoExposureAccumDt = 0;

    // Time-of-day aware eye adaptation range calibrated for real linear PBR luminances:
    // - Bright sunlit midday views (avgLum ~0.11) settle at ~0.95x-1.0x (rich, crisp contrast!)
    // - Zooming into deep building shadows (avgLum ~0.05) smoothly opens exposure up to ~1.52x!
    // - Night stays tightly bounded (0.96x..1.06x) so evening/night mood is preserved cleanly.
    const sunI = this._sunSkyState.sunIntensity;
    const dayFactor = Math.max(0, Math.min(1, (sunI - 0.4) / 1.8));
    this._autoExposurePipeline.uDt.value = dt;
    this._autoExposurePipeline.uEnabled.value = 1.0;
    this._autoExposurePipeline.uMinExposure.value = 0.96 + (0.86 - 0.96) * dayFactor;
    this._autoExposurePipeline.uMaxExposure.value = 1.06 + (1.52 - 1.06) * dayFactor;
    this._autoExposurePipeline.uKeyValue.value = 0.105;
    this._autoExposurePipeline.uIndirectEstimate.value =
      Math.max(0.05, this._sunSkyState.skyIntensity * (0.2 + 0.04 * dayFactor));

    this._autoExposurePipeline.bindTextures(beautyTex, albedoTex, depthTex, rt.width, rt.height);
    const computeNode = this._autoExposurePipeline.getComputeNode();
    if (computeNode) {
      this.renderer.compute([computeNode]);
    }
  }

  /**
   * Returns the opaque scene `DepthTexture` and pixel dimensions populated by the most recent
   * WebLumen MRT pass (ideal for downstream GPU Hi-Z occlusion culling in `WebniteSystem`).
   * Returns `null` before the first rendered frame or while WebLumen is disabled.
   */
  public getSceneDepthTarget(): {
    readonly texture: THREE.DepthTexture;
    readonly width: number;
    readonly height: number;
  } | null {
    if (!this._enabled || !this._hasRenderedOpaqueDepth) return null;
    const rt = this._composite?.scenePass?.renderTarget as THREE.RenderTarget | undefined;
    const depthTex = rt?.depthTexture as THREE.DepthTexture | null | undefined;
    if (!rt || !depthTex || rt.width <= 0 || rt.height <= 0) return null;
    return { texture: depthTex, width: rt.width, height: rt.height };
  }

  public getStats(): LumenStats {
    return {
      enabled: this._enabled,
      renderMode: this._renderMode,
      visualizationMode: this._vizMode,
      quality: this.budget.preset,
      activeQualityTier: this.budget.activeTier,
      voxelResolution: [VOXEL_DIM_X, VOXEL_DIM_Y, VOXEL_DIM_Z],
      totalVoxels: VOXEL_TOTAL_COUNT,
      cascadeCount: RC3D_CASCADE_COUNT,
      totalCascadeRays: RC3D_TOTAL_RAYS,
      staticProxyCount: this.proxies.staticCount,
      dynamicProxyCount: this.proxies.dynamicCount,
      activeLightCount: this.lights.activeCount,
      screenTiles: [this._tiledLightPipeline.tilesX, this._tiledLightPipeline.tilesY],
      smoothedFps: Math.round(this.budget.smoothedFps * 10) / 10,
      worldVolumeDirtyCount: this._worldDirtyCounter,
    };
  }

  public dispose(): void {
    (this._renderPipeline as any).dispose?.();
  }
}
