import * as THREE from 'three';
import { Node, RenderPipeline, type WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  abs,
  clamp,
  convertToTexture,
  exp,
  float,
  getViewPosition,
  max,
  mix,
  mrt,
  output,
  pass,
  screenUV,
  smoothstep,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { smaa } from 'three/addons/tsl/display/SMAANode.js';

export interface SeparableSSSOptions {
  /**
   * Maximum world-space outer scattering radius in meters (default `0.0095` = 9.5 mm outer Red tail,
   * corresponding to ~3.2 mm Red, ~1.0 mm Green, and ~0.35 mm Blue dermal diffusion lengths).
   */
  readonly sssWidthMeters?: number;
  /** Overall SSSSS diffusion blend strength in `[0..1]` (default `1.0`). */
  readonly sssStrength?: number;
  /** Depth-discontinuity falloff sharpness (default `12000`, ~9 mm bilateral cutoff). */
  readonly depthFalloff?: number;
}

export interface SeparableSSSNodeHandle {
  readonly outputNode: any;
  readonly uniforms: {
    readonly uProjMatrixInv: any;
    readonly uProjScaleX: any;
    readonly uAspect: any;
    readonly uSssWidthMeters: any;
    readonly uSssStrength: any;
  };
  updateCamera(camera: THREE.PerspectiveCamera): void;
}

/**
 * Custom TSL Node that emits `builder.context.sssSpecular` (populated by skin lighting models
 * that split pure diffuse vs. pure dual-lobe specular) or `vec4(0)` for all non-skin materials.
 */
class SSSSpecularMRTNode extends Node {
  constructor() {
    super('vec4');
  }

  public override setup(builder: any): any {
    const spec = builder?.__sssSpecularProp ?? builder?.context?.sssSpecular;
    return spec ? vec4(spec, float(0.0)) : vec4(0.0, 0.0, 0.0, 0.0);
  }
}

/**
 * Physically calibrated 9-tap separable Jimenez RGB human skin diffusion kernel.
 * Each RGB channel sums strictly to `1.0`:
 *  - Red reaches ~4x further than Green and ~9x further than Blue -> produces the authentic
 *    soft reddish-peach dermal scatter band across cheek/nose shadow terminators while naturally
 *    smoothing diffuse pores completely out of the diffuse channel!
 */
export const SSSSS_SKIN_KERNEL = {
  center: [0.16, 0.42, 0.78] as const,
  taps: [
    { offset: 0.16, weight: [0.16, 0.21, 0.095] as const },
    { offset: 0.42, weight: [0.15, 0.065, 0.013] as const },
    { offset: 0.75, weight: [0.08, 0.012, 0.002] as const },
    { offset: 1.0, weight: [0.03, 0.003, 0.0] as const },
  ] as const,
} as const;

/**
 * Create a 2-pass WebGPU TSL Jimenez Separable Screen-Space Subsurface Scattering (SSSSS) node graph.
 *
 * When `specularTex` is supplied (diffuse-only mode, used by `ScreenSpaceSSSPipeline`),
 * `colorTex` contains **diffuse lighting only** on skin pixels; the 2-pass millimeter-scaled RGB
 * bilateral filter blurs ONLY diffuse lighting (smoothing out diffuse pores and creating a warm
 * reddish scatter band along shadow terminators), and then adds `specularTex.rgb` back 100%
 * UN-BLURRED so dual-lobe specular highlights and micro-pore relief remain razor-sharp!
 */
export function createSeparableSSSNode(
  colorTex: any,
  depthTex: any,
  options: SeparableSSSOptions = {},
  specularTex?: any,
): SeparableSSSNodeHandle {
  const uProjMatrixInv = uniform(new THREE.Matrix4());
  const uProjScaleX = uniform(1.0);
  const uAspect = uniform(1.7777);
  const uSssWidthMeters = uniform(options.sssWidthMeters ?? 0.0095);
  const uSssStrength = uniform(options.sssStrength ?? 1.0);
  const depthFalloff = float(options.depthFalloff ?? 12000.0);

  const decodeSkinMask = (alpha: any) => clamp(float(1.0).sub(alpha).div(0.85), 0.0, 1.0);

  const buildDirectionalPass = (srcTex: any, isVertical: boolean) =>
    Fn(() => {
      const uvCoord = screenUV;
      const centerSample = srcTex.sample(uvCoord);
      const centerSkinMask = decodeSkinMask(centerSample.a);
      const maskStrength = clamp(centerSkinMask.mul(uSssStrength), 0.0, 1.0);

      const centerDepth = depthTex.sample(uvCoord).r;
      const isSkin = maskStrength.greaterThan(0.01).and(centerDepth.lessThan(0.9999));

      // Exact linear view-space depth in meters so kernel size is calibrated strictly in millimetres!
      const centerViewPos = getViewPosition(uvCoord, centerDepth, uProjMatrixInv);
      const centerLinearZ = max(centerViewPos.z.negate(), float(0.06));

      // Perspective-projected UV radius = (widthMeters * (0.5 / tan(fovX/2))) / linearDepthMeters
      const radiusU = clamp(
        uSssWidthMeters.mul(uProjScaleX).div(centerLinearZ),
        float(0.0003),
        float(0.028),
      );
      const axisStep = isVertical ? vec2(float(0.0), radiusU.mul(uAspect)) : vec2(radiusU, float(0.0));

      const wC = vec3(
        SSSSS_SKIN_KERNEL.center[0],
        SSSSS_SKIN_KERNEL.center[1],
        SSSSS_SKIN_KERNEL.center[2],
      );
      let accum: any = centerSample.rgb.mul(wC);

      for (const tap of SSSSS_SKIN_KERNEL.taps) {
        const tapW = vec3(tap.weight[0], tap.weight[1], tap.weight[2]);
        for (const sign of [-1.0, 1.0] as const) {
          const sUv = clamp(uvCoord.add(axisStep.mul(float(tap.offset * sign))), vec2(0.001), vec2(0.999));
          const sSample = srcTex.sample(sUv);
          const sMask = decodeSkinMask(sSample.a);
          const sDepth = depthTex.sample(sUv).r;
          const sViewPos = getViewPosition(sUv, sDepth, uProjMatrixInv);
          const sLinearZ = max(sViewPos.z.negate(), float(0.06));

          const dz = abs(sLinearZ.sub(centerLinearZ));
          const depthGate = exp(dz.mul(dz).negate().mul(depthFalloff));
          const matGate = smoothstep(0.04, 0.22, sMask);
          const gate = depthGate.mul(matGate);

          // Jimenez fallback-to-center preserves energy and prevents dark silhouette halos
          const sColor = mix(centerSample.rgb, sSample.rgb, gate);
          accum = accum.add(sColor.mul(tapW));
        }
      }

      const finalBlend = isSkin.select(maskStrength, float(0.0));
      let outRgb: any = mix(centerSample.rgb, accum, finalBlend);

      // Re-combine un-blurred Dual-Lobe Specular strictly after the Vertical diffuse blur pass!
      if (isVertical && specularTex) {
        outRgb = outRgb.add(specularTex.sample(uvCoord).rgb);
      }

      const outAlpha = isVertical ? float(1.0) : centerSample.a;
      return vec4(outRgb, outAlpha);
    })();

  const horizPass = buildDirectionalPass(colorTex, false);
  const horizTex = convertToTexture(horizPass, null, null, { depthBuffer: false });
  const vertPass = buildDirectionalPass(horizTex, true);

  return {
    outputNode: vertPass,
    uniforms: {
      uProjMatrixInv,
      uProjScaleX,
      uAspect,
      uSssWidthMeters,
      uSssStrength,
    },
    updateCamera(camera: THREE.PerspectiveCamera) {
      camera.updateMatrixWorld();
      uProjMatrixInv.value.copy(camera.projectionMatrixInverse);
      const fovRad = THREE.MathUtils.degToRad(camera.fov);
      const aspect = Math.max(0.1, camera.aspect);
      const projScaleY = 0.5 / Math.max(0.05, Math.tan(fovRad * 0.5));
      uProjScaleX.value = projScaleY / aspect;
      uAspect.value = aspect;
    },
  };
}

/**
 * Custom TSL Node that emits `builder.__hairOpticalDepthProp` (`-ln(1 - alpha)`) for single-pass
 * exact log-transmittance Weighted Blended OIT hair materials, or `vec4(0)` otherwise.
 */
class HairOpticalDepthMRTNode extends Node {
  constructor() {
    super('vec4');
  }

  public override setup(builder: any): any {
    const tau = builder?.__hairOpticalDepthProp;
    return tau ? vec4(tau, float(0.0), float(0.0), float(0.0)) : vec4(0.0, 0.0, 0.0, 0.0);
  }
}

function isWboitHairMaterial(mat: any): boolean {
  if (!mat) return false;
  if (Array.isArray(mat)) return mat.some((m) => m?.userData?.wboitHair === true);
  return mat.userData?.wboitHair === true;
}

/**
 * Create a single-pass exact log-transmittance Weighted Blended OIT (WBOIT) pass for sub-pixel
 * translucent strand hair (`material.userData.wboitHair = true`), sharing the opaque depth buffer!
 *
 * Also wraps `transparentPass.updateBefore` so regular transparent overlays (eye occlusion, tear
 * meniscus, glass) and WBOIT hair never double-render into each other's passes.
 */
export function createHairWboitPass(
  scene: THREE.Scene,
  camera: THREE.PerspectiveCamera,
  depthTexture: any,
  transparentPass: any,
): {
  readonly hairOitPass: any;
  readonly accumTex: any;
  readonly opticalDepthTex: any;
  compositeOver(baseRgb: any, uvCoord: any): any;
} {
  // Filter regular transparentPass to skip WBOIT hair meshes
  const origTransBefore = transparentPass.updateBefore.bind(transparentPass);
  transparentPass.updateBefore = (frame: any) => {
    const hidden: THREE.Object3D[] = [];
    scene.traverse((obj: any) => {
      if (obj.isMesh && obj.visible && isWboitHairMaterial(obj.material)) {
        obj.visible = false;
        hidden.push(obj);
      }
    });
    try {
      return origTransBefore(frame);
    } finally {
      for (const o of hidden) o.visible = true;
    }
  };

  // Dedicated 2-attachment HalfFloat MRT (16 bytes/sample <= WebGPU 32-byte limit)
  const hairOitPass = pass(scene, camera, {
    depthTexture,
  } as any);
  hairOitPass.opaque = false;
  hairOitPass.transparent = true;
  hairOitPass.autoClearDepth = false;
  hairOitPass.autoClearStencil = false;
  hairOitPass.autoClearColor = true;
  hairOitPass.setMRT(
    mrt({
      output,
      hairOpticalDepth: new HairOpticalDepthMRTNode(),
    }),
  );

  const tmpClear = new THREE.Color();
  const origHairBefore = hairOitPass.updateBefore.bind(hairOitPass);
  hairOitPass.updateBefore = (frame: any) => {
    const r = frame.renderer;
    const prevBg = scene.background;
    r.getClearColor(tmpClear);
    const prevAlpha = r.getClearAlpha();
    scene.background = null;
    r.setClearColor(0x000000, 0);

    // Render ONLY WBOIT hair meshes into this pass!
    const hidden: THREE.Object3D[] = [];
    scene.traverse((obj: any) => {
      if (obj.isMesh && obj.visible && !isWboitHairMaterial(obj.material)) {
        const mat = obj.material;
        const isTrans = Array.isArray(mat) ? mat.some((m: any) => m?.transparent) : Boolean(mat?.transparent);
        if (isTrans) {
          obj.visible = false;
          hidden.push(obj);
        }
      }
    });

    try {
      return origHairBefore(frame);
    } finally {
      for (const o of hidden) o.visible = true;
      scene.background = prevBg;
      r.setClearColor(tmpClear, prevAlpha);
    }
  };

  const accumTex = hairOitPass.getTextureNode('output');
  const opticalDepthTex = hairOitPass.getTextureNode('hairOpticalDepth');

  return {
    hairOitPass,
    accumTex,
    opticalDepthTex,
    compositeOver(baseRgb: any, uvCoord: any) {
      const accum = accumTex.sample(uvCoord);
      const tau = max(opticalDepthTex.sample(uvCoord).r, float(0.0));
      const revealage = exp(tau.negate());
      const avgHairColor = accum.rgb.div(max(accum.a, float(0.0001)));
      const hasHair = smoothstep(0.0005, 0.004, tau);
      const blended = baseRgb.mul(revealage).add(avgHairColor.mul(float(1.0).sub(revealage)));
      return mix(baseRgb, blended, hasHair);
    },
  };
}

/**
 * Standalone Three.js WebGPU Diffuse-Only Separable Screen-Space Subsurface Scattering +
 * Single-Pass Log-Transmittance WBOIT Hair + SMAA pipeline.
 *
 * Uses lean 2-attachment MRTs (16 bytes/sample <= WebGPU 32-byte limit):
 *  - Scene pass: `output` (pure diffuse on skin) + `specularOut` (pure un-blurred dual-lobe specular)
 *  - Hair OIT pass: `output` (weighted accum RGBA) + `hairOpticalDepth` (`-ln(1 - alpha)`)
 */
export class ScreenSpaceSSSPipeline {
  public readonly renderer: WebGPURenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;

  private readonly _scenePass: any;
  private readonly _transparentPass: any;
  private readonly _hairOit: ReturnType<typeof createHairWboitPass>;
  private readonly _sss: SeparableSSSNodeHandle;
  private readonly _pipeline: RenderPipeline;
  private _enabled = true;

  constructor(
    renderer: WebGPURenderer,
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
    options: SeparableSSSOptions = {},
  ) {
    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;

    this._scenePass = pass(scene, camera);
    this._scenePass.transparent = false;
    this._scenePass.setMRT(
      mrt({
        output,
        specularOut: new SSSSpecularMRTNode(),
      }),
    );

    // Separate transparent overlay pass (eye occlusion shells, tear meniscus, glass) sharing opaque depth
    this._transparentPass = pass(scene, camera, {
      depthTexture: this._scenePass.renderTarget.depthTexture,
    } as any);
    this._transparentPass.opaque = false;
    this._transparentPass.transparent = true;
    this._transparentPass.autoClearDepth = false;
    this._transparentPass.autoClearStencil = false;
    this._transparentPass.autoClearColor = true;

    const tmpClear = new THREE.Color();
    const origBefore = this._transparentPass.updateBefore.bind(this._transparentPass);
    this._transparentPass.updateBefore = (frame: any) => {
      const r = frame.renderer;
      const prevBg = scene.background;
      r.getClearColor(tmpClear);
      const prevAlpha = r.getClearAlpha();
      scene.background = null;
      r.setClearColor(0x000000, 0);
      try {
        return origBefore(frame);
      } finally {
        scene.background = prevBg;
        r.setClearColor(tmpClear, prevAlpha);
      }
    };

    // Single-pass exact log-transmittance WBOIT hair pass (depth-tested against opaque head/body!)
    this._hairOit = createHairWboitPass(
      scene,
      camera,
      this._scenePass.renderTarget.depthTexture,
      this._transparentPass,
    );

    const diffuseTex = this._scenePass.getTextureNode('output');
    const specularTex = this._scenePass.getTextureNode('specularOut');
    const depthTex = this._scenePass.getTextureNode('depth');
    const transTex = this._transparentPass.getTextureNode('output');

    this._sss = createSeparableSSSNode(diffuseTex, depthTex, options, specularTex);

    const composited = Fn(() => {
      const base = this._sss.outputNode;
      const trans = transTex.sample(screenUV);
      const a = clamp(trans.a, 0.0, 1.0);
      const withOverlays = base.rgb.mul(float(1.0).sub(a)).add(trans.rgb);
      const withHair = this._hairOit.compositeOver(withOverlays, screenUV);
      return vec4(withHair, float(1.0));
    })();

    const compositedTex = convertToTexture(composited, null, null, { depthBuffer: false });
    this._pipeline = new RenderPipeline(renderer);
    this._pipeline.outputNode = smaa(compositedTex);
  }

  public setEnabled(enabled: boolean): void {
    this._enabled = enabled;
  }

  public setStrength(strength: number): void {
    this._sss.uniforms.uSssStrength.value = Math.max(0, Math.min(1, strength));
  }

  public setWidthMeters(widthMeters: number): void {
    this._sss.uniforms.uSssWidthMeters.value = Math.max(0.001, Math.min(0.03, widthMeters));
  }

  public render(): void {
    if (!this._enabled) {
      this.renderer.render(this.scene, this.camera);
      return;
    }
    this._sss.updateCamera(this.camera);
    this._pipeline.render();
  }

  public dispose(): void {
    this._scenePass.dispose?.();
    this._transparentPass.dispose?.();
    this._hairOit.hairOitPass.dispose?.();
    this._pipeline.dispose?.();
  }
}
