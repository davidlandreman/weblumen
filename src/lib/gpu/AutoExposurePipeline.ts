import * as THREE from 'three';
import {
  Fn,
  If,
  Loop,
  clamp,
  dot,
  exp,
  float,
  floor,
  int,
  ivec2,
  log,
  max,
  mix,
  select,
  storage,
  textureLoad,
  uint,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import { StorageBufferAttribute } from 'three/webgpu';

const METER_GRID_X = 8;
const METER_GRID_Y = 8;

/**
 * Zero-readback GPU Eye Adaptation (Auto-Exposure) pass for WebLumen.
 *
 * Samples a center-weighted 8x8 grid of the previous frame's MRT `beauty`, `albedo`,
 * and `depth` textures in a single 1-thread WebGPU compute pass, computes geometric-mean
 * log luminance, and smoothly adapts exposure with asymmetric pupil momentum (faster
 * darkening in bright sun, gentler brightening when entering deep street-canyon shadows).
 *
 * Writes `vec4(currentExposure, smoothedLogLum, targetExposure, initialized)` to
 * `exposureBuffer`, which `HybridCompositeGraph` reads directly on the GPU.
 */
export class AutoExposurePipeline {
  /** 1-element GPU vec4 buffer: `[currentExposure, smoothedLogLum, targetExposure, initialized]`. */
  public readonly exposureBuffer: StorageBufferAttribute;

  public readonly uSrcWidth = uniform(1, 'uint');
  public readonly uSrcHeight = uniform(1, 'uint');
  public readonly uDt = uniform(0.016);
  public readonly uKeyValue = uniform(0.105);
  public readonly uMinExposure = uniform(0.86);
  public readonly uMaxExposure = uniform(1.52);
  public readonly uAdaptUpSpeed = uniform(1.85);
  public readonly uAdaptDownSpeed = uniform(2.8);
  public readonly uIndirectEstimate = uniform(0.14);
  public readonly uEnabled = uniform(1.0);

  private _boundBeautyTex: THREE.Texture | null = null;
  private _boundAlbedoTex: THREE.Texture | null = null;
  private _boundDepthTex: THREE.Texture | null = null;
  private _computeNode: any = null;

  constructor() {
    this.exposureBuffer = new StorageBufferAttribute(
      new Float32Array([1.0, Math.log(0.105), 1.0, 0.0]),
      4
    );
  }

  /**
   * Bind the MRT textures populated by `scenePass` and rebuild the 1-thread metering
   * compute node only if the underlying render target textures changed (e.g. on resize).
   */
  public bindTextures(
    beautyTex: THREE.Texture | null,
    albedoTex: THREE.Texture | null,
    depthTex: THREE.Texture | null,
    width: number,
    height: number
  ): void {
    this.uSrcWidth.value = Math.max(1, Math.round(width));
    this.uSrcHeight.value = Math.max(1, Math.round(height));

    if (!beautyTex || !albedoTex || !depthTex) {
      this._boundBeautyTex = null;
      this._boundAlbedoTex = null;
      this._boundDepthTex = null;
      this._computeNode = null;
      return;
    }

    if (
      beautyTex !== this._boundBeautyTex ||
      albedoTex !== this._boundAlbedoTex ||
      depthTex !== this._boundDepthTex
    ) {
      this._boundBeautyTex = beautyTex;
      this._boundAlbedoTex = albedoTex;
      this._boundDepthTex = depthTex;
      this._computeNode = this._buildCompute(beautyTex, albedoTex, depthTex);
    }
  }

  public getComputeNode(): any {
    return this._computeNode;
  }

  private _buildCompute(
    beautyTex: THREE.Texture,
    albedoTex: THREE.Texture,
    depthTex: THREE.Texture
  ): any {
    const expRW = storage(this.exposureBuffer, 'vec4', 1);

    return Fn(() => {
      const prev = expRW.element(uint(0));
      const prevExp = prev.x;
      const prevLogLum = prev.y;
      const wasInit = prev.w;

      If(this.uEnabled.lessThan(0.5), () => {
        expRW.element(uint(0)).assign(vec4(float(1.0), prevLogLum, float(1.0), float(0.0)));
      }).Else(() => {
        const wF = max(float(this.uSrcWidth), float(1.0));
        const hF = max(float(this.uSrcHeight), float(1.0));
        const maxXF = max(wF.sub(1.0), float(0.0));
        const maxYF = max(hF.sub(1.0), float(0.0));

        const logLumSum = float(0.0).toVar();
        const weightSum = float(1e-4).toVar();

        Loop(METER_GRID_Y, ({ i: gy }: any) => {
          const v = float(gy).add(0.5).div(float(METER_GRID_Y));
          // Center-weighted metering across street & architectural facades (avoids over-weighting dark road bottom)
          const dv = v.sub(0.48);
          const py = int(clamp(floor(v.mul(hF)), float(0.0), maxYF));

          Loop(METER_GRID_X, ({ i: gx }: any) => {
            const u = float(gx).add(0.5).div(float(METER_GRID_X));
            const du = u.sub(0.5);
            const px = int(clamp(floor(u.mul(wF)), float(0.0), maxXF));
            const coord = ivec2(px, py);

            // Center-weighted Gaussian metering kernel
            const spatialW = exp(du.mul(du).add(dv.mul(dv)).mul(-3.2));
            const d = float(textureLoad(depthTex as any, coord, int(0)) as any);

            // Weight sky pixels lightly so looking near the skyline never crushes street shadows
            const isGeo = d.lessThan(0.9999);
            const sampleW = select(isGeo, spatialW, spatialW.mul(0.06));

            const directRgb = textureLoad(beautyTex as any, coord, int(0)).rgb;
            const albedoRgb = textureLoad(albedoTex as any, coord, int(0)).rgb;
            const estRgb = select(
              isGeo,
              directRgb.add(albedoRgb.mul(this.uIndirectEstimate)),
              directRgb.add(vec3(this.uIndirectEstimate))
            );
            const lum = dot(max(estRgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
            const clampedLum = clamp(lum, 0.006, 4.0);

            logLumSum.addAssign(log(clampedLum).mul(sampleW));
            weightSum.addAssign(sampleW);
          });
        });

        const avgLogLum = logLumSum.div(weightSum);
        const avgLum = exp(avgLogLum);
        const targetExp = clamp(
          this.uKeyValue.div(max(avgLum, float(0.012))),
          this.uMinExposure,
          this.uMaxExposure
        );

        // Asymmetric smooth pupil adaptation (faster tightening in bright light, smooth opening in shade)
        const rate = select(
          targetExp.greaterThan(prevExp),
          this.uAdaptUpSpeed,
          this.uAdaptDownSpeed
        );
        const alpha = float(1.0).sub(exp(clamp(this.uDt, 0.001, 0.08).mul(rate).negate()));
        const nextExp = select(wasInit.greaterThan(0.5), mix(prevExp, targetExp, alpha), targetExp);
        const nextLogLum = select(
          wasInit.greaterThan(0.5),
          mix(prevLogLum, avgLogLum, alpha),
          avgLogLum
        );

        expRW.element(uint(0)).assign(vec4(nextExp, nextLogLum, targetExp, float(1.0)));
      });
    })().compute(1);
  }
}
