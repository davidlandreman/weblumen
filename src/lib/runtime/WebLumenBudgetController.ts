import type { LumenQualityPreset } from '../types.js';

export type ResolvedQualityTier = 'low' | 'medium' | 'high';

export interface QualityTierParams {
  readonly tier: ResolvedQualityTier;
  /** Number of SDF sphere-trace steps per Radiance Cascade ray. */
  readonly rcMaxSteps: number;
  /** Number of screen-space horizon samples per pixel for near-field AO/GI. */
  readonly ssSteps: number;
  /** Number of ray-march steps for screen-space reflections (SSR). */
  readonly ssrSteps: number;
  /** Per-step exponential growth factor for SSR so every tier reaches the same ~22 m range. */
  readonly ssrStepGrowth: number;
  /** World SDF reflection steps when SSR misses. */
  readonly worldReflSteps: number;
  /** SDF shadow trace steps per tiled direct light. */
  readonly directShadowSteps: number;
  /** Screen-space contact shadow march steps per shadow-casting tiled direct light. */
  readonly directContactShadowSteps: number;
  /** Refresh full RC3D every N frames (1 = every frame, 2 = amortized). */
  readonly rcUpdateInterval: number;
}

export const QUALITY_TIER_PARAMS: Readonly<Record<ResolvedQualityTier, QualityTierParams>> = {
  low: {
    tier: 'low',
    rcMaxSteps: 10,
    ssSteps: 4,
    ssrSteps: 18,
    ssrStepGrowth: 1.21,
    worldReflSteps: 14,
    directShadowSteps: 6,
    directContactShadowSteps: 3,
    rcUpdateInterval: 2,
  },
  medium: {
    tier: 'medium',
    rcMaxSteps: 14,
    ssSteps: 6,
    ssrSteps: 26,
    ssrStepGrowth: 1.15,
    worldReflSteps: 18,
    directShadowSteps: 8,
    directContactShadowSteps: 4,
    rcUpdateInterval: 1,
  },
  high: {
    tier: 'high',
    rcMaxSteps: 20,
    ssSteps: 8,
    ssrSteps: 34,
    ssrStepGrowth: 1.11,
    worldReflSteps: 24,
    directShadowSteps: 12,
    directContactShadowSteps: 6,
    rcUpdateInterval: 1,
  },
};

/**
 * Adaptive quality & performance budget controller for `WebLumenSystem`
 * (mirroring `WebniteBudgetController`'s adaptive FPS philosophy).
 */
export class WebLumenBudgetController {
  public preset: LumenQualityPreset;
  public targetFps: number;

  private _activeTier: ResolvedQualityTier;
  private _smoothedFps = 60;
  private _lastFrameMs = 0;
  private _cooldownFrames = 0;

  constructor(preset: LumenQualityPreset = 'medium', targetFps = 60) {
    this.preset = preset;
    this.targetFps = Math.max(24, Math.min(144, targetFps));
    this._activeTier = preset === 'adaptive-fps' ? 'medium' : preset;
  }

  public setPreset(preset: LumenQualityPreset): void {
    this.preset = preset;
    if (preset !== 'adaptive-fps') {
      this._activeTier = preset;
    }
  }

  public get activeTier(): ResolvedQualityTier {
    return this._activeTier;
  }

  public get params(): QualityTierParams {
    return QUALITY_TIER_PARAMS[this._activeTier];
  }

  public get smoothedFps(): number {
    return this._smoothedFps;
  }

  /** Record a frame timestamp (ms) and adapt quality tier if `preset === 'adaptive-fps'`. */
  public recordFrame(nowMs: number): void {
    if (this._lastFrameMs === 0) {
      this._lastFrameMs = nowMs;
      this._cooldownFrames = 15;
      return;
    }
    const dtMs = Math.max(1, Math.min(250, nowMs - this._lastFrameMs));
    const instFps = 1000 / dtMs;
    this._smoothedFps = this._smoothedFps * 0.9 + instFps * 0.1;
    this._lastFrameMs = nowMs;

    if (this.preset !== 'adaptive-fps') {
      this._activeTier = this.preset;
      return;
    }

    if (this._cooldownFrames > 0) {
      this._cooldownFrames--;
      return;
    }

    if (this._smoothedFps < this.targetFps * 0.84) {
      if (this._activeTier === 'high') {
        this._activeTier = 'medium';
        this._cooldownFrames = 45;
      } else if (this._activeTier === 'medium') {
        this._activeTier = 'low';
        this._cooldownFrames = 45;
      }
    } else if (this._smoothedFps > this.targetFps * 0.96) {
      if (this._activeTier === 'low') {
        this._activeTier = 'medium';
        this._cooldownFrames = 90;
      } else if (this._activeTier === 'medium') {
        this._activeTier = 'high';
        this._cooldownFrames = 90;
      }
    }
  }
}
