import * as THREE from 'three';
import { Fn, clamp, dot, float, max, mix, pow, smoothstep, uniform, vec3 } from 'three/tsl';
import type { LumenSunSkyState } from '../types.js';

interface SkyKeyframe {
  hour: number;
  sunElev: number; // radians
  sunAzim: number; // radians
  sunColor: THREE.Color;
  sunIntensity: number;
  zenith: THREE.Color;
  horizon: THREE.Color;
  ground: THREE.Color;
  skyIntensity: number;
}

const SKY_KEYFRAMES: readonly SkyKeyframe[] = [
  {
    hour: 0,
    sunElev: 0.48,
    sunAzim: 2.4,
    sunColor: new THREE.Color('#6f93cf'),
    sunIntensity: 0.16,
    zenith: new THREE.Color('#050914'),
    horizon: new THREE.Color('#0f1a2e'),
    ground: new THREE.Color('#06080d'),
    skyIntensity: 0.35,
  },
  {
    hour: 5.5,
    sunElev: 0.12,
    sunAzim: -0.75,
    sunColor: new THREE.Color('#ff8e52'),
    sunIntensity: 1.2,
    zenith: new THREE.Color('#1c335c'),
    horizon: new THREE.Color('#e08a62'),
    ground: new THREE.Color('#28201d'),
    skyIntensity: 0.65,
  },
  {
    hour: 10.5,
    sunElev: 0.88,
    sunAzim: 0.68,
    sunColor: new THREE.Color('#fff4e2'),
    sunIntensity: 2.35,
    zenith: new THREE.Color('#4d82c8'),
    horizon: new THREE.Color('#b6d6ee'),
    ground: new THREE.Color('#5a5348'),
    skyIntensity: 0.85,
  },
  {
    hour: 14.5,
    sunElev: 0.82,
    sunAzim: 1.52,
    sunColor: new THREE.Color('#fff2dc'),
    sunIntensity: 2.3,
    zenith: new THREE.Color('#5085cb'),
    horizon: new THREE.Color('#bdd8ee'),
    ground: new THREE.Color('#564f45'),
    skyIntensity: 0.84,
  },
  {
    hour: 18.2,
    sunElev: 0.18,
    sunAzim: 2.38,
    sunColor: new THREE.Color('#ff7b3d'),
    sunIntensity: 1.95,
    zenith: new THREE.Color('#1f2d59'),
    horizon: new THREE.Color('#f07d4c'),
    ground: new THREE.Color('#2d201c'),
    skyIntensity: 0.82,
  },
  {
    hour: 20.5,
    sunElev: 0.42,
    sunAzim: 2.55,
    sunColor: new THREE.Color('#6f93cf'),
    sunIntensity: 0.18,
    zenith: new THREE.Color('#060b19'),
    horizon: new THREE.Color('#122038'),
    ground: new THREE.Color('#070a10'),
    skyIntensity: 0.38,
  },
  {
    hour: 24,
    sunElev: 0.48,
    sunAzim: 2.4,
    sunColor: new THREE.Color('#6f93cf'),
    sunIntensity: 0.16,
    zenith: new THREE.Color('#050914'),
    horizon: new THREE.Color('#0f1a2e'),
    ground: new THREE.Color('#06080d'),
    skyIntensity: 0.35,
  },
];

/**
 * Sample physically balanced Day / Sunset / Night sky & sun lighting parameters for any hour [0..24].
 */
export function sampleTimeOfDaySky(hour: number, target?: LumenSunSkyState): LumenSunSkyState {
  const h = ((hour % 24) + 24) % 24;
  let a = SKY_KEYFRAMES[0];
  let b = SKY_KEYFRAMES[SKY_KEYFRAMES.length - 1];
  for (let i = 0; i < SKY_KEYFRAMES.length - 1; i++) {
    if (h >= SKY_KEYFRAMES[i].hour && h <= SKY_KEYFRAMES[i + 1].hour) {
      a = SKY_KEYFRAMES[i];
      b = SKY_KEYFRAMES[i + 1];
      break;
    }
  }
  const span = Math.max(1e-4, b.hour - a.hour);
  const t = Math.max(0, Math.min(1, (h - a.hour) / span));
  const s = t * t * (3 - 2 * t);

  const elev = a.sunElev + (b.sunElev - a.sunElev) * s;
  const azim = a.sunAzim + (b.sunAzim - a.sunAzim) * s;
  const cosE = Math.cos(elev);

  const out: LumenSunSkyState = target ?? {
    sunDirection: new THREE.Vector3(),
    sunColor: new THREE.Color(),
    sunIntensity: 1,
    skyZenithColor: new THREE.Color(),
    skyHorizonColor: new THREE.Color(),
    groundColor: new THREE.Color(),
    skyIntensity: 1,
    hour: h,
  };

  out.sunDirection.set(Math.cos(azim) * cosE, Math.sin(elev), Math.sin(azim) * cosE).normalize();
  out.sunColor.copy(a.sunColor).lerp(b.sunColor, s);
  out.sunIntensity = a.sunIntensity + (b.sunIntensity - a.sunIntensity) * s;
  out.skyZenithColor.copy(a.zenith).lerp(b.zenith, s);
  out.skyHorizonColor.copy(a.horizon).lerp(b.horizon, s);
  out.groundColor.copy(a.ground).lerp(b.ground, s);
  out.skyIntensity = a.skyIntensity + (b.skyIntensity - a.skyIntensity) * s;
  out.hour = h;
  return out;
}

/**
 * Shared GPU uniform bundle + inline TSL procedural sky evaluator used by BOTH:
 *  - 3D Radiance Cascades (Cascade 3 ray misses -> real sky color + sun halo!)
 *  - Hybrid Glossy Reflections (world trace miss -> real time-of-day sky reflections!)
 */
export class DynamicSkyUniforms {
  public readonly uSunDir = uniform(new THREE.Vector3(0.45, 0.78, 0.42).normalize());
  public readonly uSunColor = uniform(new THREE.Color('#fff4e2'));
  public readonly uSunIntensity = uniform(3.0);
  public readonly uSkyZenith = uniform(new THREE.Color('#2d66bd'));
  public readonly uSkyHorizon = uniform(new THREE.Color('#b6d6f0'));
  public readonly uGroundColor = uniform(new THREE.Color('#4d463c'));
  public readonly uSkyIntensity = uniform(1.1);

  public sync(state: LumenSunSkyState): void {
    this.uSunDir.value.copy(state.sunDirection).normalize();
    this.uSunColor.value.copy(state.sunColor);
    this.uSunIntensity.value = state.sunIntensity;
    this.uSkyZenith.value.copy(state.skyZenithColor);
    this.uSkyHorizon.value.copy(state.skyHorizonColor);
    this.uGroundColor.value.copy(state.groundColor);
    this.uSkyIntensity.value = state.skyIntensity;
  }

  /**
   * Build a TSL node evaluating the HDR sky radiance along any world-space unit direction `dir`.
   * Includes Rayleigh horizon-to-zenith gradient, ground bounce hemisphere, and Mie solar halo.
   */
  public evaluateSkyNode = (dir: any, includeSunDisk = false) => {
    const evalFn = Fn(([d]: [any]) => {
      const up = clamp(d.y, -1.0, 1.0);
      const skyGrad = pow(clamp(up, 0.0, 1.0), float(0.78));
      const upperSky = mix(this.uSkyHorizon, this.uSkyZenith, skyGrad);
      const lowerSky = mix(
        this.uSkyHorizon.mul(0.55),
        this.uGroundColor,
        smoothstep(0.0, 0.35, up.negate())
      );
      const base = mix(lowerSky, upperSky, smoothstep(-0.04, 0.04, up));

      // Mie forward scattering halo around sun (warm glow at sunset, subtle at noon/night)
      const sunCos = max(dot(d, this.uSunDir), float(0.0));
      const halo = pow(sunCos, float(12.0)).mul(0.28).mul(this.uSunIntensity.mul(0.45));
      const sunTerm = includeSunDisk
        ? halo.add(pow(sunCos, float(240.0)).mul(this.uSunIntensity).mul(2.2))
        : halo;

      return base.mul(this.uSkyIntensity).add(this.uSunColor.mul(sunTerm));
    });
    return evalFn(dir);
  };
}
