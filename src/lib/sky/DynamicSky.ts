import * as THREE from 'three';
import { Fn, clamp, cos, dot, float, max, mix, pow, select, sin, smoothstep, uniform, vec3 } from 'three/tsl';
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
    sunColor: new THREE.Color('#fff5e3'),
    sunIntensity: 3.15,
    zenith: new THREE.Color('#235ebc'),
    horizon: new THREE.Color('#9bc4e8'),
    ground: new THREE.Color('#706556'),
    skyIntensity: 0.58,
  },
  {
    hour: 12.5,
    sunElev: 1.04,
    sunAzim: 1.12,
    sunColor: new THREE.Color('#fff8ec'),
    sunIntensity: 3.45,
    zenith: new THREE.Color('#1f59b8'),
    horizon: new THREE.Color('#94c0e6'),
    ground: new THREE.Color('#756958'),
    skyIntensity: 0.55,
  },
  {
    hour: 14.5,
    sunElev: 0.84,
    sunAzim: 1.54,
    sunColor: new THREE.Color('#fff1da'),
    sunIntensity: 3.05,
    zenith: new THREE.Color('#2761bc'),
    horizon: new THREE.Color('#a4c8e8'),
    ground: new THREE.Color('#6d6152'),
    skyIntensity: 0.6,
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
      // Physical Rayleigh airmass gradient brings rich azure zenith lower toward the skyline
      const upPos = clamp(up, 0.0, 1.0);
      const skyGrad = select(
        upPos.greaterThan(1e-5),
        pow(max(upPos, float(1e-5)), float(0.62)),
        float(0.0)
      );
      const upperSky = mix(this.uSkyHorizon, this.uSkyZenith, skyGrad);
      const lowerSky = mix(
        this.uSkyHorizon.mul(0.5),
        this.uGroundColor,
        smoothstep(0.0, 0.35, up.negate())
      );
      const base = mix(lowerSky, upperSky, smoothstep(-0.04, 0.04, up));

      // Mie forward scattering halo around sun (warm glow at sunset, crisp aura at noon)
      const sunCos = max(dot(d, this.uSunDir), float(0.0));
      const safeSunCos = max(sunCos, float(1e-5));
      const halo = select(
        sunCos.greaterThan(1e-4),
        pow(safeSunCos, float(10.0)),
        float(0.0)
      )
        .mul(0.24)
        .mul(this.uSunIntensity.mul(0.38));
      const sunDisk = select(
        sunCos.greaterThan(0.9),
        pow(safeSunCos, float(260.0)),
        float(0.0)
      )
        .mul(this.uSunIntensity)
        .mul(1.8);
      const sunTerm = includeSunDisk ? halo.add(sunDisk) : halo;

      const skyRad = base.mul(this.uSkyIntensity).add(this.uSunColor.mul(sunTerm));
      if (!includeSunDisk) {
        // Chromatic adaptation balance for indirect GI sky rays:
        // In linear HDR space a saturated azure zenith has ~34x more blue than red, which turns
        // shaded street canyons electric cobalt. Gently temper chroma by 36% during bright daylight
        // so shadows remain rich, crisp cool-steel daylight shade without washing out contrast.
        const dayMaskGi = smoothstep(0.45, 1.8, this.uSunIntensity);
        const skyLum = dot(skyRad, vec3(0.2126, 0.7152, 0.0722));
        const neutralSky = vec3(skyLum);
        return mix(skyRad, neutralSky, dayMaskGi.mul(0.36));
      }

      // Delicate high-altitude sunlit cirrus wisps on the background sky dome during daylight
      const dayMask = smoothstep(0.45, 1.6, this.uSunIntensity);
      const elevFade = smoothstep(0.05, 0.28, up).mul(
        float(1.0).sub(smoothstep(0.55, 0.98, up))
      );
      const domeScale = float(1.0).div(max(up, float(0.08)).add(0.16));
      const cx = d.x.mul(domeScale);
      const cz = d.z.mul(domeScale);
      const warp = sin(cx.mul(0.65).add(cz.mul(0.42))).mul(0.55);
      const w1 = sin(cx.mul(1.15).add(warp).add(cz.mul(0.25))).mul(
        cos(cz.mul(0.85).sub(cx.mul(0.35)))
      );
      const w2 = sin(cx.mul(2.4).sub(cz.mul(1.55)).add(warp.mul(1.4))).mul(0.5);
      const cirrus = smoothstep(0.22, 0.82, w1.mul(0.65).add(w2.mul(0.35)).add(0.35));
      const cirrusCol = mix(this.uSkyHorizon, this.uSunColor, float(0.65));
      return skyRad.add(cirrusCol.mul(cirrus).mul(elevFade).mul(dayMask).mul(0.22));
    });
    return evalFn(dir);
  };
}
