import * as THREE from 'three';
import { StorageBufferAttribute } from 'three/webgpu';
import {
  MAX_LIGHTS_PER_TILE,
  MAX_LUMEN_LIGHTS,
  type LumenLight,
  type LumenLightKind,
} from '../types.js';

/**
 * Interleaved vec4 stride per dynamic light in `lightBuffer`:
 *   [0] = vec4(posX, posY, posZ, range)
 *   [1] = vec4(colorR, colorG, colorB, intensity)
 *   [2] = vec4(dirOrEndX, dirOrEndY, dirOrEndZ, kindFloat)  // 0=point, 1=spot, 2=tube, 3=rect
 *   [3] = vec4(cosInner, cosOuter, radius, flags)           // flags = (contributeGI ? 2 : 0) + clamp(shadowStrength, 0, 1)
 */
export const LIGHT_VEC4_STRIDE = 4;

export const LIGHT_KIND_TO_INT: Record<LumenLightKind, number> = {
  point: 0,
  spot: 1,
  tube: 2,
  rect: 3,
};

function readVec3(
  v: readonly [number, number, number] | THREE.Vector3 | undefined,
  fallback: [number, number, number]
): [number, number, number] {
  if (!v) return fallback;
  if (v instanceof THREE.Vector3) return [v.x, v.y, v.z];
  return [v[0], v[1], v[2]];
}

function readColor(c: readonly [number, number, number] | THREE.Color): [number, number, number] {
  if (c instanceof THREE.Color) return [c.r, c.g, c.b];
  return [c[0], c[1], c[2]];
}

/**
 * Manages up to `MAX_LUMEN_LIGHTS` dynamic analytic lights (`point`, `spot`, `tube`, `rect`)
 * feeding BOTH WebLumen's 2D Screen-Tile Analytic Direct Pass AND its 3D Radiance Cascades
 * indirect bounce injector.
 */
export class LightRegistry {
  public readonly lightDataArray: Float32Array;
  public readonly lightBuffer: StorageBufferAttribute;

  private _lights: LumenLight[] = [];
  private _activeCount = 0;

  constructor(maxLights = MAX_LUMEN_LIGHTS) {
    this.lightDataArray = new Float32Array(maxLights * LIGHT_VEC4_STRIDE * 4);
    this.lightBuffer = new StorageBufferAttribute(this.lightDataArray, 4);
  }

  public get activeCount(): number {
    return this._activeCount;
  }

  public get lights(): readonly LumenLight[] {
    return this._lights;
  }

  public setLights(lights: readonly LumenLight[], cameraPos?: THREE.Vector3): void {
    const list = lights.slice(0, MAX_LUMEN_LIGHTS);
    // Prioritize lights nearest the camera whenever total lights exceed a single tile's budget,
    // so foreground car headlights, taillights & nearby lamps never lose tile slots to distant lights.
    if (cameraPos && list.length > MAX_LIGHTS_PER_TILE) {
      const cx = cameraPos.x;
      const cy = cameraPos.y;
      const cz = cameraPos.z;
      list.sort((a, b) => {
        const [ax, ay, az] = readVec3(a.position, [0, 0, 0]);
        const [bx, by, bz] = readVec3(b.position, [0, 0, 0]);
        const da = Math.max(0, Math.hypot(ax - cx, ay - cy, az - cz) - a.range * 0.45);
        const db = Math.max(0, Math.hypot(bx - cx, by - cy, bz - cz) - b.range * 0.45);
        return da - db;
      });
    }
    this._lights = list;
    this.syncToGPU();
  }

  public syncToGPU(): void {
    const arr = this.lightDataArray;
    const count = Math.min(this._lights.length, MAX_LUMEN_LIGHTS);
    let written = 0;

    for (let i = 0; i < count; i++) {
      const l = this._lights[i];
      if (l.intensity <= 1e-4 || l.range <= 1e-3) continue;

      const [px, py, pz] = readVec3(l.position, [0, 0, 0]);
      const [cr, cg, cb] = readColor(l.color);
      let [dx, dy, dz] = readVec3(l.directionOrEnd, [0, -1, 0]);
      const kindInt = LIGHT_KIND_TO_INT[l.kind];

      // Normalize direction for spot / rect; keep raw endpoint for tube!
      if (l.kind === 'spot' || l.kind === 'rect') {
        const len = Math.hypot(dx, dy, dz) || 1;
        dx /= len;
        dy /= len;
        dz /= len;
      }

      const cosInner = Math.cos(l.innerAngle ?? 0.35);
      const cosOuter = Math.cos(Math.max(l.outerAngle ?? 0.72, (l.innerAngle ?? 0.35) + 0.02));
      const radius = Math.max(0.05, l.radius ?? (l.kind === 'tube' ? 0.14 : 0.25));
      const rawShadowStrength =
        l.castShadows === false
          ? 0
          : l.shadowStrength !== undefined
            ? Math.max(0, Math.min(1, l.shadowStrength))
            : 1;
      const contributeGI = l.contributeGI !== false ? 2 : 0;
      const flags = contributeGI + rawShadowStrength;

      const base = written * LIGHT_VEC4_STRIDE * 4;
      arr[base + 0] = px;
      arr[base + 1] = py;
      arr[base + 2] = pz;
      arr[base + 3] = l.range;

      arr[base + 4] = cr;
      arr[base + 5] = cg;
      arr[base + 6] = cb;
      arr[base + 7] = l.intensity;

      arr[base + 8] = dx;
      arr[base + 9] = dy;
      arr[base + 10] = dz;
      arr[base + 11] = kindInt;

      arr[base + 12] = cosInner;
      arr[base + 13] = cosOuter;
      arr[base + 14] = radius;
      arr[base + 15] = flags;

      written++;
    }

    this._activeCount = written;
    this.lightBuffer.needsUpdate = true;
  }
}
