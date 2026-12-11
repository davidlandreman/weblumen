import * as THREE from 'three';
import { StorageBufferAttribute } from 'three/webgpu';
import {
  MAX_LUMEN_PROXIES,
  type LumenProxy,
  type LumenVolumeBounds,
  type WebniteProxyProviderLike,
} from '../types.js';

/**
 * Interleaved vec4 stride per proxy in `proxyBuffer`:
 *   [0] = vec4(cx, cy, cz, kind)           // kind: 0 = OBB box, 1 = sphere
 *   [1] = vec4(hx, hy, hz, roughness)
 *   [2] = vec4(ax.x, ax.y, ax.z, 0)        // orthonormal local X axis
 *   [3] = vec4(ay.x, ay.y, ay.z, 0)        // orthonormal local Y axis
 *   [4] = vec4(albedo.r, albedo.g, albedo.b, 1.0)
 *   [5] = vec4(emissive.r, emissive.g, emissive.b, 0.0)
 * (Local Z axis is recovered cleanly in shader as cross(ax, ay)!)
 */
export const PROXY_VEC4_STRIDE = 6;

const _tmpBox = new THREE.Box3();
const _tmpCenter = new THREE.Vector3();
const _tmpSize = new THREE.Vector3();
const _tmpAxisX = new THREE.Vector3();
const _tmpAxisY = new THREE.Vector3();
const _tmpAxisZ = new THREE.Vector3();
const _tmpMat4 = new THREE.Matrix4();
const _tmpColor = new THREE.Color();

function extractMaterialColor(mat: THREE.Material | THREE.Material[] | undefined): {
  albedo: [number, number, number];
  emissive: [number, number, number];
  roughness: number;
} {
  const m = Array.isArray(mat) ? mat[0] : mat;
  let albedo: [number, number, number] = [0.65, 0.65, 0.65];
  let emissive: [number, number, number] = [0, 0, 0];
  let roughness = 0.8;

  if (m) {
    const anyMat = m as any;
    if (anyMat.color instanceof THREE.Color) {
      albedo = [anyMat.color.r, anyMat.color.g, anyMat.color.b];
    }
    if (anyMat.emissive instanceof THREE.Color) {
      const ei = typeof anyMat.emissiveIntensity === 'number' ? anyMat.emissiveIntensity : 1.0;
      emissive = [anyMat.emissive.r * ei, anyMat.emissive.g * ei, anyMat.emissive.b * ei];
    }
    if (typeof anyMat.roughness === 'number') {
      roughness = anyMat.roughness;
    }
  }
  return { albedo, emissive, roughness };
}

/**
 * Extract an oriented bounding box (OBB) proxy from a single `THREE.Mesh` using its
 * geometry local bounding box + `matrixWorld`, preserving rotation and scale accurately.
 */
export function extractMeshProxy(mesh: THREE.Mesh, matrixWorld?: THREE.Matrix4): LumenProxy | null {
  const geo = mesh.geometry;
  if (!geo) return null;
  if (!geo.boundingBox) geo.computeBoundingBox();
  if (!geo.boundingBox || geo.boundingBox.isEmpty()) return null;

  const mw = matrixWorld ?? mesh.matrixWorld;
  _tmpBox.copy(geo.boundingBox);
  _tmpBox.getCenter(_tmpCenter);
  _tmpBox.getSize(_tmpSize);
  _tmpSize.multiplyScalar(0.5);

  const e = mw.elements;
  _tmpAxisX.set(e[0], e[1], e[2]);
  _tmpAxisY.set(e[4], e[5], e[6]);
  _tmpAxisZ.set(e[8], e[9], e[10]);

  const sx = _tmpAxisX.length();
  const sy = _tmpAxisY.length();
  const sz = _tmpAxisZ.length();
  if (sx < 1e-5 || sy < 1e-5 || sz < 1e-5) return null;

  _tmpAxisX.divideScalar(sx);
  _tmpAxisY.divideScalar(sy);
  _tmpAxisZ.divideScalar(sz);

  // Transform local bbox center into world space
  _tmpCenter.applyMatrix4(mw);

  const { albedo, emissive, roughness } = extractMaterialColor(mesh.material);

  return {
    kind: 'box',
    center: [_tmpCenter.x, _tmpCenter.y, _tmpCenter.z],
    halfExtents: [
      Math.max(_tmpSize.x * sx, 0.08),
      Math.max(_tmpSize.y * sy, 0.08),
      Math.max(_tmpSize.z * sz, 0.08),
    ],
    axisX: [_tmpAxisX.x, _tmpAxisX.y, _tmpAxisX.z],
    axisY: [_tmpAxisY.x, _tmpAxisY.y, _tmpAxisY.z],
    axisZ: [_tmpAxisZ.x, _tmpAxisZ.y, _tmpAxisZ.z],
    albedo,
    emissive,
    roughness,
  };
}

function proxyOverlapsVolume(p: LumenProxy, min: readonly [number, number, number], max: readonly [number, number, number], pad: number): boolean {
  const hx = p.halfExtents[0];
  const hy = p.halfExtents[1];
  const hz = p.halfExtents[2];
  let ex = hx;
  let ey = hy;
  let ez = hz;
  if (p.kind !== 'sphere' && p.axisX && p.axisY) {
    const ax = p.axisX;
    const ay = p.axisY;
    const az = p.axisZ ?? [
      ax[1] * ay[2] - ax[2] * ay[1],
      ax[2] * ay[0] - ax[0] * ay[2],
      ax[0] * ay[1] - ax[1] * ay[0],
    ];
    ex = Math.abs(ax[0]) * hx + Math.abs(ay[0]) * hy + Math.abs(az[0]) * hz;
    ey = Math.abs(ax[1]) * hx + Math.abs(ay[1]) * hy + Math.abs(az[1]) * hz;
    ez = Math.abs(ax[2]) * hx + Math.abs(ay[2]) * hy + Math.abs(az[2]) * hz;
  }
  const cx = p.center[0];
  const cy = p.center[1];
  const cz = p.center[2];
  return (
    cx + ex >= min[0] - pad &&
    cx - ex <= max[0] + pad &&
    cy + ey >= min[1] - pad &&
    cy - ey <= max[1] + pad &&
    cz + ez >= min[2] - pad &&
    cz - ez <= max[2] + pad
  );
}

function proxyPriorityScore(p: LumenProxy, volCenterX: number, volCenterY: number, volCenterZ: number): number {
  const dx = p.center[0] - volCenterX;
  const dy = p.center[1] - volCenterY;
  const dz = p.center[2] - volCenterZ;
  const distSq = dx * dx + dy * dy + dz * dz;
  const maxExt = Math.max(p.halfExtents[0], p.halfExtents[1], p.halfExtents[2], 0.5);
  // Large structural proxies (ground slabs, tall buildings) and closer objects sort first (smaller score)
  return distSq / (maxExt * maxExt + 4.0);
}

function collectObjectProxies(root: THREE.Object3D, minExtent: number, target: LumenProxy[]): number {
  root.updateMatrixWorld(true);
  let added = 0;
  const isLargeEnough = (p: LumenProxy) =>
    Math.max(p.halfExtents[0], p.halfExtents[1], p.halfExtents[2]) * 2 >= minExtent;

  root.traverse((obj) => {
    if (!obj.visible) return;
    if ((obj as THREE.InstancedMesh).isInstancedMesh) {
      const inst = obj as THREE.InstancedMesh;
      for (let i = 0; i < inst.count; i++) {
        inst.getMatrixAt(i, _tmpMat4);
        _tmpMat4.premultiply(inst.matrixWorld);
        const proxy = extractMeshProxy(inst, _tmpMat4);
        if (proxy && isLargeEnough(proxy)) {
          if (inst.instanceColor) {
            inst.getColorAt(i, _tmpColor);
            target.push({
              ...proxy,
              albedo: [
                proxy.albedo[0] * _tmpColor.r,
                proxy.albedo[1] * _tmpColor.g,
                proxy.albedo[2] * _tmpColor.b,
              ],
            });
          } else {
            target.push(proxy);
          }
          added++;
        }
      }
    } else if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      // Skip transparent/sky helper meshes or empty proxy meshes (like Webnite proxy meshes)
      if (!mesh.geometry?.attributes?.position) return;
      const mat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
      if (mat && (mat as THREE.Material).transparent && (mat as THREE.Material).opacity < 0.5) {
        return;
      }
      const proxy = extractMeshProxy(mesh);
      if (proxy && isLargeEnough(proxy)) {
        target.push(proxy);
        added++;
      }
    }
  });
  return added;
}

/**
 * Manages static & dynamic world-space geometry proxies (standard Three.js meshes,
 * manual OBB/sphere proxies, and attached `WebniteSystem` coarse cluster proxies)
 * packed into a single GPU storage buffer for the 3D Voxel/SDF pipeline.
 */
export class ProxyRegistry {
  public readonly proxyDataArray: Float32Array;
  public readonly proxyBuffer: StorageBufferAttribute;

  private readonly _staticProxies: LumenProxy[] = [];
  private readonly _staticGroups = new Map<string, LumenProxy[]>();
  private readonly _dynamicProxies: LumenProxy[] = [];
  private readonly _dynamicObjects: Array<{ obj: THREE.Object3D; minExtent: number }> = [];
  private readonly _webniteProviders = new Set<WebniteProxyProviderLike>();
  private _webniteStaticCache: LumenProxy[] = [];
  private _webniteStaticCacheKey = '';
  private _lastWebniteStaticStateKey = '';

  private _activeCount = 0;
  private _staticCount = 0;
  private _dynamicCount = 0;
  private _dirty = true;

  constructor(maxProxies = MAX_LUMEN_PROXIES) {
    this.proxyDataArray = new Float32Array(maxProxies * PROXY_VEC4_STRIDE * 4);
    this.proxyBuffer = new StorageBufferAttribute(this.proxyDataArray, 4);
  }

  public get activeCount(): number {
    return this._activeCount;
  }

  public get staticCount(): number {
    return this._staticCount;
  }

  public get dynamicCount(): number {
    return this._dynamicCount;
  }

  public get isDirty(): boolean {
    return this._dirty;
  }

  public markDirty(): void {
    this._dirty = true;
  }

  /** Add a manual static OBB or sphere proxy (e.g. a wall, floor, or procedural building box). */
  public addStaticProxy(proxy: LumenProxy): this {
    this._staticProxies.push(proxy);
    this._dirty = true;
    return this;
  }

  /** Clear all static proxies (both ungrouped and named groups). */
  public clearStaticProxies(): this {
    this._staticProxies.length = 0;
    this._staticGroups.clear();
    this._dirty = true;
    return this;
  }

  /** Replace a named group of manual static proxies without affecting other static groups. */
  public setStaticProxyGroup(key: string, proxies: readonly LumenProxy[]): this {
    this._staticGroups.set(key, proxies.slice());
    this._dirty = true;
    return this;
  }

  /** Replace a named static proxy group by extracting OBBs from a `THREE.Object3D` subtree. */
  public setStaticObjectGroup(key: string, root: THREE.Object3D, minExtent = 0.45): number {
    const list: LumenProxy[] = [];
    const added = collectObjectProxies(root, minExtent, list);
    this._staticGroups.set(key, list);
    this._dirty = true;
    return added;
  }

  /** Remove a named static proxy group. */
  public removeStaticGroup(key: string): this {
    if (this._staticGroups.delete(key)) {
      this._dirty = true;
    }
    return this;
  }

  /**
   * Traverse any `THREE.Object3D` hierarchy and extract static OBB proxies from all
   * visible `THREE.Mesh` and `THREE.InstancedMesh` children whose largest extent >= `minExtent`
   * (filtering out tiny sub-voxel details like lenses or handles that would bloat into coarse voxels).
   */
  public addStaticObject(root: THREE.Object3D, minExtent = 0.45): number {
    const added = collectObjectProxies(root, minExtent, this._staticProxies);
    if (added > 0) this._dirty = true;
    return added;
  }

  /**
   * Register a moving `THREE.Object3D` (e.g. driving vehicle or sliding door) updated per frame.
   * Sub-meshes smaller than `minExtent` (default `0.45 m`, such as headlight lenses) are skipped
   * so they don't bloat into coarse glowing voxel blocks.
   */
  public addDynamicObject(obj: THREE.Object3D, minExtent = 0.45): this {
    if (!this._dynamicObjects.some((e) => e.obj === obj)) {
      this._dynamicObjects.push({ obj, minExtent });
      this._dirty = true;
    }
    return this;
  }

  /** Replace manual per-frame dynamic proxies (e.g. moving props or custom SDF blockers). */
  public setDynamicProxies(proxies: readonly LumenProxy[]): this {
    this._dynamicProxies.length = 0;
    for (let i = 0; i < proxies.length; i++) {
      this._dynamicProxies.push(proxies[i]);
    }
    this._dirty = true;
    return this;
  }

  /** Attach a `WebniteSystem` (duck-typed) so its coarse root clusters automatically stamp into GI. */
  public attachWebnite(provider: WebniteProxyProviderLike): this {
    this._webniteProviders.add(provider);
    this._webniteStaticCacheKey = '';
    this._lastWebniteStaticStateKey = '';
    this._dirty = true;
    return this;
  }

  public detachWebnite(provider: WebniteProxyProviderLike): this {
    if (this._webniteProviders.delete(provider)) {
      this._webniteStaticCacheKey = '';
      this._lastWebniteStaticStateKey = '';
      this._dirty = true;
    }
    return this;
  }

  public getAttachedWebniteProviders(): ReadonlySet<WebniteProxyProviderLike> {
    return this._webniteProviders;
  }

  private _computeWebniteStaticStateKey(): string {
    if (this._webniteProviders.size === 0) return '';
    let key = '';
    for (const provider of this._webniteProviders) {
      const enabled = provider.isEnabled() ? 1 : 0;
      const rev =
        typeof provider.getStaticProxyRevision === 'function'
          ? provider.getStaticProxyRevision()
          : provider.getRevision();
      key += `${enabled}:${rev};`;
    }
    return key;
  }

  /**
   * Returns `true` when any attached Webnite provider's static GI proxy revision or enabled
   * state changed since the last `syncToGPU()`, allowing static-only scenes to re-voxelize
   * immediately on edits while skipping redundant per-frame rescans in steady state.
   */
  public hasStaleWebniteStaticSources(): boolean {
    if (this._webniteProviders.size === 0) return false;
    return this._computeWebniteStaticStateKey() !== this._lastWebniteStaticStateKey;
  }

  public hasDynamicSources(): boolean {
    if (this._dynamicObjects.length > 0 || this._dynamicProxies.length > 0) {
      return true;
    }
    for (const provider of this._webniteProviders) {
      if (!provider.isEnabled()) continue;
      if (typeof provider.hasDynamicProxyBatches === 'function') {
        if (provider.hasDynamicProxyBatches()) return true;
      } else {
        // Backward-compatible fallback for duck-typed providers without static/dynamic split
        return true;
      }
    }
    return false;
  }

  /**
   * Pack all active static, dynamic, and Webnite proxies into `proxyBuffer`.
   * When `volumeBounds` is provided, proxies outside the active GI volume are culled
   * and in-volume candidates are prioritized by size & proximity to the volume center
   * so city-scale scenes never starve nearby geometry or waste GPU voxelizer cycles.
   * Returns `true` if GPU buffer contents were uploaded.
   */
  public syncToGPU(force = false, volumeBounds?: LumenVolumeBounds): boolean {
    const webniteStaticStale = this.hasStaleWebniteStaticSources();
    if (!force && !this._dirty && !webniteStaticStale && !this.hasDynamicSources()) {
      return false;
    }

    const maxCount = Math.floor(this.proxyDataArray.length / (PROXY_VEC4_STRIDE * 4));
    const hasVol = volumeBounds !== undefined;
    const vMin = volumeBounds?.min ?? [-1e9, -1e9, -1e9];
    const vMax = volumeBounds?.max ?? [1e9, 1e9, 1e9];
    const maxVox = volumeBounds
      ? Math.max(volumeBounds.voxelSize[0], volumeBounds.voxelSize[1], volumeBounds.voxelSize[2])
      : 0.75;
    const pad = maxVox * 1.5;
    const volCX = hasVol ? (vMin[0] + vMax[0]) * 0.5 : 0;
    const volCY = hasVol ? (vMin[1] + vMax[1]) * 0.5 : 0;
    const volCZ = hasVol ? (vMin[2] + vMax[2]) * 0.5 : 0;
    const minWebniteDiameter = Math.max(0.45, maxVox * 0.48);

    let cursor = 0;

    const writeProxy = (p: LumenProxy): boolean => {
      if (cursor >= maxCount) return false;
      const base = cursor * PROXY_VEC4_STRIDE * 4;
      const arr = this.proxyDataArray;
      const ax = p.axisX ?? [1, 0, 0];
      const ay = p.axisY ?? [0, 1, 0];
      const em = p.emissive ?? [0, 0, 0];

      // [0] center + kind
      arr[base + 0] = p.center[0];
      arr[base + 1] = p.center[1];
      arr[base + 2] = p.center[2];
      arr[base + 3] = p.kind === 'sphere' ? 1.0 : 0.0;

      // [1] halfExtents + roughness
      arr[base + 4] = p.halfExtents[0];
      arr[base + 5] = p.halfExtents[1];
      arr[base + 6] = p.halfExtents[2];
      arr[base + 7] = p.roughness ?? 0.8;

      // [2] axisX
      arr[base + 8] = ax[0];
      arr[base + 9] = ax[1];
      arr[base + 10] = ax[2];
      arr[base + 11] = 0.0;

      // [3] axisY
      arr[base + 12] = ay[0];
      arr[base + 13] = ay[1];
      arr[base + 14] = ay[2];
      arr[base + 15] = 0.0;

      // [4] albedo
      arr[base + 16] = p.albedo[0];
      arr[base + 17] = p.albedo[1];
      arr[base + 18] = p.albedo[2];
      arr[base + 19] = 1.0;

      // [5] emissive
      arr[base + 20] = em[0];
      arr[base + 21] = em[1];
      arr[base + 22] = em[2];
      arr[base + 23] = 0.0;

      cursor++;
      return true;
    };

    // 1. Gather in-volume static proxies (ungrouped + named groups)
    const staticCandidates: LumenProxy[] = [];
    for (let i = 0; i < this._staticProxies.length; i++) {
      const p = this._staticProxies[i];
      if (!hasVol || proxyOverlapsVolume(p, vMin, vMax, pad)) {
        staticCandidates.push(p);
      }
    }
    for (const groupList of this._staticGroups.values()) {
      for (let i = 0; i < groupList.length; i++) {
        const p = groupList[i];
        if (!hasVol || proxyOverlapsVolume(p, vMin, vMax, pad)) {
          staticCandidates.push(p);
        }
      }
    }

    // 2. Gather in-volume dynamic proxies (manual + dynamic objects + attached Webnite providers)
    const dynCandidates: LumenProxy[] = [];
    for (let i = 0; i < this._dynamicProxies.length; i++) {
      const p = this._dynamicProxies[i];
      if (!hasVol || proxyOverlapsVolume(p, vMin, vMax, pad)) {
        dynCandidates.push(p);
      }
    }

    for (let i = 0; i < this._dynamicObjects.length; i++) {
      const { obj: root, minExtent } = this._dynamicObjects[i];
      if (!root.visible) continue;
      root.updateMatrixWorld(true);
      root.traverse((obj) => {
        if (!obj.visible) return;
        if ((obj as THREE.Mesh).isMesh) {
          const mesh = obj as THREE.Mesh;
          if (!mesh.geometry?.attributes?.position) return;
          const p = extractMeshProxy(mesh);
          if (
            p &&
            Math.max(p.halfExtents[0], p.halfExtents[1], p.halfExtents[2]) * 2 >= minExtent &&
            (!hasVol || proxyOverlapsVolume(p, vMin, vMax, pad))
          ) {
            dynCandidates.push(p);
          }
        }
      });
    }

    const extractWebniteBatches = (
      batches: ReturnType<WebniteProxyProviderLike['getCoarseProxyBatches']>,
      outList: LumenProxy[]
    ): void => {
      for (const batch of batches) {
        if (batch.giProxy === false) continue;
        const lb = batch.localBounds;
        for (const inst of batch.instances) {
          if (!inst.visible) continue;
          const e = inst.matrixWorld.elements;
          const maxScale = Math.max(
            Math.hypot(e[0], e[1], e[2]),
            Math.hypot(e[4], e[5], e[6]),
            Math.hypot(e[8], e[9], e[10]),
            1e-4
          );
          const worldRadius = Math.max(lb.radius * maxScale, 0.2);
          // Skip tiny sub-voxel details (flower petals, signal lenses, handles) so they don't bloat
          if (worldRadius * 2 < minWebniteDiameter) continue;

          // Fast instance-level volume cull before touching coarse cluster spheres
          _tmpCenter.set(lb.cx, lb.cy, lb.cz).applyMatrix4(inst.matrixWorld);
          if (
            hasVol &&
            (_tmpCenter.x + worldRadius < vMin[0] - pad ||
              _tmpCenter.x - worldRadius > vMax[0] + pad ||
              _tmpCenter.y + worldRadius < vMin[1] - pad ||
              _tmpCenter.y - worldRadius > vMax[1] + pad ||
              _tmpCenter.z + worldRadius < vMin[2] - pad ||
              _tmpCenter.z - worldRadius > vMax[2] + pad)
          ) {
            continue;
          }

          const ar = batch.useInstanceColor
            ? batch.albedoTint.r * inst.color.r
            : batch.albedoTint.r;
          const ag = batch.useInstanceColor
            ? batch.albedoTint.g * inst.color.g
            : batch.albedoTint.g;
          const ab = batch.useInstanceColor
            ? batch.albedoTint.b * inst.color.b
            : batch.albedoTint.b;
          const em: [number, number, number] = [
            batch.emissiveColor.r * batch.emissiveIntensity,
            batch.emissiveColor.g * batch.emissiveIntensity,
            batch.emissiveColor.b * batch.emissiveIntensity,
          ];

          // Collapse compact Webnite instances into 1 sphere when <= ~1.65 voxels wide
          if (worldRadius <= maxVox * 1.65 || batch.coarseClusterBounds.length <= 1) {
            const b = batch.coarseClusterBounds.length === 1 ? batch.coarseClusterBounds[0] : lb;
            _tmpCenter.set(b.cx, b.cy, b.cz).applyMatrix4(inst.matrixWorld);
            const r = Math.max(b.radius * maxScale, 0.2);
            outList.push({
              kind: 'sphere',
              center: [_tmpCenter.x, _tmpCenter.y, _tmpCenter.z],
              halfExtents: [r, r, r],
              albedo: [ar, ag, ab],
              emissive: em,
              roughness: 0.75,
            });
          } else {
            for (const b of batch.coarseClusterBounds) {
              const r = Math.max(b.radius * maxScale, 0.2);
              if (r * 2 < minWebniteDiameter) continue;
              _tmpCenter.set(b.cx, b.cy, b.cz).applyMatrix4(inst.matrixWorld);
              if (
                hasVol &&
                (_tmpCenter.x + r < vMin[0] - pad ||
                  _tmpCenter.x - r > vMax[0] + pad ||
                  _tmpCenter.y + r < vMin[1] - pad ||
                  _tmpCenter.y - r > vMax[1] + pad ||
                  _tmpCenter.z + r < vMin[2] - pad ||
                  _tmpCenter.z - r > vMax[2] + pad)
              ) {
                continue;
              }
              outList.push({
                kind: 'sphere',
                center: [_tmpCenter.x, _tmpCenter.y, _tmpCenter.z],
                halfExtents: [r, r, r],
                albedo: [ar, ag, ab],
                emissive: em,
                roughness: 0.75,
              });
            }
          }
        }
      }
    };

    if (this._webniteProviders.size > 0) {
      const staticStateKey = this._computeWebniteStaticStateKey();
      const volKey = hasVol
        ? `${vMin[0].toFixed(2)},${vMin[1].toFixed(2)},${vMin[2].toFixed(2)}|${vMax[0].toFixed(2)},${vMax[1].toFixed(2)},${vMax[2].toFixed(2)}|${maxVox.toFixed(3)}`
        : 'unbounded';
      const fullStaticCacheKey = `${volKey}#${staticStateKey}`;

      // 2a. Cache static Webnite proxies so moving dynamic objects never re-scan 20k+ static instances!
      if (force || fullStaticCacheKey !== this._webniteStaticCacheKey) {
        const nextStaticCache: LumenProxy[] = [];
        for (const provider of this._webniteProviders) {
          if (!provider.isEnabled()) continue;
          if (typeof provider.hasDynamicProxyBatches === 'function') {
            extractWebniteBatches(provider.getCoarseProxyBatches('static'), nextStaticCache);
          } else {
            // Legacy provider: all batches extracted live in dynamic loop below
          }
        }
        this._webniteStaticCache = nextStaticCache;
        this._webniteStaticCacheKey = fullStaticCacheKey;
        this._lastWebniteStaticStateKey = staticStateKey;
      }

      for (let i = 0; i < this._webniteStaticCache.length; i++) {
        dynCandidates.push(this._webniteStaticCache[i]);
      }

      // 2b. Extract only truly dynamic Webnite batches (or all batches for legacy providers)
      for (const provider of this._webniteProviders) {
        if (!provider.isEnabled()) continue;
        if (typeof provider.hasDynamicProxyBatches === 'function') {
          if (!provider.hasDynamicProxyBatches()) continue;
          extractWebniteBatches(provider.getCoarseProxyBatches('dynamic'), dynCandidates);
        } else {
          extractWebniteBatches(provider.getCoarseProxyBatches(), dynCandidates);
        }
      }
    }

    // 3. Allocate proxy slots cleanly (preserving space for both static structures & nearby dynamic assets)
    const needBudgetSplit = staticCandidates.length + dynCandidates.length > maxCount;
    let staticLimit = staticCandidates.length;
    let dynLimit = dynCandidates.length;
    if (needBudgetSplit) {
      // Prioritize static architectural structures (buildings/ground) so scrolling never evicts
      // solid walls from the 3D SDF when dense trees/props are nearby.
      const reservedDyn = Math.min(dynCandidates.length, Math.floor(maxCount * 0.25));
      staticLimit = Math.min(staticCandidates.length, maxCount - reservedDyn);
      dynLimit = Math.min(dynCandidates.length, maxCount - staticLimit);
      if (hasVol && staticCandidates.length > staticLimit) {
        staticCandidates.sort(
          (a, b) =>
            proxyPriorityScore(a, volCX, volCY, volCZ) -
            proxyPriorityScore(b, volCX, volCY, volCZ)
        );
      }
      if (hasVol && dynCandidates.length > dynLimit) {
        dynCandidates.sort(
          (a, b) =>
            proxyPriorityScore(a, volCX, volCY, volCZ) -
            proxyPriorityScore(b, volCX, volCY, volCZ)
        );
      }
    }

    this._staticCount = 0;
    for (let i = 0; i < staticLimit; i++) {
      if (!writeProxy(staticCandidates[i])) break;
      this._staticCount++;
    }

    const dynStart = cursor;
    for (let i = 0; i < dynLimit; i++) {
      if (!writeProxy(dynCandidates[i])) break;
    }

    this._dynamicCount = cursor - dynStart;
    this._activeCount = cursor;
    this.proxyBuffer.needsUpdate = true;
    this._dirty = false;
    return true;
  }
}
