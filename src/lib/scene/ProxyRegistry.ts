import * as THREE from 'three';
import { StorageBufferAttribute } from 'three/webgpu';
import {
  MAX_LUMEN_PROXIES,
  type LumenProxy,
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

/**
 * Manages static & dynamic world-space geometry proxies (standard Three.js meshes,
 * manual OBB/sphere proxies, and attached `WebniteSystem` coarse cluster proxies)
 * packed into a single GPU storage buffer for the 3D Voxel/SDF pipeline.
 */
export class ProxyRegistry {
  public readonly proxyDataArray: Float32Array;
  public readonly proxyBuffer: StorageBufferAttribute;

  private readonly _staticProxies: LumenProxy[] = [];
  private readonly _dynamicProxies: LumenProxy[] = [];
  private readonly _dynamicObjects: Array<{ obj: THREE.Object3D; minExtent: number }> = [];
  private readonly _webniteProviders = new Set<WebniteProxyProviderLike>();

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

  /** Clear all static proxies (useful when rebuilding a procedural city block). */
  public clearStaticProxies(): this {
    this._staticProxies.length = 0;
    this._dirty = true;
    return this;
  }

  /**
   * Traverse any `THREE.Object3D` hierarchy and extract static OBB proxies from all
   * visible `THREE.Mesh` and `THREE.InstancedMesh` children whose largest extent >= `minExtent`
   * (filtering out tiny sub-voxel details like lenses or handles that would bloat into coarse voxels).
   */
  public addStaticObject(root: THREE.Object3D, minExtent = 0.45): number {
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
              this._staticProxies.push({
                ...proxy,
                albedo: [
                  proxy.albedo[0] * _tmpColor.r,
                  proxy.albedo[1] * _tmpColor.g,
                  proxy.albedo[2] * _tmpColor.b,
                ],
              });
            } else {
              this._staticProxies.push(proxy);
            }
            added++;
          }
        }
      } else if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        // Skip transparent/sky helper meshes or empty proxy meshes (like Webnite proxy meshes)
        if (!mesh.geometry?.attributes?.position) return;
        const proxy = extractMeshProxy(mesh);
        if (proxy && isLargeEnough(proxy)) {
          this._staticProxies.push(proxy);
          added++;
        }
      }
    });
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
    this._dirty = true;
    return this;
  }

  public detachWebnite(provider: WebniteProxyProviderLike): this {
    if (this._webniteProviders.delete(provider)) {
      this._dirty = true;
    }
    return this;
  }

  public hasDynamicSources(): boolean {
    return (
      this._dynamicObjects.length > 0 ||
      this._dynamicProxies.length > 0 ||
      this._webniteProviders.size > 0
    );
  }

  /**
   * Pack all active static, dynamic, and Webnite proxies into `proxyBuffer`.
   * Returns `true` if GPU buffer contents were uploaded.
   */
  public syncToGPU(force = false): boolean {
    if (!force && !this._dirty && !this.hasDynamicSources()) {
      return false;
    }

    const maxCount = Math.floor(this.proxyDataArray.length / (PROXY_VEC4_STRIDE * 4));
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

    // 1. Static proxies
    this._staticCount = 0;
    for (let i = 0; i < this._staticProxies.length; i++) {
      if (!writeProxy(this._staticProxies[i])) break;
      this._staticCount++;
    }

    // 2. Manual dynamic proxies
    const dynStart = cursor;
    for (let i = 0; i < this._dynamicProxies.length; i++) {
      if (!writeProxy(this._dynamicProxies[i])) break;
    }

    // 3. Dynamic Three.js objects (skipping sub-voxel detail meshes like headlight lenses)
    for (let i = 0; i < this._dynamicObjects.length; i++) {
      const { obj: root, minExtent } = this._dynamicObjects[i];
      if (!root.visible) continue;
      root.updateMatrixWorld(true);
      root.traverse((obj) => {
        if (cursor >= maxCount || !obj.visible) return;
        if ((obj as THREE.Mesh).isMesh) {
          const mesh = obj as THREE.Mesh;
          if (!mesh.geometry?.attributes?.position) return;
          const p = extractMeshProxy(mesh);
          if (p && Math.max(p.halfExtents[0], p.halfExtents[1], p.halfExtents[2]) * 2 >= minExtent) {
            writeProxy(p);
          }
        }
      });
    }

    // 4. Attached Webnite providers (coarse root-cluster bounding spheres)
    for (const provider of this._webniteProviders) {
      if (!provider.isEnabled()) continue;
      const batches = provider.getCoarseProxyBatches();
      for (const batch of batches) {
        for (const inst of batch.instances) {
          if (!inst.visible || cursor >= maxCount) continue;
          const e = inst.matrixWorld.elements;
          const maxScale = Math.max(
            Math.hypot(e[0], e[1], e[2]),
            Math.hypot(e[4], e[5], e[6]),
            Math.hypot(e[8], e[9], e[10]),
            1e-4
          );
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

          for (const b of batch.coarseClusterBounds) {
            _tmpCenter.set(b.cx, b.cy, b.cz).applyMatrix4(inst.matrixWorld);
            const r = Math.max(b.radius * maxScale, 0.2);
            if (
              !writeProxy({
                kind: 'sphere',
                center: [_tmpCenter.x, _tmpCenter.y, _tmpCenter.z],
                halfExtents: [r, r, r],
                albedo: [ar, ag, ab],
                emissive: em,
                roughness: 0.75,
              })
            ) {
              break;
            }
          }
        }
      }
    }

    this._dynamicCount = cursor - dynStart;
    this._activeCount = cursor;
    this.proxyBuffer.needsUpdate = true;
    this._dirty = false;
    return true;
  }
}
