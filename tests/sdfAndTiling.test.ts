import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  LIGHT_VEC4_STRIDE,
  LightRegistry,
  MAX_LIGHTS_PER_TILE,
  PROXY_VEC4_STRIDE,
  ProxyRegistry,
  WebLumenBudgetController,
  computeExact3DSdfCPU,
  obbSignedDistanceCPU,
  sampleTimeOfDaySky,
  sphereIntersectsTileCPU,
} from '../src/lib/index.js';

describe('3D Exact Euclidean Distance Transform & OBB SDF', () => {
  it('matches brute-force 3D Euclidean distances exactly on an anisotropic grid', () => {
    const dims = { nx: 10, ny: 6, nz: 8 };
    const vx = 0.5;
    const vy = 0.75;
    const vz = 1.0;
    const occ = new Float32Array(dims.nx * dims.ny * dims.nz);
    const solids: [number, number, number][] = [
      [2, 1, 3],
      [7, 4, 6],
      [5, 0, 1],
    ];
    const idx = (x: number, y: number, z: number) => (z * dims.ny + y) * dims.nx + x;
    for (const [x, y, z] of solids) occ[idx(x, y, z)] = 1.0;

    const sdf = computeExact3DSdfCPU(occ, dims, vx, vy, vz);

    for (let z = 0; z < dims.nz; z++) {
      for (let y = 0; y < dims.ny; y++) {
        for (let x = 0; x < dims.nx; x++) {
          let expected = Infinity;
          for (const [sx, sy, sz] of solids) {
            const d = Math.hypot((x - sx) * vx, (y - sy) * vy, (z - sz) * vz);
            if (d < expected) expected = d;
          }
          expect(sdf[idx(x, y, z)]).toBeCloseTo(expected, 5);
        }
      }
    }
  });

  it('computes exact rotated OBB signed distance', () => {
    const angle = Math.PI / 4;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const ax: [number, number, number] = [c, 0, -s];
    const ay: [number, number, number] = [0, 1, 0];
    const az: [number, number, number] = [s, 0, c];

    // Inside center -> negative min half-extent
    expect(obbSignedDistanceCPU(0, 0, 0, 0, 0, 0, ax, ay, az, 2, 1, 3)).toBeCloseTo(-1, 5);
    // Along rotated +ax at distance 4 -> outside by 2
    expect(obbSignedDistanceCPU(4 * c, 0, -4 * s, 0, 0, 0, ax, ay, az, 2, 1, 3)).toBeCloseTo(2, 5);
  });
});

describe('2D Screen-Tile Many-Light Frustum Culling', () => {
  it('accepts overlapping tiles, rejects off-tile and behind-camera lights', () => {
    const cam = new THREE.PerspectiveCamera(60, 16 / 9, 0.5, 200);
    cam.updateProjectionMatrix();
    const p00 = cam.projectionMatrix.elements[0];
    const p11 = cam.projectionMatrix.elements[5];

    // Light dead-center at z = -10, radius = 1 -> hits center tiles (39, 22), misses corner (0, 0)
    expect(sphereIntersectsTileCPU(0, 0, -10, 1.0, 39, 22, 80, 45, p00, p11, 0.5)).toBe(true);
    expect(sphereIntersectsTileCPU(0, 0, -10, 1.0, 0, 0, 80, 45, p00, p11, 0.5)).toBe(false);

    // Light behind camera (z = +5, radius = 2) -> rejected everywhere
    expect(sphereIntersectsTileCPU(0, 0, 5, 2.0, 39, 22, 80, 45, p00, p11, 0.5)).toBe(false);

    // Light straddling near plane (z = -0.5, radius = 3) -> conservatively included
    expect(sphereIntersectsTileCPU(0, 0, -0.5, 3.0, 0, 0, 80, 45, p00, p11, 0.5)).toBe(true);
  });
});

describe('ProxyRegistry, LightRegistry, Sky & Adaptive Budget', () => {
  it('extracts Three.js meshes and duck-typed Webnite coarse cluster proxies', () => {
    const registry = new ProxyRegistry(64);
    const wall = new THREE.Mesh(
      new THREE.BoxGeometry(4, 6, 1),
      new THREE.MeshStandardMaterial({ color: '#cc5533', roughness: 0.85 })
    );
    wall.position.set(2, 3, -4);
    wall.updateMatrixWorld(true);

    expect(registry.addStaticObject(wall)).toBe(1);

    const m = new THREE.Matrix4().makeTranslation(5, 1, 2);
    registry.attachWebnite({
      getRevision: () => 1,
      isEnabled: () => true,
      getCoarseProxyBatches: () => [
        {
          batchKey: 'tree_01',
          localBounds: { cx: 0, cy: 2, cz: 0, radius: 2.5 },
          coarseClusterBounds: [{ cx: 0, cy: 2, cz: 0, radius: 2.2 }],
          albedoTint: new THREE.Color('#4a8840'),
          emissiveColor: new THREE.Color('#000000'),
          emissiveIntensity: 0,
          useInstanceColor: false,
          instances: [{ matrixWorld: m, color: new THREE.Color('#ffffff'), visible: true }],
        },
      ],
    });

    registry.syncToGPU(true);
    expect(registry.staticCount).toBe(1);
    expect(registry.dynamicCount).toBe(1);
    expect(registry.activeCount).toBe(2);

    // Verify packed Webnite sphere proxy world center = (5, 3, 2) and kind = 1 (sphere)
    const base = PROXY_VEC4_STRIDE * 4;
    expect(registry.proxyDataArray[base + 0]).toBeCloseTo(5);
    expect(registry.proxyDataArray[base + 1]).toBeCloseTo(3);
    expect(registry.proxyDataArray[base + 2]).toBeCloseTo(2);
    expect(registry.proxyDataArray[base + 3]).toBe(1);
  });

  it('culls out-of-volume proxies, filters giProxy=false, and manages named static groups', () => {
    const registry = new ProxyRegistry(32);
    registry.setStaticProxyGroup('buildings', [
      { kind: 'box', center: [0, 4, 0], halfExtents: [4, 4, 4], albedo: [0.7, 0.7, 0.7] },
      { kind: 'box', center: [200, 4, 0], halfExtents: [4, 4, 4], albedo: [0.7, 0.7, 0.7] },
    ]);

    const nearMat = new THREE.Matrix4().makeTranslation(6, 1, 0);
    const farMat = new THREE.Matrix4().makeTranslation(180, 1, 0);
    registry.attachWebnite({
      getRevision: () => 1,
      isEnabled: () => true,
      getCoarseProxyBatches: () => [
        {
          batchKey: 'car_body',
          localBounds: { cx: 0, cy: 0.7, cz: 0, radius: 2.0 },
          coarseClusterBounds: [
            { cx: -0.5, cy: 0.7, cz: 0, radius: 1.2 },
            { cx: 0.5, cy: 0.7, cz: 0, radius: 1.2 },
          ],
          albedoTint: new THREE.Color('#cc3322'),
          emissiveColor: new THREE.Color('#000000'),
          emissiveIntensity: 0,
          useInstanceColor: false,
          giProxy: true,
          instances: [
            { matrixWorld: nearMat, color: new THREE.Color('#ffffff'), visible: true },
            { matrixWorld: farMat, color: new THREE.Color('#ffffff'), visible: true },
          ],
        },
        {
          batchKey: 'decal_ignored',
          localBounds: { cx: 0, cy: 1, cz: 0, radius: 2.0 },
          coarseClusterBounds: [{ cx: 0, cy: 1, cz: 0, radius: 2.0 }],
          albedoTint: new THREE.Color('#ffffff'),
          emissiveColor: new THREE.Color('#000000'),
          emissiveIntensity: 0,
          useInstanceColor: false,
          giProxy: false,
          instances: [{ matrixWorld: nearMat, color: new THREE.Color('#ffffff'), visible: true }],
        },
      ],
    });

    const bounds = {
      min: [-20, -2, -20] as const,
      max: [20, 20, 20] as const,
      voxelSize: [1.5, 1.0, 1.5] as const,
    };
    registry.syncToGPU(true, bounds);
    // Only in-volume building + 1 collapsed in-volume car sphere (far proxies + giProxy:false skipped)
    expect(registry.staticCount).toBe(1);
    expect(registry.dynamicCount).toBe(1);
    expect(registry.activeCount).toBe(2);

    registry.removeStaticGroup('buildings');
    registry.syncToGPU(true, bounds);
    expect(registry.staticCount).toBe(0);
    expect(registry.dynamicCount).toBe(1);
  });

  it('packs tube, spot, point, and rect lights cleanly and adapts quality under load', () => {
    const lights = new LightRegistry(32);
    lights.setLights([
      {
        kind: 'tube',
        position: [0, 5, -2],
        directionOrEnd: [0, 5, 4],
        color: [1, 0.2, 0.6],
        intensity: 10,
        range: 15,
      },
      {
        kind: 'spot',
        position: [1, 1, 0],
        directionOrEnd: [0, 0, -5],
        color: [1, 1, 1],
        intensity: 20,
        range: 18,
      },
    ]);
    expect(lights.activeCount).toBe(2);
    // Tube preserves raw endpoint [0, 5, 4] and kind = 2
    expect(lights.lightDataArray[8]).toBeCloseTo(0);
    expect(lights.lightDataArray[9]).toBeCloseTo(5);
    expect(lights.lightDataArray[10]).toBeCloseTo(4);
    expect(lights.lightDataArray[11]).toBe(2);
    // Spot normalizes direction to [0, 0, -1] and kind = 1
    const sBase = LIGHT_VEC4_STRIDE * 4;
    expect(lights.lightDataArray[sBase + 10]).toBeCloseTo(-1);
    expect(lights.lightDataArray[sBase + 11]).toBe(1);

    // Dynamic sky transitions cleanly from bright midday to dark night
    const noon = sampleTimeOfDaySky(12);
    const night = sampleTimeOfDaySky(22);
    expect(noon.sunIntensity).toBeGreaterThan(night.sunIntensity * 10);

    // Adaptive FPS controller drops tier when FPS stays below target
    const budget = new WebLumenBudgetController('adaptive-fps', 60);
    expect(budget.activeTier).toBe('medium');
    let t = 1000;
    for (let i = 0; i < 60; i++) {
      t += 35; // ~28.5 FPS
      budget.recordFrame(t);
    }
    expect(budget.activeTier).toBe('low');
  });

  it('prioritizes camera-nearest lights when exceeding per-tile budget so foreground beams never drop', () => {
    expect(MAX_LIGHTS_PER_TILE).toBe(64);
    const registry = new LightRegistry();
    const manyLights = [];
    // Push 80 distant streetlamps first (100m..180m away)
    for (let i = 0; i < 80; i++) {
      manyLights.push({
        id: `far_${i}`,
        kind: 'spot' as const,
        position: [0, 6, -(100 + i)] as const,
        directionOrEnd: [0, -1, 0] as const,
        color: [1, 0.9, 0.7] as const,
        intensity: 15,
        range: 18,
      });
    }
    // Push a close foreground car headlight LAST (6m from camera)
    manyLights.push({
      id: 'near_headlight',
      kind: 'spot' as const,
      position: [0, 1, -6] as const,
      directionOrEnd: [0, -0.14, -1] as const,
      color: [1, 0.96, 0.87] as const,
      intensity: 200,
      range: 34,
    });
    registry.setLights(manyLights, new THREE.Vector3(0, 5, 0));
    expect(registry.lights[0]?.id).toBe('near_headlight');
  });

  it('packs continuous shadowStrength [0..1] alongside contributeGI cleanly in lightData[3].w', () => {
    const lights = new LightRegistry(8);
    lights.setLights([
      // Default: castShadows=true, contributeGI=true -> flags = 2 + 1 = 3.0
      { kind: 'spot', position: [0, 1, 0], color: [1, 1, 1], intensity: 10, range: 20 },
      // Fading shadow with GI on -> flags = 2 + 0.45 = 2.45
      {
        kind: 'spot',
        position: [1, 1, 0],
        color: [1, 1, 1],
        intensity: 10,
        range: 20,
        shadowStrength: 0.45,
        contributeGI: true,
      },
      // Fading shadow with GI off -> flags = 0 + 0.6 = 0.6
      {
        kind: 'point',
        position: [2, 1, 0],
        color: [1, 1, 1],
        intensity: 10,
        range: 20,
        shadowStrength: 0.6,
        contributeGI: false,
      },
      // castShadows: false overrides shadowStrength -> flags = 2 + 0 = 2.0
      {
        kind: 'spot',
        position: [3, 1, 0],
        color: [1, 1, 1],
        intensity: 10,
        range: 20,
        castShadows: false,
        shadowStrength: 0.9,
        contributeGI: true,
      },
    ]);
    const stride = LIGHT_VEC4_STRIDE * 4;
    expect(lights.lightDataArray[0 * stride + 15]).toBeCloseTo(3.0, 5);
    expect(lights.lightDataArray[1 * stride + 15]).toBeCloseTo(2.45, 5);
    expect(lights.lightDataArray[2 * stride + 15]).toBeCloseTo(0.6, 5);
    expect(lights.lightDataArray[3 * stride + 15]).toBeCloseTo(2.0, 5);
  });

  it('caches static-only Webnite providers and avoids redundant per-frame proxy rescans', () => {
    const registry = new ProxyRegistry(64);
    let staticRev = 1;
    let enabled = true;
    let hasDynamic = false;
    let staticCalls = 0;
    let dynamicCalls = 0;

    const matStatic = new THREE.Matrix4().makeTranslation(4, 2, 0);
    const matDyn = new THREE.Matrix4().makeTranslation(-3, 1, 2);
    const mockProvider = {
      getRevision: () => staticRev,
      getStaticProxyRevision: () => staticRev,
      hasDynamicProxyBatches: () => enabled && hasDynamic,
      isEnabled: () => enabled,
      getCoarseProxyBatches(filter: 'all' | 'static' | 'dynamic' = 'all') {
        if (filter === 'static') {
          staticCalls++;
          return [
            {
              batchKey: 'static_arch',
              localBounds: { cx: 0, cy: 0, cz: 0, radius: 1.5 },
              coarseClusterBounds: [{ cx: 0, cy: 0, cz: 0, radius: 1.5 }],
              albedoTint: new THREE.Color(0.8, 0.8, 0.8),
              emissiveColor: new THREE.Color(0, 0, 0),
              emissiveIntensity: 0,
              useInstanceColor: false,
              giProxy: true,
              allStatic: true,
              instances: [{ matrixWorld: matStatic, color: new THREE.Color(1, 1, 1), visible: true }],
            },
          ];
        }
        if (filter === 'dynamic') {
          dynamicCalls++;
          if (!hasDynamic) return [];
          return [
            {
              batchKey: 'dyn_crate',
              localBounds: { cx: 0, cy: 0, cz: 0, radius: 1.0 },
              coarseClusterBounds: [{ cx: 0, cy: 0, cz: 0, radius: 1.0 }],
              albedoTint: new THREE.Color(0.2, 0.8, 0.2),
              emissiveColor: new THREE.Color(0, 0, 0),
              emissiveIntensity: 0,
              useInstanceColor: false,
              giProxy: true,
              allStatic: false,
              instances: [{ matrixWorld: matDyn, color: new THREE.Color(1, 1, 1), visible: true }],
            },
          ];
        }
        return [];
      },
    };

    const bounds = {
      min: [-20, -2, -20] as const,
      max: [20, 20, 20] as const,
      voxelSize: [0.625, 0.916, 0.625] as const,
    };

    registry.attachWebnite(mockProvider);
    expect(registry.hasDynamicSources()).toBe(false);
    expect(registry.hasStaleWebniteStaticSources()).toBe(true);

    // Initial sync extracts static batch once
    expect(registry.syncToGPU(false, bounds)).toBe(true);
    expect(staticCalls).toBe(1);
    expect(dynamicCalls).toBe(0);
    expect(registry.activeCount).toBe(1);
    expect(registry.hasStaleWebniteStaticSources()).toBe(false);

    // Subsequent sync with unchanged static revision & no dynamic sources is a complete no-op!
    expect(registry.syncToGPU(false, bounds)).toBe(false);
    expect(staticCalls).toBe(1);
    expect(dynamicCalls).toBe(0);

    // Enabling a dynamic batch re-scans ONLY the dynamic batch while reusing cached static proxies!
    hasDynamic = true;
    expect(registry.hasDynamicSources()).toBe(true);
    expect(registry.syncToGPU(false, bounds)).toBe(true);
    expect(staticCalls).toBe(1);
    expect(dynamicCalls).toBe(1);
    expect(registry.activeCount).toBe(2);

    // Bumping static revision invalidates the static cache immediately
    hasDynamic = false;
    staticRev++;
    expect(registry.hasStaleWebniteStaticSources()).toBe(true);
    expect(registry.syncToGPU(false, bounds)).toBe(true);
    expect(staticCalls).toBe(2);
    expect(registry.activeCount).toBe(1);
  });
});
