import { describe, expect, it } from 'vitest';
import {
  RC3D_C0_PROBE_COUNT,
  RC3D_CASCADES,
  RC3D_TOTAL_RAYS,
  cascadeRayIndexCPU,
  evaluateL1SHIrradianceCPU,
  octDecodeCPU,
  octEncodeCPU,
} from '../src/lib/index.js';

describe('3D Radiance Cascades math & octahedral encoding', () => {
  it('octDecodeCPU and octEncodeCPU round-trip cleanly across all octants', () => {
    const dirs: [number, number, number][] = [
      [0, 1, 0],
      [0, -1, 0],
      [1, 0, 0],
      [-1, 0, 0],
      [0, 0, 1],
      [0, 0, -1],
      [0.57735, 0.57735, 0.57735],
      [-0.4, -0.7, 0.5916],
      [0.8, -0.3, -0.5196],
    ];
    for (const [x, y, z] of dirs) {
      const len = Math.hypot(x, y, z);
      const nx = x / len;
      const ny = y / len;
      const nz = z / len;
      const [u, v] = octEncodeCPU(nx, ny, nz);
      expect(u).toBeGreaterThanOrEqual(0);
      expect(u).toBeLessThanOrEqual(1);
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
      const [rx, ry, rz] = octDecodeCPU(u, v);
      expect(rx * nx + ry * ny + rz * nz).toBeGreaterThan(0.9999);
    }
  });

  it('Cascade 0 (4x4 octahedral) spans zenith, horizon, and nadir uniformly', () => {
    const c0 = RC3D_CASCADES[0];
    expect(c0.octDim).toBe(4);
    let upper = 0;
    let equator = 0;
    let lower = 0;
    for (let oy = 0; oy < c0.octDim; oy++) {
      for (let ox = 0; ox < c0.octDim; ox++) {
        const [, ny] = octDecodeCPU((ox + 0.5) / c0.octDim, (oy + 0.5) / c0.octDim);
        if (ny > 0.2) upper++;
        else if (ny < -0.2) lower++;
        else equator++;
      }
    }
    expect(upper).toBe(4);
    expect(equator).toBe(8);
    expect(lower).toBe(4);
  });

  it('maintains contiguous buffer offsets, 2x angular doubling, and continuous ray intervals', () => {
    expect(RC3D_CASCADES).toHaveLength(4);
    expect(RC3D_C0_PROBE_COUNT).toBe(16 * 8 * 16);

    let expectedOffset = 0;
    for (let i = 0; i < RC3D_CASCADES.length; i++) {
      const c = RC3D_CASCADES[i];
      expect(c.bufferOffset).toBe(expectedOffset);
      expect(c.probeCount).toBe(c.probesX * c.probesY * c.probesZ);
      expect(c.rayCount).toBe(c.probeCount * c.octDim * c.octDim);
      expect(c.tEndFrac).toBeGreaterThan(c.tStartFrac);

      if (i > 0) {
        const prev = RC3D_CASCADES[i - 1];
        expect(c.octDim).toBe(prev.octDim * 2);
        expect(c.tStartFrac).toBeCloseTo(prev.tEndFrac, 6);
      }
      expectedOffset += c.rayCount;
    }
    expect(expectedOffset).toBe(RC3D_TOTAL_RAYS);

    // Check last ray index in last cascade equals RC3D_TOTAL_RAYS - 1
    const last = RC3D_CASCADES[RC3D_CASCADES.length - 1];
    const lastIdx = cascadeRayIndexCPU(
      last,
      last.probesX - 1,
      last.probesY - 1,
      last.probesZ - 1,
      last.octDim - 1,
      last.octDim - 1
    );
    expect(lastIdx).toBe(RC3D_TOTAL_RAYS - 1);
  });

  it('evaluates non-negative directional L1 SH irradiance without ringing', () => {
    // Pure +X orange bounce light encoded in L1 SH
    const sh0: [number, number, number] = [1.0, 0.4, 0.1];
    const shX: [number, number, number] = [0.95, 0.38, 0.095];
    const shY: [number, number, number] = [0, 0, 0];
    const shZ: [number, number, number] = [0, 0, 0];

    const facing = evaluateL1SHIrradianceCPU(sh0, shX, shY, shZ, 1, 0, 0);
    const away = evaluateL1SHIrradianceCPU(sh0, shX, shY, shZ, -1, 0, 0);

    expect(facing[0]).toBeGreaterThan(away[0] * 3.0);
    expect(away[0]).toBeGreaterThanOrEqual(0);
    expect(away[1]).toBeGreaterThanOrEqual(0);
    expect(away[2]).toBeGreaterThanOrEqual(0);
  });
});
