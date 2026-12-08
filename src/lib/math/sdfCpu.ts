/**
 * Pure-CPU reference implementations of WebLumen's 3-axis exact Euclidean Distance Transform
 * (EDT), OBB/sphere signed distance evaluation, and 2D screen-tile light frustum binning.
 *
 * Kept mathematically identical to the GPU TSL compute kernels so Vitest tests verify
 * exact algorithmic correctness without requiring a WebGPU browser context.
 */

export interface GridDims {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
}

/**
 * Exact 3-pass separable 3D Euclidean Distance Transform on a binary occupancy grid (`occ > 0.5`).
 * Identical algorithm to `WorldVoxelSDFPipeline`'s 3 compute passes:
 *   Pass 1 (X lines): forward/backward linear scan -> exact dx^2
 *   Pass 2 (Y lines): exact min_j(dx^2[j] + (y - j)^2) -> exact dx^2 + dy^2
 *   Pass 3 (Z lines): exact min_k(dxy^2[k] + (z - k)^2) -> sqrt(d2) * voxelSizeMeters
 */
export function computeExact3DSdfCPU(
  occupancy: Float32Array,
  dims: GridDims,
  voxelSizeX: number,
  voxelSizeY: number,
  voxelSizeZ: number
): Float32Array {
  const { nx, ny, nz } = dims;
  const total = nx * ny * nz;
  const INF = 1e12;

  const tempA = new Float32Array(total);
  const tempB = new Float32Array(total);
  const outSdf = new Float32Array(total);

  const idx = (x: number, y: number, z: number) => (z * ny + y) * nx + x;
  const vx2 = voxelSizeX * voxelSizeX;
  const vy2 = voxelSizeY * voxelSizeY;
  const vz2 = voxelSizeZ * voxelSizeZ;

  // Pass 1: X sweep (forward + backward)
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      let lastOcc = -1e6;
      for (let x = 0; x < nx; x++) {
        const i = idx(x, y, z);
        if (occupancy[i] > 0.5) {
          lastOcc = x;
          tempA[i] = 0;
        } else {
          const dx = x - lastOcc;
          tempA[i] = lastOcc > -1e5 ? dx * dx * vx2 : INF;
        }
      }
      lastOcc = 1e6;
      for (let x = nx - 1; x >= 0; x--) {
        const i = idx(x, y, z);
        if (occupancy[i] > 0.5) {
          lastOcc = x;
          tempA[i] = 0;
        } else if (lastOcc < 1e5) {
          const dx = lastOcc - x;
          const d2 = dx * dx * vx2;
          if (d2 < tempA[i]) tempA[i] = d2;
        }
      }
    }
  }

  // Pass 2: Y sweep
  for (let z = 0; z < nz; z++) {
    for (let x = 0; x < nx; x++) {
      for (let y = 0; y < ny; y++) {
        let best = INF;
        for (let j = 0; j < ny; j++) {
          const dy = y - j;
          const d2 = tempA[idx(x, j, z)] + dy * dy * vy2;
          if (d2 < best) best = d2;
        }
        tempB[idx(x, y, z)] = best;
      }
    }
  }

  // Pass 3: Z sweep -> sqrt distance in meters
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      for (let z = 0; z < nz; z++) {
        let best = INF;
        for (let k = 0; k < nz; k++) {
          const dz = z - k;
          const d2 = tempB[idx(x, y, k)] + dz * dz * vz2;
          if (d2 < best) best = d2;
        }
        outSdf[idx(x, y, z)] = best < INF * 0.5 ? Math.sqrt(best) : 1000.0;
      }
    }
  }

  return outSdf;
}

/**
 * Exact OBB signed distance (negative inside, positive outside) matching the GPU voxelizer.
 */
export function obbSignedDistanceCPU(
  px: number,
  py: number,
  pz: number,
  cx: number,
  cy: number,
  cz: number,
  ax: readonly [number, number, number],
  ay: readonly [number, number, number],
  az: readonly [number, number, number],
  hx: number,
  hy: number,
  hz: number
): number {
  const rx = px - cx;
  const ry = py - cy;
  const rz = pz - cz;
  const lx = Math.abs(rx * ax[0] + ry * ax[1] + rz * ax[2]) - hx;
  const ly = Math.abs(rx * ay[0] + ry * ay[1] + rz * ay[2]) - hy;
  const lz = Math.abs(rx * az[0] + ry * az[1] + rz * az[2]) - hz;
  const ox = Math.max(lx, 0);
  const oy = Math.max(ly, 0);
  const oz = Math.max(lz, 0);
  const outside = Math.hypot(ox, oy, oz);
  const inside = Math.min(Math.max(lx, Math.max(ly, lz)), 0);
  return outside + inside;
}

/**
 * CPU reference test for whether a view-space bounding sphere overlaps a 2D screen tile's
 * perspective frustum (matching `TiledLightPipeline.ts`).
 */
export function sphereIntersectsTileCPU(
  viewX: number,
  viewY: number,
  viewZ: number,
  radius: number,
  tileX: number,
  tileY: number,
  tilesX: number,
  tilesY: number,
  proj00: number,
  proj11: number,
  nearPlane: number
): boolean {
  // Camera looks down -Z in Three.js view space
  const depth = -viewZ;
  if (depth + radius < nearPlane) return false;
  if (depth - radius <= 0.001) {
    // Sphere straddles camera plane -> conservatively include in tile
    return true;
  }

  // Tile NDC bounds in [-1, 1] (top-left origin in tileY -> flip Y for NDC)
  const ndcMinX = (tileX / tilesX) * 2.0 - 1.0;
  const ndcMaxX = ((tileX + 1) / tilesX) * 2.0 - 1.0;
  const ndcMaxY = 1.0 - (tileY / tilesY) * 2.0;
  const ndcMinY = 1.0 - ((tileY + 1) / tilesY) * 2.0;

  // Test sphere against the 4 inward-facing frustum planes of the tile
  // Left plane: proj00 * x + ndcMinX * z >= 0  (since z = -depth, x / depth >= ndcMinX / proj00)
  const leftNx = proj00;
  const leftNz = ndcMinX;
  const leftLen = Math.hypot(leftNx, leftNz);
  if ((leftNx * viewX + leftNz * viewZ) / leftLen < -radius) return false;

  // Right plane: -proj00 * x - ndcMaxX * z >= 0
  const rightNx = -proj00;
  const rightNz = -ndcMaxX;
  const rightLen = Math.hypot(rightNx, rightNz);
  if ((rightNx * viewX + rightNz * viewZ) / rightLen < -radius) return false;

  // Bottom plane: proj11 * y + ndcMinY * z >= 0
  const botNy = proj11;
  const botNz = ndcMinY;
  const botLen = Math.hypot(botNy, botNz);
  if ((botNy * viewY + botNz * viewZ) / botLen < -radius) return false;

  // Top plane: -proj11 * y - ndcMaxY * z >= 0
  const topNy = -proj11;
  const topNz = -ndcMaxY;
  const topLen = Math.hypot(topNy, topNz);
  if ((topNy * viewY + topNz * viewZ) / topLen < -radius) return false;

  return true;
}
