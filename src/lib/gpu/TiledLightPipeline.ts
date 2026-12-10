import * as THREE from 'three';
import { StorageBufferAttribute } from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  clamp,
  float,
  instanceIndex,
  length,
  max,
  select,
  sqrt,
  storage,
  uint,
  uniform,
  vec2,
  vec4,
} from 'three/tsl';
import {
  LIGHT_TILE_SIZE,
  MAX_LIGHTS_PER_TILE,
  MAX_LUMEN_LIGHTS,
  MAX_SCREEN_TILES_X,
  MAX_SCREEN_TILES_Y,
} from '../types.js';
import { LIGHT_VEC4_STRIDE } from '../scene/LightRegistry.js';

const MAX_TOTAL_TILES = MAX_SCREEN_TILES_X * MAX_SCREEN_TILES_Y;

/**
 * WebGPU Compute 2D Screen-Tile Many-Light Culler (`16x16 px` screen tiles):
 * Projects each dynamic light's bounding sphere (`point`, `spot`, `tube`, `rect`)
 * into view space and tests it against every tile's 4 frustum planes, writing up to
 * `MAX_LIGHTS_PER_TILE` (32) active light indices per tile.
 *
 * Uses only 3 storage buffers (`lightBuffer` RO, `tileLightIndices` RW, `tileLightCounts` RW).
 */
export class TiledLightPipeline {
  public readonly tileLightIndicesBuffer: StorageBufferAttribute;
  public readonly tileLightCountsBuffer: StorageBufferAttribute;

  public readonly uViewMatrix = uniform(new THREE.Matrix4());
  public readonly uProjParams = uniform(new THREE.Vector4(1.0, 1.0, 0.1, 500.0)); // proj00, proj11, near, far
  public readonly uTilesX = uniform(80, 'uint');
  public readonly uTilesY = uniform(45, 'uint');
  public readonly uLightCount = uniform(0, 'uint');

  public readonly cullCompute: any;

  private _tilesX = 80;
  private _tilesY = 45;

  constructor(lightBuffer: StorageBufferAttribute) {
    this.tileLightIndicesBuffer = new StorageBufferAttribute(
      new Uint32Array(MAX_TOTAL_TILES * MAX_LIGHTS_PER_TILE),
      1
    );
    this.tileLightCountsBuffer = new StorageBufferAttribute(new Uint32Array(MAX_TOTAL_TILES), 1);

    const lightRO = storage(lightBuffer, 'vec4', MAX_LUMEN_LIGHTS * LIGHT_VEC4_STRIDE).toReadOnly();
    const indicesRW = storage(
      this.tileLightIndicesBuffer,
      'uint',
      MAX_TOTAL_TILES * MAX_LIGHTS_PER_TILE
    );
    const countsRW = storage(this.tileLightCountsBuffer, 'uint', MAX_TOTAL_TILES);

    this.cullCompute = Fn(() => {
      const tileIdx = instanceIndex;
      const totalTiles = this.uTilesX.mul(this.uTilesY);
      If(tileIdx.greaterThanEqual(totalTiles), () => {
        return;
      });

      const tx = tileIdx.mod(this.uTilesX);
      const ty = tileIdx.div(this.uTilesX);

      const fTilesX = float(this.uTilesX);
      const fTilesY = float(this.uTilesY);

      // Tile NDC bounds in [-1, 1] (top-left origin for ty -> flip Y for NDC)
      const ndcMinX = float(tx).div(fTilesX).mul(2.0).sub(1.0);
      const ndcMaxX = float(tx.add(uint(1))).div(fTilesX).mul(2.0).sub(1.0);
      const ndcMaxY = float(1.0).sub(float(ty).div(fTilesY).mul(2.0));
      const ndcMinY = float(1.0).sub(float(ty.add(uint(1))).div(fTilesY).mul(2.0));

      const p00 = this.uProjParams.x;
      const p11 = this.uProjParams.y;
      const nearPlane = this.uProjParams.z;

      const leftLen = sqrt(p00.mul(p00).add(ndcMinX.mul(ndcMinX)));
      const rightLen = sqrt(p00.mul(p00).add(ndcMaxX.mul(ndcMaxX)));
      const botLen = sqrt(p11.mul(p11).add(ndcMinY.mul(ndcMinY)));
      const topLen = sqrt(p11.mul(p11).add(ndcMaxY.mul(ndcMaxY)));

      const tileBase = tileIdx.mul(uint(MAX_LIGHTS_PER_TILE));
      const count = uint(0).toVar();

      Loop({ start: uint(0), end: this.uLightCount, type: 'uint', condition: '<' }, ({ i }) => {
        const lBase = i.mul(uint(LIGHT_VEC4_STRIDE));
        const l0 = lightRO.element(lBase);
        const l2 = lightRO.element(lBase.add(uint(2)));
        const l3 = lightRO.element(lBase.add(uint(3)));

        // Compute tight conservative world-space bounding sphere:
        // - Spotlights: tight forward cone bounding sphere (4-5x smaller volume than apex sphere,
        //   eliminating false tile overlap behind car headlights & downward streetlamps!)
        // - Tube lights: centered at segment midpoint with range + halfLength
        const centerW = l0.xyz.toVar();
        const radius = l0.w.toVar();
        If(l2.w.greaterThan(0.5).and(l2.w.lessThan(1.5)), () => {
          const cosO = clamp(l3.y, 0.0, 0.999);
          If(cosO.greaterThan(0.02), () => {
            const sinO = sqrt(max(float(1.0).sub(cosO.mul(cosO)), float(0.0)));
            const isWide = cosO.lessThan(0.70710678);
            const offset = select(isWide, l0.w.mul(cosO), l0.w.div(cosO.mul(2.0)));
            const coneR = select(isWide, l0.w.mul(sinO), offset);
            centerW.assign(l0.xyz.add(l2.xyz.mul(offset)));
            radius.assign(coneR.add(0.25));
          });
        }).ElseIf(l2.w.greaterThan(1.5).and(l2.w.lessThan(2.5)), () => {
          const mid = l0.xyz.add(l2.xyz).mul(0.5);
          const halfLen = length(l2.xyz.sub(l0.xyz)).mul(0.5);
          centerW.assign(mid);
          radius.assign(l0.w.add(halfLen));
        });

        const viewPos = this.uViewMatrix.mul(vec4(centerW, float(1.0))).xyz;
        const depth = viewPos.z.negate();

        If(depth.add(radius).greaterThanEqual(nearPlane), () => {
          const intersects = uint(1).toVar();

          // Only perform frustum plane tests when sphere does not straddle camera plane
          If(depth.sub(radius).greaterThan(0.001), () => {
            const dLeft = p00.mul(viewPos.x).add(ndcMinX.mul(viewPos.z)).div(leftLen);
            const dRight = p00.negate().mul(viewPos.x).sub(ndcMaxX.mul(viewPos.z)).div(rightLen);
            const dBot = p11.mul(viewPos.y).add(ndcMinY.mul(viewPos.z)).div(botLen);
            const dTop = p11.negate().mul(viewPos.y).sub(ndcMaxY.mul(viewPos.z)).div(topLen);
            const negR = radius.negate();
            If(
              dLeft
                .lessThan(negR)
                .or(dRight.lessThan(negR))
                .or(dBot.lessThan(negR))
                .or(dTop.lessThan(negR)),
              () => {
                intersects.assign(uint(0));
              }
            );
          });

          If(intersects.equal(uint(1)), () => {
            If(count.lessThan(uint(MAX_LIGHTS_PER_TILE)), () => {
              indicesRW.element(tileBase.add(count)).assign(i);
              count.addAssign(uint(1));
            }).Else(() => {
              Break();
            });
          });
        });
      });

      countsRW.element(tileIdx).assign(count);
    })().compute(MAX_TOTAL_TILES);
  }

  public get tilesX(): number {
    return this._tilesX;
  }

  public get tilesY(): number {
    return this._tilesY;
  }

  public syncCamera(
    camera: THREE.PerspectiveCamera,
    viewportWidthPx: number,
    viewportHeightPx: number,
    lightCount: number
  ): void {
    this._tilesX = Math.max(
      1,
      Math.min(MAX_SCREEN_TILES_X, Math.ceil(viewportWidthPx / LIGHT_TILE_SIZE))
    );
    this._tilesY = Math.max(
      1,
      Math.min(MAX_SCREEN_TILES_Y, Math.ceil(viewportHeightPx / LIGHT_TILE_SIZE))
    );

    (this.uViewMatrix.value as THREE.Matrix4).copy(camera.matrixWorldInverse);
    (this.uProjParams.value as THREE.Vector4).set(
      camera.projectionMatrix.elements[0],
      camera.projectionMatrix.elements[5],
      camera.near,
      camera.far
    );
    this.uTilesX.value = this._tilesX;
    this.uTilesY.value = this._tilesY;
    this.uLightCount.value = lightCount;
    this.cullCompute.count = Math.max(1, this._tilesX * this._tilesY);
  }
}
