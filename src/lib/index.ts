/**
 * WebLumen — Lumen-style Real-Time Global Illumination, 3D Radiance Cascades,
 * Tiled Many-Light Direct Lighting, and Hybrid Reflections for Three.js WebGPU
 * (`three/webgpu` + `three/tsl`).
 */

export * from './types.js';
export {
  RC3D_CASCADES,
  RC3D_C0_PROBE_COUNT,
  RC3D_TOTAL_RAYS,
  buildCascadeSpecs,
  cascadeRayIndexCPU,
  octDecodeCPU,
  octEncodeCPU,
  octDecodeTSL,
  octEncodeTSL,
  evaluateL1SHIrradianceCPU,
  evaluateL1SHChannelTSL,
} from './math/octahedral.js';
export {
  computeExact3DSdfCPU,
  obbSignedDistanceCPU,
  sphereIntersectsTileCPU,
} from './math/sdfCpu.js';
export type { GridDims } from './math/sdfCpu.js';
export { DynamicSkyUniforms, sampleTimeOfDaySky } from './sky/DynamicSky.js';
export { PROXY_VEC4_STRIDE, ProxyRegistry, extractMeshProxy } from './scene/ProxyRegistry.js';
export { LIGHT_VEC4_STRIDE, LIGHT_KIND_TO_INT, LightRegistry } from './scene/LightRegistry.js';
export {
  QUALITY_TIER_PARAMS,
  WebLumenBudgetController,
} from './runtime/WebLumenBudgetController.js';
export type { QualityTierParams, ResolvedQualityTier } from './runtime/WebLumenBudgetController.js';
export {
  LUMEN_RENDER_MODE_TO_INT,
  LUMEN_VIZ_MODE_TO_INT,
} from './gpu/HybridCompositeGraph.js';
export { AutoExposurePipeline } from './gpu/AutoExposurePipeline.js';
export {
  SSSSS_SKIN_KERNEL,
  ScreenSpaceSSSPipeline,
  createSeparableSSSNode,
} from './gpu/ScreenSpaceSSSNode.js';
export type {
  SeparableSSSNodeHandle,
  SeparableSSSOptions,
} from './gpu/ScreenSpaceSSSNode.js';
export { WebLumenSystem } from './runtime/WebLumenSystem.js';
