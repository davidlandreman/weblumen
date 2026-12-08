# AGENTS.md — WebLumen Engineering Guide

This repository implements **WebLumen**, a Lumen-style real-time Global Illumination, 3D Radiance Cascades (RC3D), Tiled Many-Light Direct Lighting, and Hybrid Reflection extension library for Three.js WebGPU (`three/webgpu` + `three/tsl`).

---

## Architecture Overview

- `src/lib/math/octahedral.ts`: 4-cascade 3D Radiance Cascades layout (`16×8×16 × 4×4` → `2×2×2 × 32×32`, `65,536` rays), Y-up signed octahedral sphere encode/decode (CPU + TSL), and non-negative L1 Spherical Harmonics irradiance evaluation.
- `src/lib/math/sdfCpu.ts`: CPU reference implementations of the exact 3-axis Euclidean Distance Transform, OBB signed distance, and 2D screen-tile light frustum culling (parity-tested in Vitest).
- `src/lib/sky/DynamicSky.ts`: Time-of-day HDR procedural sky keyframes + inline TSL evaluator shared across Cascade 3 sky escapes and glossy reflection misses.
- `src/lib/scene/ProxyRegistry.ts`: Static/dynamic OBB & sphere proxy extraction for standard `THREE.Mesh`, `THREE.InstancedMesh` (filtering sub-voxel detail meshes via `minExtent = 0.45 m`), and duck-typed `WebniteSystem` (`WebniteProxyProviderLike`).
- `src/lib/scene/LightRegistry.ts`: Packs up to `512` dynamic analytic lights (`point`, `spot`, `tube`, `rect`) into `4 vec4s/light`.
- `src/lib/gpu/WorldVoxelSDFPipeline.ts`: 3-stage compute pipeline — proxy voxelizer (3 bindings), 3-axis exact 3D EDT SDF (2 bindings each), and surface radiance + SDF sun shadow + emissive + multi-bounce feedback (6 bindings).
- `src/lib/gpu/RadianceCascadePipeline.ts`: 4-cascade SDF sphere-tracing (3 bindings), top-down angular-spatial cascade merge (2 bindings), and Cascade 0 L1 SH + sky visibility bake (2 bindings).
- `src/lib/gpu/TiledLightPipeline.ts`: 16×16 screen-tile frustum light culler (3 bindings, up to 32 lights/tile).
- `src/lib/gpu/HybridCompositeGraph.ts`: 4-attachment HalfFloat MRT `RenderPipeline` composite graph (6 read-only storage buffers) combining:
  - Near-field screen-space AO/GI (`screenCoordinate.xy` IGN) + world-space RC3D L1 SH diffuse
  - Progressive binary-refined SSR (per-tier `ssrStepGrowth` equalizing ~22 m reach across Low/Med/High) + trilinear bisected World-SDF fallback (`d < prevD` ground-grazing guard) → Dynamic Sky
  - Tiled analytic direct lights (`point`, `spot`, Karis representative-point `tube`, `rect`) with band-free continuous normalized-segment 3D SDF cone occlusion
  - Uniform-control-flow `dFdx`/`dFdy` specular anti-aliasing + HDR Bloom (`threshold: 1.35`) + full-scene SMAA 1× + 9 Lumen Inspector views
- `src/lib/runtime/WebLumenBudgetController.ts`: Quality presets (`low | medium | high | adaptive-fps`) with first-frame warmup guard and equalized SSR range per tier.
- `src/lib/runtime/WebLumenSystem.ts`: High-level facade with `prewarm()`, `setEnabled(false)` bypass, `RenderPipeline` management, and live telemetry.
- `src/demo/`: Interactive **Neon Courtyard** showcase (`courtyardScene.ts`, `hud.ts`, `main.ts`) with TSL offset-limited parallax stone pavers (`public/textures/plaza_paver_*`), continuous wet asphalt, 5-bulb downward street arch, animated car with dual headlights & rear brake beams, and 6-second looping 24h day/night playback.

---

## Critical Invariants & WebGPU/TSL Constraints

1. **WebGPU Storage Buffer Limit (`≤ 8` per shader stage):**
   - Voxelizer = 3, SDF X/Y/Z = 2, LightVoxels = 6, RC Trace = 3, RC Merge = 2, RC SH Bake = 2, Tiled Cull = 3, Hybrid Composite = 6. Never exceed 8 bindings per stage.
2. **Lean MRT Budget (4 color attachments + depth):**
   - `output`, `albedoMetal`, `normalRough`, `velocity` keep per-sample MRT size within 32 bytes for broad WebGPU adapter compatibility. `normalView` carries fragment-perturbed normals (`bumpMap`, `normalMap`, custom TSL `normalNode`) into MRT automatically.
3. **WGSL Uniform Control Flow & Storage Alignment:**
   - Pack all multi-component storage buffers as `vec4` (never `vec3`).
   - Always evaluate `dFdx`/`dFdy` outside divergent `If(...)` branches (top of `compositeNode`).
   - Use `screenCoordinate.xy` (never `screenUV * hardcodedRes`) for pixel-space IGN noise so Retina/HiDPI displays never show Moiré interlacing.
4. **Cascade 0 Angular Resolution (`>= 4×4`):**
   - Octahedral `2×2` places all 4 ray centers on the equator (`y = 0`), missing zenith/nadir. Keep Cascade 0 at `4×4` (`16` directions) minimum so L1 SH and sky visibility remain accurate.
5. **Band-Free SDF Soft Shadows & Smooth Reflections:**
   - Keep `traceSdfSoftShadow` parameterized over continuous normalized segment fractions `[0..1]` (never hard `t >= limit` break cutoffs) with trilinear SDF lookups so lights never produce concentric shadow rings.
   - Keep SSR `thickness` proportional to `stepLen` (`max(0.36, stepLen * 2.2)`) and keep `d < prevD` approaching checks in `traceWorldReflection` so horizontal rays over roads/curbs don't falsely hit ground voxels.
6. **CPU/GPU Parity & Packaging:**
   - Keep `src/lib/math/octahedral.ts` and `src/lib/math/sdfCpu.ts` mathematically identical to the GPU TSL compute kernels.
   - Keep `"files": ["dist/lib", "README.md"]` in `package.json`, `publicDir: false` in `vite.lib.config.ts`, and `three` in `peerDependencies` so `npm install github:davidlandreman/weblumen` works cleanly in downstream apps (e.g. `neon-city`).

---

## Commands & Verification

```bash
npm test && npm run build:lib && npm run build
WEBLUMEN_URL=http://localhost:5174 npm run verify:browser
```

After shader or lighting changes, run `verify:browser` against a running dev/preview server and **visually inspect** screenshots in `screenshots/` (Midday Hybrid vs Off, Arcade GI bounce, Sunset shadow lines, Neon Night Hybrid vs Off, Water Reflections, and Inspector views).
