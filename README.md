# WebLumen — Real-Time 3D Radiance Cascades & Hybrid GI for Three.js WebGPU

**WebLumen** is a standalone Three.js WebGPU (`three/webgpu` + `three/tsl`) extension library that brings **Unreal Engine Lumen-style real-time Global Illumination, Hybrid Reflections, and Tiled Many-Light Direct Lighting** to standard WebGPU browsers—with zero hardware ray tracing required.

Designed as the scene-wide lighting companion to [**`webnite`**](https://github.com/davidlandreman/webnite) (virtualized micro-polygon geometry), WebLumen operates at the `THREE.Scene` + `RenderPipeline` MRT level so standard PBR/TSL meshes (including `bumpMap`, `normalMap`, and custom TSL parallax materials), `InstancedMesh`es, and Webnite virtualized assets all illuminate, occlude, and reflect one another seamlessly.

---

## WebGPU Demo Showcase

![WebLumen Neon Courtyard — Real-Time 3D Radiance Cascades Night GI](docs/images/03-night-neon-hybrid.png)
***Neon Courtyard** at night (60 FPS in Chrome WebGPU): 4-cascade 3D Radiance Cascades GI, 25 dynamic tiled lights with continuous 3D SDF soft shadows, emissive window bounce, and hybrid reflections.*

| Midday Sunlit Multi-Bounce GI | Golden Hour Sunset Bounce | Wet Street Hybrid Reflections |
| :---: | :---: | :---: |
| ![Midday Hybrid GI](docs/images/01-midday-hybrid.png) | ![Sunset Golden Hour](docs/images/02-sunset-golden.png) | ![Night Water Reflections](docs/images/04-night-water-reflections.png) |
| *Direct sunlight + red arcade color bleeding at 60 FPS* | *Dynamic time-of-day sky & warm bounce lighting* | *Screen-space + World-SDF fallback reflections at night* |

---

## Core Capabilities

- **World-Space 3D Proxy Voxelizer & Exact 3-Axis 3D SDF (`WorldVoxelSDFPipeline`)**:
  - Stamps static & dynamic oriented boxes (`OBB`), spheres, Three.js mesh hierarchies (automatically filtering sub-voxel micro-details via `minExtent`), and attached `WebniteSystem` coarse root-cluster bounds into a `64×24×64` world-space albedo/occupancy volume.
  - Computes an **exact 3-axis Euclidean Distance Field (SDF)** in 3 compute dispatches (`≤ 2` storage buffers each) for fast sphere-tracing and smooth outward surface normals.
  - Injects direct sunlit bounce (with SDF shadow rays), emissive surfaces, analytic night lights, and previous-frame Cascade 0 irradiance for **infinite multi-bounce GI**.
- **4-Cascade 3D Radiance Cascades (`RadianceCascadePipeline`)**:
  - `C0 (16×8×16 × 4×4)` → `C1 (8×4×8 × 8×8)` → `C2 (4×2×4 × 16×16)` → `C3 (2×2×2 × 32×32 + Dynamic Sky)` = `65,536` ray intervals (`~1.0 MB` total).
  - Top-down 2×2 angular × trilinear spatial cascade merging preserves penumbra-accurate soft shadows and off-screen color bounce with zero Monte Carlo speckle.
  - Bakes Cascade 0 into non-negative **L1 Spherical Harmonics + exact Sky Visibility**.
- **16×16 Screen-Tile Analytic Many-Light Direct Pass (`TiledLightPipeline`)**:
  - Supports up to `512` simultaneous dynamic lights (`point`, `spot` headlights/streetlamps, `tube` neon/street arches with Karis representative-point specular, and `rect` glowing windows) with physically based GGX specular and **band-free continuous normalized-segment 3D SDF soft shadows**—no Three.js `PointLight` limits and no per-light shadow maps.
- **Hybrid `RenderPipeline` MRT Composite (`HybridCompositeGraph`)**:
  - Lean 4-attachment HalfFloat MRT (`output`, `albedoMetal`, `normalRough`, `velocity`) + depth, staying at `≤ 6` read-only storage buffers (within WebGPU's 8-storage-buffer limit).
  - Blends near-field screen-space AO/GI with world-space RC3D diffuse, progressive binary-refined SSR (equalized reach across Low/Med/High tiers) with trilinear bisected World-SDF + Dynamic Sky reflection fallback, normal-derivative Specular AA, HDR Bloom, full-scene **SMAA 1×**, adaptive quality presets (`low | medium | high | adaptive-fps`), and 9 **Lumen Inspector** debug views.
  - Clean `setEnabled(false)` bypass for stylized/Cartoon render paths, plus async `prewarm()` to prevent runtime shader compilation hitches.

---

## Installation & Quick Start

### Install as a Library

```bash
npm install github:davidlandreman/weblumen
```

### Run the Interactive "Neon Courtyard" Demo

```bash
npm install
npm run dev
```

Open `http://localhost:5174` in a WebGPU-enabled browser (Chrome, Edge, Safari Technology Preview). Includes **Midday / Sunset / Neon Night** presets, a **6-second looping 24h day/night playback button**, live **Hybrid / RC3D / Screen / Off** comparison toggles, quality presets, and all 9 **Lumen Inspector** views.

### Testing & Verification

```bash
npm test                                                # Vitest unit tests (RC3D math, exact 3D EDT SDF, tiled light culling)
npm run build:lib                                       # Standalone ES library (dist/lib/weblumen.js + .d.ts)
npm run build                                           # Strict TypeScript check + production demo bundle
WEBLUMEN_URL=http://localhost:5174 npm run verify:browser  # Headed Chrome WebGPU screenshot & 0-error verifier
```

---

## Library Usage Example

```ts
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { WebLumenSystem } from 'weblumen';
// Optional sibling integration:
// import { WebniteSystem } from 'webnite';

const renderer = new WebGPURenderer({ antialias: true });
await renderer.init();

const lumen = new WebLumenSystem(renderer, scene, camera, {
  worldCenter: [0, 6, 0],
  worldHalfExtentXZ: 24,
  worldHeightY: 16,
  quality: 'medium',
});

// Register standard Three.js meshes, dynamic objects, and optional WebniteSystem
lumen.addStaticObject(cityGroup);
lumen.addDynamicObject(carGroup);
// const webnite = new WebniteSystem(scene, { enableVelocity: true });
// lumen.attachWebnite(webnite);

lumen.setTimeOfDay(21.5); // Neon Night
lumen.setLights([
  {
    kind: 'tube',
    position: [10, 6, -9],
    directionOrEnd: [10, 6, -3],
    color: [1.0, 0.14, 0.58],
    intensity: 12,
    range: 19,
  },
]);

await lumen.prewarm();

renderer.setAnimationLoop(() => {
  // webnite.update(renderer, camera);
  lumen.render();
});
```

---

## WebGPU Ecosystem

Part of a suite of modular Three.js WebGPU (`three/webgpu` + `three/tsl`) libraries designed to compose together for high-fidelity browser worlds and city simulators:

| Library | Role |
| :--- | :--- |
| **[`webnite`](https://github.com/davidlandreman/webnite)** | Nanite-style virtualized micro-polygon Cluster-DAG geometry, GPU frustum/backface culling & exact runtime triangle-budget solver |
| **[`weblumen`](https://github.com/davidlandreman/weblumen)** *(this repo)* | Lumen-style real-time 3D Radiance Cascades Global Illumination, hybrid reflections & tiled many-light direct lighting |
| **[`websubstrate`](https://github.com/davidlandreman/websubstrate)** | Substrate-style composable PBR material layering, 3D snow accumulation & drift deformation, rain puddles & procedural road wear |
| **[`web-architect`](https://github.com/davidlandreman/web-architect)** | Deterministic procedural micro-polygon architecture compiler, 194-piece architectural catalog & stitched city street corridors |
