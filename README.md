# WebLumen — Real-Time 3D Radiance Cascades & Hybrid GI for Three.js WebGPU

**WebLumen** is a standalone Three.js WebGPU (`three/webgpu` + `three/tsl`) extension library that brings **Unreal Engine Lumen-style real-time Global Illumination, Hybrid Reflections, and Tiled Many-Light Direct Lighting** to standard WebGPU browsers—with zero hardware ray tracing required.

Designed as the scene-wide lighting companion to **`webnite`** (virtualized micro-polygon geometry), WebLumen operates at the `THREE.Scene` + `PostProcessing` MRT level so standard PBR/TSL meshes, `InstancedMesh`es, and Webnite virtualized assets all illuminate, occlude, and reflect one another seamlessly.

---

## Core Capabilities

- **World-Space 3D Proxy Voxelizer & Exact 3-Axis 3D SDF (`WorldVoxelSDFPipeline`)**:
  - Stamps static & dynamic oriented boxes (`OBB`), spheres, Three.js mesh hierarchies, and attached `WebniteSystem` coarse root-cluster bounds into a `64×24×64` world-space albedo/occupancy volume.
  - Computes an **exact 3-axis Euclidean Distance Field (SDF)** in 3 compute dispatches (`≤2` storage buffers each) for fast sphere-tracing and smooth outward surface normals.
  - Injects direct sunlit bounce (with SDF shadow rays), emissive surfaces, analytic night lights, and previous-frame Cascade 0 irradiance for **multi-bounce GI**.
- **4-Cascade 3D Radiance Cascades (`RadianceCascadePipeline`)**:
  - `C0 (16×8×16 × 4×4)` → `C1 (8×4×8 × 8×8)` → `C2 (4×2×4 × 16×16)` → `C3 (2×2×2 × 32×32 + Dynamic Sky)` = `65,536` ray intervals (`~1.0 MB` total!).
  - Top-down 2×2 angular × trilinear spatial cascade merging preserves penumbra-accurate soft shadows and off-screen color bounce with zero Monte Carlo speckle.
  - Bakes Cascade 0 into non-negative **L1 Spherical Harmonics + exact Sky Visibility**.
- **16×16 Screen-Tile Analytic Many-Light Direct Pass (`TiledLightPipeline`)**:
  - Supports up to `512` simultaneous dynamic lights (`point`, `spot` headlights, `tube` neon/street arches, `rect` glowing windows) with physically based GGX specular and **3D SDF soft shadows**—no Three.js `PointLight` limits and no shadow maps per light.
- **Hybrid `PostProcessing` MRT Composite (`HybridCompositeGraph`)**:
  - Lean 4-attachment HalfFloat MRT (`output`, `albedoMetal`, `normalRough`, `velocity`) + depth, staying at `≤6` read-only storage buffers (within WebGPU's 8-storage-buffer limit).
  - Blends near-field screen-space AO/GI with world-space RC3D diffuse, short-range SSR with world-space 3D SDF reflection fallback + Dynamic Procedural Sky, subtle HDR Bloom, adaptive quality presets (`low | medium | high | adaptive-fps`), and 9 **Lumen Inspector** debug views.
  - Clean `setEnabled(false)` bypass for stylized/Cartoon render paths, plus async `prewarm()` to prevent runtime shader compilation hitches.

---

## Quick Start

```bash
npm install
npm run dev
```

Open `http://localhost:5174` in a WebGPU-enabled browser (Chrome, Edge, Safari Technology Preview) to explore the **Neon Courtyard** Day / Sunset / Night showcase.

### Testing & Verification

```bash
npm test                                          # Unit tests (RC3D math, exact 3D EDT SDF, tiled light culling)
npm run build:lib                                 # Standalone ES library (dist/lib/weblumen.js + .d.ts)
npm run build                                     # Typecheck + production demo bundle
WEBLUMEN_URL=http://127.0.0.1:4174 npm run verify:browser  # Headed Chrome WebGPU screenshot & error verifier
```

---

## Library Usage Example

```ts
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { WebLumenSystem } from 'weblumen';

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
// lumen.attachWebnite(webniteSystem);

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
  lumen.render();
});
```
