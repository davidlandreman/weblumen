import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import {
  Fn,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  float,
  max,
  mix,
  normalize,
  positionWorld,
  smoothstep,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type { LumenLight, LumenProxy } from '../lib/types.js';

export interface CameraPreset {
  readonly id: string;
  readonly position: readonly [number, number, number];
  readonly target: readonly [number, number, number];
}

export const CAMERA_PRESETS: Readonly<Record<string, CameraPreset>> = {
  hero: {
    id: 'hero',
    position: [11.2, 6.4, 21.5],
    target: [1.5, 3.6, -2.5],
  },
  arcade: {
    id: 'arcade',
    position: [-2.5, 2.8, 12.0],
    target: [-9.2, 3.0, -2.0],
  },
  neon: {
    id: 'neon',
    position: [-5.5, 3.4, 15.0],
    target: [6.8, 4.2, -3.5],
  },
  water: {
    id: 'water',
    position: [6.2, 2.3, 11.2],
    target: [-1.2, 2.2, -2.5],
  },
  aerial: {
    id: 'aerial',
    position: [22.0, 19.5, 24.0],
    target: [0, 2.0, 0],
  },
  car: {
    id: 'car',
    position: [6.5, 2.4, 13.0],
    target: [0.2, 1.1, 2.0],
  },
};

export interface CourtyardSceneController {
  readonly staticGroup: THREE.Group;
  readonly dynamicCar: THREE.Group;
  readonly sunLight: THREE.DirectionalLight;
  readonly staticProxies: LumenProxy[];
  /** Sync normalized sun direction for heightfield micro-shadowing on the stone plaza. */
  setSunDirection(dir: THREE.Vector3): void;
  /** Advance animation (vehicle driving, flickering windows) and compute active dynamic lights for the hour. */
  update(timeSeconds: number, hour: number): LumenLight[];
}

function createProceduralAsphaltTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Subtle twin wheel-track darkening along left & right lanes
      const trackL = Math.exp(-Math.pow((u - 0.28) / 0.11, 2));
      const trackR = Math.exp(-Math.pow((u - 0.72) / 0.11, 2));
      const wear = 1.0 - (trackL + trackR) * 0.14;

      // Multi-scale mineral aggregate grain (zero tiling seams / zero checkerboard!)
      const h1 = (((x * 374761393 + y * 668265263) ^ ((x + y) * 1274126177)) & 255) / 255 - 0.5;
      const hx = Math.floor(x / 3);
      const hy = Math.floor(y / 3);
      const h2 = (((hx * 1597334677 + hy * 3812015801) ^ (hx * 2246822519)) & 255) / 255 - 0.5;
      const grain = h1 * 18 + h2 * 10;

      let r = (84 + grain) * wear;
      let g = (90 + grain) * wear;
      let b = (100 + grain) * wear;

      // Subtle dashed amber center lane marking
      const isCenterStripe = Math.abs(u - 0.5) < 0.012 && (v * 4) % 1 < 0.52;
      if (isCenterStripe) {
        r = 188 + h1 * 16;
        g = 152 + h1 * 14;
        b = 72 + h1 * 10;
      }

      const i = (y * size + x) * 4;
      img.data[i + 0] = Math.max(0, Math.min(255, Math.round(r)));
      img.data[i + 1] = Math.max(0, Math.min(255, Math.round(g)));
      img.data[i + 2] = Math.max(0, Math.min(255, Math.round(b)));
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 6);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds the "Neon Courtyard" architectural showcase designed specifically to demonstrate
 * both Daytime Multi-Bounce GI + Sky Occlusion and Nighttime Neon/Streetlamp Illumination
 * + Hybrid Reflections in `weblumen`.
 */
export function buildNeonCourtyardScene(scene: THREE.Scene): CourtyardSceneController {
  const staticGroup = new THREE.Group();
  staticGroup.name = 'NeonCourtyardStatic';
  scene.add(staticGroup);

  const staticProxies: LumenProxy[] = [];

  // Primary directional sun / moon with crisp Vogel-disk PCF soft shadows (NO fake HemisphereLight!)
  const sunLight = new THREE.DirectionalLight('#fff4e2', 3.0);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(4096, 4096);
  sunLight.shadow.radius = 3.2; // 0-cost Vogel-disk filter width (eliminates sunset texel stair-stepping!)
  sunLight.shadow.bias = -0.00025;
  sunLight.shadow.normalBias = 0.025;
  sunLight.shadow.camera.left = -22;
  sunLight.shadow.camera.right = 22;
  sunLight.shadow.camera.top = 22;
  sunLight.shadow.camera.bottom = -22;
  sunLight.shadow.camera.near = 6;
  sunLight.shadow.camera.far = 84;
  scene.add(sunLight);
  scene.add(sunLight.target);

  const addBox = (
    w: number,
    h: number,
    d: number,
    x: number,
    y: number,
    z: number,
    mat: THREE.MeshStandardMaterial | MeshStandardNodeMaterial,
    registerProxy = true,
    rotY = 0
  ): THREE.Mesh => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
    mesh.position.set(x, y, z);
    mesh.rotation.y = rotY;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    staticGroup.add(mesh);

    if (registerProxy) {
      const c = mat.color;
      const em = mat.emissive;
      const ei = mat.emissiveIntensity;
      const cosR = Math.cos(rotY);
      const sinR = Math.sin(rotY);
      staticProxies.push({
        kind: 'box',
        center: [x, y, z],
        halfExtents: [w * 0.5, h * 0.5, d * 0.5],
        axisX: [cosR, 0, -sinR],
        axisY: [0, 1, 0],
        axisZ: [sinR, 0, cosR],
        albedo: [c.r, c.g, c.b],
        emissive: [em.r * ei, em.g * ei, em.b * ei],
        roughness: mat.roughness,
      });
    }
    return mesh;
  };

  const texLoader = new THREE.TextureLoader();
  const loadTiledTex = (url: string, isColor: boolean, repeat = 14): THREE.Texture => {
    const tex = texLoader.load(url);
    tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeat, repeat);
    tex.anisotropy = 16;
    return tex;
  };

  // --- Materials ---
  const plazaAlbedo = loadTiledTex('/textures/plaza_paver_albedo.jpg', true, 14);
  const plazaBump = loadTiledTex('/textures/plaza_paver_bump.png', false, 14);
  const plazaRough = loadTiledTex('/textures/plaza_paver_roughness.png', false, 14);
  const asphaltTex = createProceduralAsphaltTexture();

  const uSunDir = uniform(new THREE.Vector3(0.45, 0.78, 0.42).normalize());
  const uSunStrength = uniform(1.0);

  // TSL Parallax + Multi-Scale Bump Normal + Heightfield Self-Shadowing Material for Stone Plaza:
  // Gives real 3D recessed mortar depth & chiseled stone relief even at ankle-level grazing angles,
  // while populating WebLumen's `normalRough` MRT cleanly for GI, tiled night lights, and SSR!
  const matPlaza = new MeshStandardNodeMaterial({
    color: '#ffffff',
    roughness: 1.0,
    metalness: 0.02,
  });

  const computeParallaxUv = Fn(() => {
    const baseUv = uv().mul(14.0);
    const V = normalize(cameraPosition.sub(positionWorld));
    // Physically calibrated Offset-Limited Parallax (~8 mm joint depth, no 1/V.y grazing blowup!)
    const grazingFade = smoothstep(0.06, 0.38, V.y);
    const stepDir = vec2(V.x.negate(), V.z).mul(float(0.0085).mul(grazingFade));

    const pUv = baseUv.toVar();
    for (let s = 0; s < 3; s++) {
      const h = texture(plazaBump, pUv).r;
      const targetUv = baseUv.add(stepDir.mul(float(1.0).sub(h)));
      pUv.assign(mix(pUv, targetUv, float(0.6)));
    }
    return pUv;
  });

  matPlaza.colorNode = Fn(() => {
    const pUv = computeParallaxUv();
    const baseCol = texture(plazaAlbedo, pUv).rgb;
    const h0 = texture(plazaBump, pUv).r;

    // Subtle mortar crevice AO (keeps stone faces natural up close)
    const creviceAo = mix(float(0.76), float(1.0), smoothstep(0.06, 0.45, h0));

    // Gentle 2-tap sun heightfield micro-shadowing inside recessed joints
    const sunStep = vec2(uSunDir.x, uSunDir.z.negate()).mul(0.007);
    const h1 = texture(plazaBump, pUv.add(sunStep.mul(0.7))).r;
    const h2 = texture(plazaBump, pUv.add(sunStep.mul(1.6))).r;
    const occ1 = max(h1.sub(h0).sub(0.06), float(0.0));
    const occ2 = max(h2.sub(h0).sub(0.11), float(0.0));
    const microShadow = clamp(
      float(1.0).sub(max(occ1, occ2).mul(1.15).mul(uSunStrength)),
      0.72,
      1.0
    );

    return baseCol.mul(creviceAo).mul(microShadow);
  })();

  matPlaza.roughnessNode = Fn(() => {
    const pUv = computeParallaxUv();
    return texture(plazaRough, pUv).r;
  })();

  matPlaza.normalNode = Fn(() => {
    const pUv = computeParallaxUv();
    // Refined dual-scale normals: subtle stone grain + clean beveled tile joints
    const eFine = float(1.6 / 1024.0);
    const eBroad = float(4.5 / 1024.0);

    const hLf = texture(plazaBump, pUv.sub(vec2(eFine, 0.0))).r;
    const hRf = texture(plazaBump, pUv.add(vec2(eFine, 0.0))).r;
    const hDf = texture(plazaBump, pUv.sub(vec2(0.0, eFine))).r;
    const hUf = texture(plazaBump, pUv.add(vec2(0.0, eFine))).r;

    const hLb = texture(plazaBump, pUv.sub(vec2(eBroad, 0.0))).r;
    const hRb = texture(plazaBump, pUv.add(vec2(eBroad, 0.0))).r;
    const hDb = texture(plazaBump, pUv.sub(vec2(0.0, eBroad))).r;
    const hUb = texture(plazaBump, pUv.add(vec2(0.0, eBroad))).r;

    const dX = hLf.sub(hRf).mul(0.55).add(hLb.sub(hRb).mul(1.35));
    const dZ = hUf.sub(hDf).mul(0.55).add(hUb.sub(hDb).mul(1.35));
    const worldN = normalize(vec3(dX, float(1.0), dZ));
    return normalize(cameraViewMatrix.mul(vec4(worldN, float(0.0))).xyz);
  })();
  const matWetAsphalt = new THREE.MeshStandardMaterial({
    color: '#ffffff', // never multiply a dark color over a dark texture (preserves real diffuse pools!)
    map: asphaltTex,
    roughness: 0.32, // damp evening asphalt catches warm overhead pools + shimmering reflections!
    metalness: 0.05,
  });
  const matWater = new THREE.MeshStandardMaterial({
    color: '#18303e',
    roughness: 0.04,
    metalness: 0.14,
  });
  const matTerracotta = new THREE.MeshStandardMaterial({
    color: '#d4542e', // rich terracotta for unmistakable warm sunlit color bleed into shaded arcade!
    roughness: 0.84,
    metalness: 0.02,
  });
  const matPlaster = new THREE.MeshStandardMaterial({
    color: '#d4cdc0',
    roughness: 0.9,
    metalness: 0.0,
  });
  const matConcrete = new THREE.MeshStandardMaterial({
    color: '#9ca3ad',
    roughness: 0.82,
    metalness: 0.04,
  });
  const matTealFacade = new THREE.MeshStandardMaterial({
    color: '#1f7a82', // cool teal accent wing for contrasting cool GI bounce!
    roughness: 0.76,
    metalness: 0.06,
  });
  const matDarkSteel = new THREE.MeshStandardMaterial({
    color: '#252c36',
    roughness: 0.34,
    metalness: 0.82,
  });
  const matGlass = new THREE.MeshStandardMaterial({
    color: '#1b2b38',
    roughness: 0.06,
    metalness: 0.22,
  });
  const matChrome = new THREE.MeshStandardMaterial({
    color: '#e8eef5',
    roughness: 0.05,
    metalness: 0.98,
  });
  const matCopper = new THREE.MeshStandardMaterial({
    color: '#e08952',
    roughness: 0.24,
    metalness: 0.9,
  });

  // Emissive materials (intensities animated by night factor!)
  const matNeonMagenta = new THREE.MeshStandardMaterial({
    color: '#ff2b95',
    emissive: '#ff1f8f',
    emissiveIntensity: 3.5,
    roughness: 0.2,
  });
  const matNeonCyan = new THREE.MeshStandardMaterial({
    color: '#1ef2ff',
    emissive: '#0ce8ff',
    emissiveIntensity: 3.2,
    roughness: 0.2,
  });
  const matWarmLamp = new THREE.MeshStandardMaterial({
    color: '#ffe8b8',
    emissive: '#ffbe63',
    emissiveIntensity: 3.0,
    roughness: 0.25,
  });
  const matWindowWarm = new THREE.MeshStandardMaterial({
    color: '#ffd796',
    emissive: '#ffba5c',
    emissiveIntensity: 2.2,
    roughness: 0.15,
  });
  const matWindowCool = new THREE.MeshStandardMaterial({
    color: '#a8dcff',
    emissive: '#6cc0ff',
    emissiveIntensity: 1.8,
    roughness: 0.15,
  });

  // 1. Ground plaza + central damp asphalt street + shallow mirror pool
  addBox(44, 0.8, 44, 0, -0.4, 0, matPlaza, true);
  addBox(7.2, 0.06, 44, 0, 0.03, 0, matWetAsphalt, false);
  // Concrete curbs framing the avenue
  addBox(0.35, 0.18, 44, -3.75, 0.09, 0, matConcrete, false);
  addBox(0.35, 0.18, 44, 3.75, 0.09, 0, matConcrete, false);

  // Shallow reflecting pool on the right plaza apron
  addBox(5.6, 0.28, 8.4, 7.6, 0.14, 5.2, matConcrete, true);
  const waterMesh = new THREE.Mesh(new THREE.BoxGeometry(4.9, 0.08, 7.7), matWater);
  waterMesh.position.set(7.6, 0.26, 5.2);
  waterMesh.receiveShadow = true;
  staticGroup.add(waterMesh);

  // 2. Left Wing — Warm Terracotta Building with Deep Shaded Colonnade Arcade (GI Color-Bleed Hero!)
  addBox(5.5, 11.0, 24.0, -13.2, 5.5, -1.5, matTerracotta, true);
  // Deep overhanging upper gallery roof (creates dramatic shaded arcade underneath)
  addBox(4.8, 1.1, 24.0, -8.3, 4.9, -1.5, matPlaster, true);
  addBox(4.8, 5.4, 24.0, -8.3, 8.2, -1.5, matPlaster, true);
  // Recessed arcade floor (light plaster catches terracotta wall bounce + warm streetlamps!)
  addBox(4.6, 0.2, 24.0, -8.3, 0.1, -1.5, matPlaster, false);
  // Arcade columns
  for (let z = -11.5; z <= 9.5; z += 4.2) {
    addBox(0.65, 4.4, 0.65, -6.2, 2.2, z, matPlaster, true);
  }

  // 3. Right Wing — Cool Teal Modernist Gallery + Glass Storefront + Dual Neon Tube Signs!
  addBox(6.0, 9.6, 20.0, 13.8, 4.8, -3.0, matTealFacade, true);
  addBox(4.4, 0.6, 16.0, 9.2, 4.3, -3.0, matDarkSteel, true); // cantilevered metal canopy
  // Glossy storefront glazing
  addBox(0.25, 3.8, 14.5, 10.75, 2.0, -3.0, matGlass, false);

  // Neon sign tubes mounted proud of the right facade (visible in Hero & Neon Ave views!)
  const neonMagentaMesh = addBox(0.24, 0.24, 6.2, 9.6, 6.2, -6.2, matNeonMagenta, true);
  neonMagentaMesh.castShadow = false;
  const neonCyanMesh = addBox(0.24, 0.24, 5.6, 9.6, 7.1, 0.6, matNeonCyan, true);
  neonCyanMesh.castShadow = false;
  const neonCyanBar2 = addBox(0.24, 2.4, 0.24, 9.6, 5.8, -2.6, matNeonCyan, true);
  neonCyanBar2.castShadow = false;

  // 4. Back Hero Tower — Brushed Concrete + Lit Night Window Grid
  addBox(16.0, 14.5, 5.5, 0.0, 7.25, -14.8, matConcrete, true);
  const windowMeshes: { mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; phase: number }[] = [];
  for (let floorIdx = 0; floorIdx < 4; floorIdx++) {
    for (let colIdx = -2; colIdx <= 2; colIdx++) {
      const isCool = (floorIdx + colIdx + 10) % 3 === 0;
      const wMat = (isCool ? matWindowCool : matWindowWarm).clone();
      const wm = new THREE.Mesh(new THREE.BoxGeometry(1.75, 1.35, 0.15), wMat);
      wm.position.set(colIdx * 2.7, 3.2 + floorIdx * 2.75, -12.0);
      staticGroup.add(wm);
      windowMeshes.push({ mesh: wm, mat: wMat, phase: floorIdx * 1.9 + colIdx * 1.3 });
    }
  }

  // 5. Short North-Style Illuminated Steel Street Arch spanning the central avenue!
  addBox(0.45, 7.8, 0.45, -4.2, 3.9, -5.5, matDarkSteel, true);
  addBox(0.45, 7.8, 0.45, 4.2, 3.9, -5.5, matDarkSteel, true);
  // Keep top crossbeam slightly above the hanging Edison bulbs so it doesn't self-shadow its own bulbs
  addBox(8.9, 0.42, 0.42, 0.0, 7.75, -5.5, matDarkSteel, false);
  const archBulbs: THREE.Vector3[] = [];
  for (let i = -2; i <= 2; i++) {
    const bx = i * 1.65;
    const by = 7.32;
    const bz = -5.5;
    const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.22, 14, 12), matWarmLamp);
    bulb.position.set(bx, by, bz);
    staticGroup.add(bulb);
    archBulbs.push(new THREE.Vector3(bx, by, bz));
  }

  // Sidewalk heritage streetlamps
  const streetLampPositions: THREE.Vector3[] = [
    new THREE.Vector3(-4.6, 4.3, 5.5),
    new THREE.Vector3(4.6, 4.3, 8.5),
    new THREE.Vector3(-4.6, 4.3, -10.0),
    new THREE.Vector3(4.6, 4.3, -9.5),
  ];
  for (const lp of streetLampPositions) {
    addBox(0.18, 4.2, 0.18, lp.x, 2.1, lp.z, matDarkSteel, false);
    const globe = new THREE.Mesh(new THREE.SphereGeometry(0.24, 14, 12), matWarmLamp);
    globe.position.copy(lp);
    staticGroup.add(globe);
  }

  // 6. Hero Material / GI Probes near plaza center (Chrome Sphere + Copper Torus + Matte White Plinth)
  addBox(1.8, 1.0, 1.8, 7.6, 0.78, 5.2, matPlaster, true);
  const chromeSphere = new THREE.Mesh(new THREE.SphereGeometry(0.92, 36, 28), matChrome);
  chromeSphere.position.set(7.6, 2.2, 5.2);
  chromeSphere.castShadow = true;
  chromeSphere.receiveShadow = true;
  staticGroup.add(chromeSphere);
  staticProxies.push({
    kind: 'sphere',
    center: [7.6, 2.2, 5.2],
    halfExtents: [0.92, 0.92, 0.92],
    albedo: [0.9, 0.92, 0.95],
    roughness: 0.05,
  });

  // White plaster sculpture cube under arcade edge (shows pure indirect bounce tinting!)
  addBox(1.5, 2.4, 1.5, -8.3, 1.4, 2.5, matPlaster, true);

  // Satin copper torus knot on concrete plinth
  addBox(1.5, 0.9, 1.5, -5.2, 0.45, 8.8, matConcrete, true);
  const copperKnot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.58, 0.2, 96, 20), matCopper);
  copperKnot.position.set(-5.2, 1.75, 8.8);
  copperKnot.castShadow = true;
  copperKnot.receiveShadow = true;
  staticGroup.add(copperKnot);

  // 7. Animated Moving Vehicle cruising down the wet asphalt avenue (tests dynamic SDF + headlights + velocity!)
  const dynamicCar = new THREE.Group();
  dynamicCar.name = 'DynamicCourtyardCar';

  const matCarPaint = new THREE.MeshStandardMaterial({
    color: '#1e66d0',
    roughness: 0.14,
    metalness: 0.58,
  });
  const matCarGlass = new THREE.MeshStandardMaterial({
    color: '#0e1824',
    roughness: 0.04,
    metalness: 0.2,
  });
  const matHeadlight = new THREE.MeshStandardMaterial({
    color: '#ffffff',
    emissive: '#fff4d8',
    emissiveIntensity: 4.5,
    roughness: 0.1,
  });
  const matTaillight = new THREE.MeshStandardMaterial({
    color: '#ff2020',
    emissive: '#ff1818',
    emissiveIntensity: 3.8,
    roughness: 0.1,
  });

  const bodyMesh = new THREE.Mesh(new THREE.BoxGeometry(1.85, 0.68, 4.1), matCarPaint);
  bodyMesh.position.set(0, 0.62, 0);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  dynamicCar.add(bodyMesh);

  const cabinMesh = new THREE.Mesh(new THREE.BoxGeometry(1.55, 0.58, 2.05), matCarGlass);
  cabinMesh.position.set(0, 1.18, -0.2);
  cabinMesh.castShadow = true;
  dynamicCar.add(cabinMesh);

  // Headlight & taillight lenses (car faces -Z)
  for (const sx of [-0.66, 0.66]) {
    const hl = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.16, 0.08), matHeadlight);
    hl.position.set(sx, 0.64, -2.06);
    dynamicCar.add(hl);

    const tl = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.14, 0.08), matTaillight);
    tl.position.set(sx, 0.68, 2.06);
    dynamicCar.add(tl);
  }
  scene.add(dynamicCar);

  const update = (timeSeconds: number, hour: number): LumenLight[] => {
    // Smooth night intensity factor [0 at midday -> 1 at sunset/night]
    const h = ((hour % 24) + 24) % 24;
    let nightFactor = 0;
    if (h < 6.0 || h >= 19.5) {
      nightFactor = 1.0;
    } else if (h < 7.5) {
      nightFactor = 1.0 - (h - 6.0) / 1.5;
    } else if (h > 17.0) {
      nightFactor = (h - 17.0) / 2.5;
    }
    const duskGlow = Math.max(0.18, nightFactor); // neon signs glow subtly even during daytime!

    // Update vehicle smooth loop along the central avenue (z = +11 -> -8)
    const carZ = 2.0 + Math.sin(timeSeconds * 0.45) * 6.5;
    const carFacingNegZ = Math.cos(timeSeconds * 0.45) <= 0;
    dynamicCar.position.set(0.3, 0.04, carZ);
    dynamicCar.rotation.y = carFacingNegZ ? 0 : Math.PI;
    dynamicCar.updateMatrixWorld(true);

    // Subtle rotation on copper centerpiece
    copperKnot.rotation.y = timeSeconds * 0.35;

    // Modulate emissive materials for day vs night
    matNeonMagenta.emissiveIntensity = 1.4 + nightFactor * 4.2;
    matNeonCyan.emissiveIntensity = 1.3 + nightFactor * 4.0;
    matWarmLamp.emissiveIntensity = 0.25 + nightFactor * 4.2;
    matHeadlight.emissiveIntensity = 0.6 + nightFactor * 5.0;
    matTaillight.emissiveIntensity = 0.5 + nightFactor * 4.2;

    const lights: LumenLight[] = [];

    // 1. Dual Neon Tube Lights on the right building facade
    lights.push({
      id: 'neon_magenta',
      kind: 'tube',
      position: [10.1, 5.9, -9.1],
      directionOrEnd: [10.1, 5.9, -3.2],
      color: [1.0, 0.14, 0.58],
      intensity: 12.0 * duskGlow,
      range: 19.0,
      radius: 0.25,
      castShadows: true,
      contributeGI: true,
    });
    lights.push({
      id: 'neon_cyan',
      kind: 'tube',
      position: [10.1, 6.7, -1.8],
      directionOrEnd: [10.1, 6.7, 3.4],
      color: [0.08, 0.92, 1.0],
      intensity: 11.0 * duskGlow,
      range: 18.0,
      radius: 0.25,
      castShadows: true,
      contributeGI: true,
    });

    // 2. Short North Lighted Street Arch — 5 individual downward-aimed warm Edison bulb lights!
    // Directly illuminates the avenue & car passing beneath without side-blasting adjacent walls.
    if (nightFactor > 0.05) {
      for (let i = 0; i < archBulbs.length; i++) {
        const b = archBulbs[i];
        lights.push({
          id: `short_north_bulb_${i}`,
          kind: 'spot',
          position: [b.x, b.y - 0.15, b.z],
          directionOrEnd: [0, -1, 0],
          color: [1.0, 0.8, 0.46],
          intensity: 38.0 * nightFactor,
          range: 20.0,
          innerAngle: 0.55,
          outerAngle: 1.22,
          radius: 0.3,
          castShadows: true,
          contributeGI: true,
        });
      }

      // 3. Heritage Sidewalk Streetlamps (downward warm spots with soft SDF shadows!)
      for (let i = 0; i < streetLampPositions.length; i++) {
        const lp = streetLampPositions[i];
        lights.push({
          id: `streetlamp_${i}`,
          kind: 'spot',
          position: [lp.x, lp.y - 0.15, lp.z],
          directionOrEnd: [0, -1, 0],
          color: [1.0, 0.76, 0.42],
          intensity: 15.0 * nightFactor,
          range: 14.0,
          innerAngle: 0.55,
          outerAngle: 1.18,
          radius: 0.3,
          castShadows: true,
          contributeGI: true,
        });
      }

      // 4. Warm Arcade Recessed Downlights (showing soft bounced illumination inside the colonnade!)
      for (let z = -9.0; z <= 7.0; z += 5.3) {
        lights.push({
          id: `arcade_${z}`,
          kind: 'point',
          position: [-8.4, 4.1, z],
          color: [1.0, 0.68, 0.36],
          intensity: 6.5 * nightFactor,
          range: 9.5,
          radius: 0.25,
          castShadows: true,
          contributeGI: true,
        });
      }

      // 5. Moving Car Headlights (spot cones) + Taillights (crimson point glow)
      const fwdZ = carFacingNegZ ? -1 : 1;
      const headZ = carZ + fwdZ * 2.15;
      const tailZ = carZ - fwdZ * 2.15;
      for (const sx of [-0.62, 0.62]) {
        lights.push({
          id: `car_head_${sx}`,
          kind: 'spot',
          position: [0.3 + sx, 0.72, headZ],
          directionOrEnd: [0, -0.18, fwdZ],
          color: [1.0, 0.96, 0.86],
          intensity: 22.0 * nightFactor,
          range: 18.0,
          innerAngle: 0.24,
          outerAngle: 0.58,
          radius: 0.18,
          castShadows: true,
          contributeGI: true,
        });
      }
      for (const sx of [-0.66, 0.66]) {
        lights.push({
          id: `car_tail_${sx}`,
          kind: 'spot',
          position: [0.3 + sx, 0.68, tailZ],
          directionOrEnd: [0, -0.24, -fwdZ],
          color: [1.0, 0.08, 0.06],
          intensity: 9.5 * nightFactor,
          range: 8.5,
          innerAngle: 0.35,
          outerAngle: 0.82,
          radius: 0.16,
          castShadows: false,
          contributeGI: true,
        });
      }
    }

    // 6. Back Tower Flickering Lit Windows (`rect` forward emitters!)
    for (let i = 0; i < windowMeshes.length; i++) {
      const w = windowMeshes[i];
      const pulse = 0.5 + 0.5 * Math.sin(timeSeconds * 0.35 + w.phase);
      const isLit = pulse > 0.28 ? 1.0 : 0.12;
      const eLevel = nightFactor * isLit;
      w.mat.emissiveIntensity = eLevel * 2.4;

      if (eLevel > 0.35 && i % 2 === 0) {
        lights.push({
          id: `win_${i}`,
          kind: 'rect',
          position: [w.mesh.position.x, w.mesh.position.y, w.mesh.position.z + 0.2],
          directionOrEnd: [0, -0.12, 1],
          color: [w.mat.emissive.r, w.mat.emissive.g, w.mat.emissive.b],
          intensity: 7.0 * eLevel,
          range: 12.5,
          radius: 0.65,
          castShadows: false,
          contributeGI: true,
        });
      }
    }

    return lights;
  };

  const setSunDirection = (dir: THREE.Vector3): void => {
    uSunDir.value.copy(dir).normalize();
    uSunStrength.value = Math.max(0, Math.min(1, (dir.y - 0.05) * 2.5));
  };

  return {
    staticGroup,
    dynamicCar,
    sunLight,
    staticProxies,
    setSunDirection,
    update,
  };
}
