import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { WebGPURenderer } from 'three/webgpu';
import {
  WebLumenSystem,
  type LumenQualityPreset,
  type LumenRenderMode,
  type LumenVizMode,
} from '../lib/index.js';
import { CAMERA_PRESETS, buildNeonCourtyardScene } from './courtyardScene.js';
import { DemoHUD } from './hud.js';
import './styles.css';

async function main(): Promise<void> {
  const canvas = document.getElementById('viewport') as HTMLCanvasElement;
  const renderer = new WebGPURenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  await renderer.init();
  const isWebGPU = Boolean(
    (renderer.backend as { isWebGPUBackend?: boolean } | null)?.isWebGPUBackend
  );

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#101828');

  const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.2, 240);
  const heroCam = CAMERA_PRESETS.hero;
  camera.position.set(...heroCam.position);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.target.set(...heroCam.target);
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.minDistance = 3.0;
  controls.maxDistance = 55.0;
  controls.update();

  const courtyard = buildNeonCourtyardScene(scene);

  const lumen = new WebLumenSystem(renderer, scene, camera, {
    worldCenter: [0, 6.5, -1.5],
    worldHalfExtentXZ: 20,
    worldHeightY: 16,
    quality: 'medium',
    renderMode: 'hybrid',
    visualizationMode: 'final',
    giIntensity: 1.15,
    multiBounceGain: 0.6,
    reflectionIntensity: 1.05,
    screenSpaceStrength: 0.85,
    directLightIntensity: 1.1,
    bloomStrength: 0.22,
  });

  // Register static architectural proxies + animated dynamic car
  for (const proxy of courtyard.staticProxies) {
    lumen.addStaticProxy(proxy);
  }
  lumen.addDynamicObject(courtyard.dynamicCar);

  let currentHour = 11.0;
  let simTime = 0;
  let timeCyclePlaying = false;
  const HOURS_PER_SECOND = 24.0 / 6.0; // Full 24h cycle every 6 seconds

  const syncTimeOfDay = (hour: number) => {
    currentHour = hour;
    const skyState = lumen.setTimeOfDay(hour);
    courtyard.setSunDirection(skyState.sunDirection);
    courtyard.sunLight.color.copy(skyState.sunColor);
    courtyard.sunLight.intensity = skyState.sunIntensity;
    courtyard.sunLight.position.copy(skyState.sunDirection).multiplyScalar(42);
    courtyard.sunLight.target.position.set(0, 0, -1.5);
    courtyard.sunLight.target.updateMatrixWorld();
  };

  const applyCameraPreset = (id: string) => {
    const preset = CAMERA_PRESETS[id] ?? CAMERA_PRESETS.hero;
    camera.position.set(...preset.position);
    controls.target.set(...preset.target);
    controls.update();
    hud.setActiveCamera(preset.id);
  };

  const hud = new DemoHUD({
    onSelectHour: (h) => syncTimeOfDay(h),
    onToggleTimeCycle: (playing) => {
      timeCyclePlaying = playing;
    },
    onSelectRenderMode: (m) => lumen.setRenderMode(m),
    onSelectVizMode: (v) => lumen.setVisualizationMode(v),
    onSelectCameraPreset: (id) => applyCameraPreset(id),
    onSelectQuality: (q) => lumen.setQuality(q),
    onGiIntensity: (v) => lumen.setGiIntensity(v),
    onMultiBounce: (v) => lumen.setMultiBounceGain(v),
    onReflectionIntensity: (v) => lumen.setReflectionIntensity(v),
    onDirectIntensity: (v) => lumen.setDirectLightIntensity(v),
  });

  hud.setBackendBadge(isWebGPU ? 'WebGPU · RC3D' : 'WebGL2 Fallback');
  syncTimeOfDay(currentHour);
  lumen.setLights(courtyard.update(0, currentHour));

  await lumen.prewarm((p) => {
    console.log(`[WebLumen prewarm] ${p.stage} ${p.completed}/${p.total}`);
  });
  console.log('[WebLumen demo] prewarm complete');

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // Expose verification harness for automated Playwright WebGPU checks
  (window as any).__WEBLUMEN_HARNESS__ = {
    isWebGPU,
    backendName: (renderer.backend as any)?.constructor?.name ?? 'Unknown',
    setTimeOfDay(hour: number) {
      hud.setHour(hour);
      syncTimeOfDay(hour);
    },
    setRenderMode(mode: LumenRenderMode) {
      hud.setActiveRenderMode(mode);
      lumen.setRenderMode(mode);
    },
    setVizMode(viz: LumenVizMode) {
      hud.setActiveVizMode(viz);
      lumen.setVisualizationMode(viz);
    },
    setQuality(q: LumenQualityPreset) {
      hud.setActiveQuality(q);
      lumen.setQuality(q);
    },
    setCameraPreset(id: string) {
      applyCameraPreset(id);
    },
    getStats() {
      return lumen.getStats();
    },
  };

  let lastTime = performance.now();
  let hudAccum = 0.25; // populate telemetry immediately on first frame

  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const dt = Math.min(0.05, (now - lastTime) * 0.001);
    lastTime = now;
    simTime += dt;

    if (timeCyclePlaying) {
      const nextHour = (currentHour + dt * HOURS_PER_SECOND) % 24.0;
      syncTimeOfDay(nextHour);
      hud.setHour(nextHour);
    }

    controls.update();
    const activeLights = courtyard.update(simTime, currentHour);
    lumen.setLights(activeLights);
    lumen.render();

    hudAccum += dt;
    if (hudAccum >= 0.2) {
      hud.updateStats(lumen.getStats());
      hudAccum = 0;
    }
  });
}

main().catch((err) => {
  console.error('[WebLumen demo boot error]', err);
});
