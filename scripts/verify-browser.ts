import fs from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';

const CHROME_PATH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const APP_URL = process.env.WEBLUMEN_URL || 'http://127.0.0.1:4174';
const OUT_DIR = path.resolve('screenshots');

async function main(): Promise<void> {
  await fs.mkdir(OUT_DIR, { recursive: true });

  console.log(`Launching Chrome with WebGPU at ${APP_URL}...`);
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: false, // macOS Metal WebGPU hardware acceleration works reliably in headed mode
    args: [
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan,UseSkiaRenderer',
      '--use-angle=metal',
      '--ignore-gpu-blocklist',
      '--window-size=1280,760',
    ],
  });

  const context = await browser.newContext({
    viewport: { width: 1280, height: 720 },
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();

  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];

  page.on('console', (msg) => {
    const text = msg.text();
    if (msg.type() === 'error') {
      consoleErrors.push(text);
      console.error(`[browser console.error] ${text}`);
    } else {
      console.log(`[browser ${msg.type()}] ${text}`);
    }
  });

  page.on('pageerror', (err) => {
    pageErrors.push(String(err));
    console.error(`[browser pageerror]`, err);
  });

  await page.goto(APP_URL, { waitUntil: 'domcontentloaded', timeout: 30_000 });
  await page.waitForFunction(() => Boolean((window as any).__WEBLUMEN_HARNESS__), null, {
    timeout: 20_000,
  });

  const initInfo = await page.evaluate(() => {
    const h = (window as any).__WEBLUMEN_HARNESS__;
    return { backendName: h.backendName, isWebGPU: h.isWebGPU };
  });
  console.log('Initialized backend:', initInfo);

  const snap = async (filename: string, settleMs = 650) => {
    await page.waitForTimeout(settleMs);
    const stats = await page.evaluate(() => (window as any).__WEBLUMEN_HARNESS__.getStats());
    const outPath = path.join(OUT_DIR, filename);
    await page.screenshot({ path: outPath });
    console.log(
      `Saved ${filename} | FPS=${stats.smoothedFps} | mode=${stats.renderMode} | viz=${stats.visualizationMode} | lights=${stats.activeLightCount} | proxies=${stats.staticProxyCount}+${stats.dynamicProxyCount}`
    );
    return stats;
  };

  // 1. Midday Hero Courtyard (Full Hybrid WebLumen)
  await snap('01-midday-hybrid.png', 1000);

  // 2. Midday Hero Courtyard (WebLumen OFF — direct only comparison)
  await page.evaluate(() => {
    (window as any).__WEBLUMEN_HARNESS__.setRenderMode('off');
  });
  await snap('02-midday-off.png');

  // 3. Arcade Color-Bleed Close-Up (Midday Hybrid)
  await page.evaluate(() => {
    const h = (window as any).__WEBLUMEN_HARNESS__;
    h.setRenderMode('hybrid');
    h.setCameraPreset('arcade');
  });
  await snap('03-arcade-gi-bounce.png');

  // 4. Golden Hour Sunset Hero
  await page.evaluate(() => {
    const h = (window as any).__WEBLUMEN_HARNESS__;
    h.setCameraPreset('hero');
    h.setTimeOfDay(17.85);
  });
  await snap('04-sunset-golden.png');

  // 5. Neon Night Hero (Full Hybrid RC3D + Tiled Many-Light + Reflections + Bloom)
  await page.evaluate(() => {
    const h = (window as any).__WEBLUMEN_HARNESS__;
    h.setTimeOfDay(21.5);
    h.setCameraPreset('hero');
  });
  await snap('05-night-neon-hybrid.png', 850);

  // 6. Neon Night OFF (Direct only comparison!)
  await page.evaluate(() => {
    (window as any).__WEBLUMEN_HARNESS__.setRenderMode('off');
  });
  await snap('06-night-off.png');

  // 7. Neon Night Water Pool & Chrome Reflections
  await page.evaluate(() => {
    const h = (window as any).__WEBLUMEN_HARNESS__;
    h.setRenderMode('hybrid');
    h.setCameraPreset('water');
  });
  await snap('07-night-water-reflections.png');

  // 8. Inspector: 3D Radiance Cascades Indirect Diffuse (RC3D GI)
  await page.evaluate(() => {
    const h = (window as any).__WEBLUMEN_HARNESS__;
    h.setCameraPreset('hero');
    h.setVizMode('rc-indirect');
  });
  await snap('08-inspector-rc3d.png');

  // 9. Inspector: Tiled Analytic Direct Lights + SDF Soft Shadows
  await page.evaluate(() => {
    (window as any).__WEBLUMEN_HARNESS__.setVizMode('tiled-lights');
  });
  await snap('09-inspector-tiled-lights.png');

  // 10. Inspector: 3D SDF Voxel Radiance
  await page.evaluate(() => {
    (window as any).__WEBLUMEN_HARNESS__.setVizMode('sdf-voxels');
  });
  await snap('10-inspector-sdf-voxels.png');

  await browser.close();

  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    console.error(
      `Verification FAILED: ${consoleErrors.length} console errors, ${pageErrors.length} page errors`
    );
    process.exit(1);
  }
  console.log('Browser verification PASSED with 0 console/page/WGSL errors!');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
