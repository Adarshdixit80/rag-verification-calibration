import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const { chromium } = require('../frontend/node_modules/playwright');

const BASE_URL = process.env.VERIRAG_URL || 'http://127.0.0.1:5173';
const OUT_DIR = path.resolve(__dirname, '..', 'docs', 'screenshots');
fs.mkdirSync(OUT_DIR, { recursive: true });

const ROUTES = [
  { path: '/', name: '01_overview' },
  { path: '/verify', name: '02_live_verification' },
  { path: '/playground', name: '03_evidence_playground' },
  { path: '/calibration', name: '04_calibration_lab' },
  { path: '/reliability', name: '05_reliability_analysis' },
  { path: '/comparison', name: '06_model_comparison' },
  { path: '/selective', name: '07_selective_prediction' },
  { path: '/experiments', name: '08_experiment_results' },
  { path: '/history', name: '09_prediction_history' },
  { path: '/paper', name: '10_research_paper' },
  { path: '/about', name: '11_about' },
  { path: '/settings', name: '12_settings' },
];

const report = {
  baseUrl: BASE_URL,
  timestamp: new Date().toISOString(),
  consoleErrors: [],
  pageErrors: [],
  failedRequests: [],
  routes: [],
  interactions: [],
  screenshots: [],
};

async function run() {
  const browser = await chromium.launch({ headless: true });

  // 1. Desktop 1440x900 Light mode — all 12 routes
  const desktopCtx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await desktopCtx.newPage();

  page.on('console', (msg) => {
    if (msg.type() === 'error') report.consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => report.pageErrors.push(String(err)));
  page.on('response', (res) => {
    if (res.status() >= 400 && !res.url().includes('/api/paper/pdf')) {
      report.failedRequests.push(`${res.status()} ${res.url()}`);
    }
  });

  for (const r of ROUTES) {
    await page.goto(`${BASE_URL}${r.path}`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(450);
    const shotPath = path.join(OUT_DIR, `${r.name}_desktop_light.png`);
    await page.screenshot({ path: shotPath, fullPage: true });
    report.screenshots.push(path.basename(shotPath));
    const title = await page.locator('h1').first().textContent().catch(() => '');
    report.routes.push({ route: r.path, heading: title?.trim() || '', status: 'OK' });
  }

  // Interactive check 1: Live Verification real inference output
  await page.goto(`${BASE_URL}/verify`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'Load Research Example' }).click();
  await page.getByRole('button', { name: 'Verify Summary' }).click();
  await page.waitForSelector('text=Raw Confidence (T=1.0)', { timeout: 20000 });
  await page.waitForTimeout(400);
  const liveOk = await page.getByText('Raw Confidence (T=1.0)').isVisible().catch(() => false);
  report.interactions.push({ name: 'Live Verification REAL inference', passed: liveOk });
  const liveShot = path.join(OUT_DIR, '02_live_verification_REAL_inference.png');
  await page.screenshot({ path: liveShot, fullPage: true });
  report.screenshots.push(path.basename(liveShot));

  // Interactive check 2: Evidence Playground Run All 10 Conditions (real live inference)
  await page.goto(`${BASE_URL}/playground`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'Run All 10 Conditions' }).click();
  await page.waitForSelector('text=Interactive 10-Condition Results Table', { timeout: 60000 });
  await page.waitForTimeout(500);
  const allTable = await page.getByText('Interactive 10-Condition Results Table').isVisible().catch(() => false);
  report.interactions.push({ name: 'Evidence Playground Run All 10 Conditions (LIVE)', passed: allTable });
  const pgShot = path.join(OUT_DIR, '03_evidence_playground_all10.png');
  await page.screenshot({ path: pgShot, fullPage: true });
  report.screenshots.push(path.basename(pgShot));

  // Interactive check 3: Reliability PNGs loaded
  await page.goto(`${BASE_URL}/reliability`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(600);
  const imgStats = await page.evaluate(() =>
    Array.from(document.querySelectorAll('img')).map((img) => ({
      alt: img.alt,
      loaded: img.complete && img.naturalWidth > 0,
      width: img.naturalWidth,
    })),
  );
  report.interactions.push({
    name: 'Archived PNG figures loaded',
    passed: imgStats.length === 3 && imgStats.every((i) => i.loaded),
    detail: imgStats,
  });

  // Interactive check 4: Start Research Demo modal
  await page.getByRole('button', { name: 'Start Research Demo' }).click();
  await page.waitForTimeout(300);
  const demoVisible = await page.getByText('Faculty Research Demo (1/10)').isVisible().catch(() => false);
  report.interactions.push({ name: 'Faculty Research Demo modal', passed: demoVisible });
  const demoShot = path.join(OUT_DIR, '13_faculty_demo_modal.png');
  await page.screenshot({ path: demoShot });
  report.screenshots.push(path.basename(demoShot));
  await page.getByRole('button', { name: 'Close demo' }).click();

  // Interactive check 5: Dark mode toggle on Overview
  await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'Toggle dark mode' }).click();
  await page.waitForTimeout(400);
  const darkShot = path.join(OUT_DIR, '01_overview_desktop_dark.png');
  await page.screenshot({ path: darkShot, fullPage: true });
  report.screenshots.push(path.basename(darkShot));
  await page.getByRole('button', { name: 'Toggle dark mode' }).click();

  await desktopCtx.close();

  // 2. Laptop 1366x768
  const laptopCtx = await browser.newContext({ viewport: { width: 1366, height: 768 } });
  const laptopPage = await laptopCtx.newPage();
  await laptopPage.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
  await laptopPage.waitForTimeout(400);
  const lapShot = path.join(OUT_DIR, '01_overview_laptop_1366x768.png');
  await laptopPage.screenshot({ path: lapShot });
  report.screenshots.push(path.basename(lapShot));
  await laptopCtx.close();

  // 3. Mobile 390x844
  const mobileCtx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  const mobilePage = await mobileCtx.newPage();
  await mobilePage.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
  await mobilePage.waitForTimeout(400);
  const mobShot = path.join(OUT_DIR, '01_overview_mobile_390x844.png');
  await mobilePage.screenshot({ path: mobShot });
  report.screenshots.push(path.basename(mobShot));
  await mobilePage.getByRole('button', { name: 'Open navigation' }).click();
  await mobilePage.waitForTimeout(250);
  const mobNavShot = path.join(OUT_DIR, '01_overview_mobile_menu.png');
  await mobilePage.screenshot({ path: mobNavShot });
  report.screenshots.push(path.basename(mobNavShot));
  await mobileCtx.close();

  await browser.close();

  fs.writeFileSync(path.join(OUT_DIR, 'browser_audit_results.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({
    routesChecked: report.routes.length,
    screenshotsCaptured: report.screenshots.length,
    consoleErrors: report.consoleErrors.length,
    pageErrors: report.pageErrors.length,
    failedRequests: report.failedRequests.length,
    interactions: report.interactions,
  }, null, 2));
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
