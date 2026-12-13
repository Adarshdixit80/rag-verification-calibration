import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const { chromium } = require('../frontend/node_modules/playwright');

const OUT = path.resolve(__dirname, '..', 'docs', 'screenshots');
const BASE = 'http://127.0.0.1:5173';

(async () => {
  const b = await chromium.launch({ headless: true });
  const p = await (await b.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
  const errs = [];
  p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });

  await p.goto(`${BASE}/consensus`, { waitUntil: 'networkidle' });
  await p.waitForSelector('text=3 / 3 Checkpoints Loaded', { timeout: 15000 });
  await p.getByRole('button', { name: 'Run 3-Model Vote' }).click();
  await p.waitForSelector('text=Majority Decision:', { timeout: 30000 });
  await p.waitForTimeout(400);
  await p.screenshot({ path: path.join(OUT, '14_live_3model_consensus.png'), fullPage: true });

  await p.goto(`${BASE}/diagnostics`, { waitUntil: 'networkidle' });
  await p.waitForTimeout(400);
  await p.screenshot({ path: path.join(OUT, '15_model_diagnostics.png'), fullPage: true });

  await p.goto(`${BASE}/paper`, { waitUntil: 'networkidle' });
  await p.waitForTimeout(600);
  await p.screenshot({ path: path.join(OUT, '16_research_paper_pdf.png'), fullPage: true });

  await b.close();
  console.log('Captured 3 new screenshots! Console errors:', errs.length, errs);
})();
