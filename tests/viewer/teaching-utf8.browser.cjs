// Exercise a running local 'cliste teach' with a real browser and no saved lesson.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const url = new URL(process.argv[2]);
assert.equal(url.hostname, '127.0.0.1');

async function check() {
  const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN, headless: true });
  try {
    const page = await browser.newPage();
    const errors = [];
    const posts = [];
    page.on('pageerror', err => errors.push(err.message));
    page.on('request', req => { if (req.method() === 'POST') posts.push(new URL(req.url()).pathname); });
    await page.goto(url.href);
    const details = page.locator('#digital-input');
    await details.locator('summary').click();
    const input = page.locator('#digital-text');
    const output = page.locator('#digital-output');
    const report = page.locator('#digital-report');
    for (const [width, value] of [[1300, 'Cat  chat\nŁódź · 猫 🐈'], [390, 'é'.repeat(130) + '<b>?</b>']]) {
      await page.setViewportSize({width, height: 850});
      await input.fill(value);
      assert.equal(await report.textContent(), '');
      await page.locator('#digital-read').click();
      await page.waitForFunction(() => document.querySelector('#digital-report').textContent.includes('Exact readback'));
      assert.equal(await output.textContent(), value);
      assert.equal(await output.locator('b').count(), 0);
      assert.ok(await output.evaluate(node => node.scrollWidth <= node.clientWidth + 1));
      console.log(width,await report.textContent());
    }
    assert.deepEqual(posts,['/api/utf8','/api/utf8']);
    assert.deepEqual(errors,[]);
    await page.reload();
    assert.equal(await output.textContent(),'');
  } finally {
    await browser.close();
  }
}
check().catch(error => { console.error(error); process.exitCode=1; });
