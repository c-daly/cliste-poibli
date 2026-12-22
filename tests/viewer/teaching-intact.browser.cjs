// Run against a local cliste teach without changing a saved learner.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');

async function check(url) {
  assert.equal(new URL(url).hostname, '127.0.0.1');
  const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 780 } });
    page.setDefaultTimeout(5000);
    await page.goto(url);
    await page.locator('#intact-panel summary').click();
    async function use(action, parts) {
      await page.fill('#intact-parts', parts);
      await page.click('#intact-' + action);
      await page.waitForSelector('#intact-' + action + ':enabled');
      return page.locator('#intact-results li').allTextContents();
    }
    await use('teach', 'rain\n猫');
    await use('teach', '<b>street</b>\nrain');
    assert.deepEqual((await use('recall', 'rain')).sort(), ['<b>street</b> · rain', 'rain · 猫']);
    assert.equal(await page.locator('#intact-results b').count(), 0);
    assert.match(await page.textContent('#intact-report'), /2 tied matches/);
    assert.deepEqual(await use('recall', '猫\nrain'), ['rain · 猫']);
    await page.click('#intact-clear');
    assert.deepEqual(await use('recall', 'rain'), []);
    assert.match(await page.textContent('#intact-report'), /No match/);
  } finally {
    await browser.close();
  }
}

check(process.argv[2]).catch(error => { console.error(error); process.exitCode = 1; });
