import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

const source = (await readFile(new URL('../../src/cliste/viewer/static/teaching.js', import.meta.url), 'utf8')).split("onForm('create-form'")[0];

function workspace() {
  const elements = new Map();
  const drawing = [];
  const context = {
    measureText(text) { return { width: text.length * 12, actualBoundingBoxLeft: 1, actualBoundingBoxRight: text.length * 12, actualBoundingBoxAscent: 16, actualBoundingBoxDescent: 4 }; },
    drawImage(...args) { drawing.push(['image', ...args]); },
    fillText(...args) { drawing.push(['text', ...args]); },
    fillRect() {},
  };
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      id, value: '', checked: false, disabled: false, hidden: false, dataset: {}, children: [],
      classList: { toggle() {} }, setAttribute() {}, addEventListener() {},
      append(...items) { this.children.push(...items); },
      replaceChildren(...items) { this.children = items; },
      getContext() { return context; },
      querySelectorAll() { return []; },
    });
    return elements.get(id);
  }
  const document = {
    getElementById: element,
    createElement: (tag) => element(`created-${tag}-${elements.size}`),
    querySelectorAll(selector) {
      if (selector === '[data-import-action]') return [...elements.values()].filter((value) => value.dataset.importAction);
      if (selector === '[data-revoked=true]') return [];
      return [...elements.values()];
    },
  };
  const sandbox = vm.createContext({ document, setTimeout, clearTimeout });
  vm.runInContext(source, sandbox);
  const evaluate = (code) => vm.runInContext(code, sandbox);
  element('lidar-file').files = [];
  element('text-background').value = 'image';
  element('text-font').value = 'sans'; element('text-size').value = '24';
  element('text-color').value = '#ffffff'; element('card-text').value = 'Hi';
  element('text-x').value = '20'; element('text-y').value = '30';
  evaluate("state.a = 'first'; state.cards = [{id:'first',label:'First image',width:320,height:160}]; composer.sourceId = 'first'; composer.source = {naturalWidth:320,naturalHeight:160};");
  return { element, drawing, evaluate, sandbox };
}

test('scan queries need a file and pairing also needs a selected image', () => {
  const page = workspace();
  page.evaluate("state.selected = 'learner'; updateControls()");
  assert.equal(page.element('lidar-read').disabled, false);
  assert.equal(page.element('lidar-query').disabled, true);
  assert.equal(page.element('lidar-pair').disabled, true);
  page.element('lidar-file').files = [{name: 'scan.json'}];
  page.evaluate('updateControls()');
  assert.equal(page.element('lidar-query').disabled, false);
  assert.equal(page.element('lidar-pair').disabled, false);
  page.evaluate('state.a = null; updateControls()');
  assert.equal(page.element('lidar-query').disabled, false);
  assert.equal(page.element('lidar-pair').disabled, true);
  assert.equal(page.element('lidar-read').disabled, true);
  page.evaluate('state.busy = true; updateControls()');
  assert.equal(page.element('lidar-query').disabled, true);
});

test('overlay keeps source dimensions and records observer placement while drawing chosen ink', async () => {
  const page = workspace();
  await page.evaluate('renderTextPreview()');
  assert.equal(page.element('text-preview').width, 320);
  assert.equal(page.element('text-preview').height, 160);
  assert.equal(page.evaluate('state.textValid'), true);
  assert.equal(page.evaluate('composer.annotation.kind'), 'text_overlay');
  assert.equal(page.evaluate('composer.annotation.source_card_id'), 'first');
  assert.equal(page.evaluate('composer.annotation.color'), '#ffffff');
  assert.equal(page.evaluate('composer.annotation.x'), 20);
  assert.deepEqual(page.drawing.find((operation) => operation[0] === 'text'), ['text', 'Hi', 21, 46]);
});

test('overlay refuses clipped text and does not leave a previously valid preview sendable', async () => {
  const page = workspace();
  await page.evaluate('renderTextPreview()');
  page.drawing.length = 0;
  page.element('text-y').value = '150';
  await page.evaluate('renderTextPreview()');
  assert.equal(page.evaluate('state.textValid'), false);
  assert.equal(page.element('send-text').disabled, true);
  assert.match(page.element('text-preview-info').textContent, /does not fit/);
  assert.equal(page.drawing.some((operation) => operation[0] === 'text'), false);
});

test('ink overhang is checked even when advance width alone would fit', async () => {
  const page = workspace();
  page.element('text-x').value = '296';
  await page.evaluate('renderTextPreview()');
  assert.equal(page.evaluate('state.textValid'), false);
  assert.match(page.element('text-preview-info').textContent, /does not fit/);
});

test('an older source-image load cannot replace a newer selection or annotation', async () => {
  const page = workspace(); const pending = [];
  page.sandbox.Image = class {
    constructor() { this.naturalWidth = 400; this.naturalHeight = 180; }
    decode() { return new Promise((resolve) => pending.push(resolve)); }
  };
  page.evaluate("composer.sourceId = null; state.cards.push({id:'second',label:'Second image',width:400,height:180});");
  const first = page.evaluate('renderTextPreview()');
  page.evaluate("state.a = 'second'");
  const second = page.evaluate('renderTextPreview()');
  pending[0](); await first;
  assert.equal(page.evaluate('state.textValid'), false);
  pending[1](); await second;
  assert.equal(page.evaluate('composer.annotation.source_card_id'), 'second');
  assert.equal(page.element('text-preview').width, 400);
  assert.equal(page.evaluate('state.textValid'), true);
});

test('cancellation remains usable during a learner operation; remember remains blocked', () => {
  const page = workspace();
  page.element('cancel-button').dataset = { importAction: 'cancel', jobId: 'running' };
  page.element('remember-button').dataset = { importAction: 'remember', jobId: 'done' };
  page.evaluate("state.busy = true; state.selected = 'learner'; imports.jobs = [{id:'running',status:'running',imported:1},{id:'done',status:'completed',imported:2}]; updateControls();");
  assert.equal(page.element('cancel-button').disabled, false);
  assert.equal(page.element('remember-button').disabled, true);
  page.evaluate("state.busy = false; updateControls();");
  assert.equal(page.element('remember-button').disabled, false);
});

test('remembered counts belong to the selected learner and never imply automatic admission', () => {
  const page = workspace();
  page.element('remember-button').dataset = { importAction: 'remember', jobId: 'done' };
  page.evaluate("state.selected = 'one'; imports.jobs = [{id:'done',status:'completed',imported:2,remembered_by:{one:2}}]; updateControls();");
  assert.equal(page.element('remember-button').disabled, true);
  page.evaluate("state.selected = 'two'; updateControls();");
  assert.equal(page.element('remember-button').disabled, false);
});

test('duplicate frames count as one retained card and do not leave remembering unfinished', () => {
  const page = workspace();
  page.element('remember-button').dataset = { importAction: 'remember', jobId: 'done' };
  page.evaluate("state.selected = 'one'; imports.jobs = [{id:'done',status:'completed',imported:4,unique_cards:1,cards:[{id:'same'},{id:'same'},{id:'same'},{id:'same'}],remembered_by:{one:1}}]; updateControls();");
  assert.equal(page.evaluate('importedCount(imports.jobs[0])'), 4);
  assert.equal(page.evaluate('uniqueImportedCount(imports.jobs[0])'), 1);
  assert.equal(page.element('remember-button').disabled, true);
  page.evaluate('delete imports.jobs[0].unique_cards; updateControls();');
  assert.equal(page.evaluate('uniqueImportedCount(imports.jobs[0])'), 1);
  assert.equal(page.element('remember-button').disabled, true);
  page.evaluate("state.selected = 'two'; updateControls();");
  assert.equal(page.element('remember-button').disabled, false);
});

test('imports show the saved source URL and download progress before the first card exists', () => {
  const page = workspace();
  assert.equal(page.evaluate("importTitle({id:'opaque-id',parameters:{url:'https://example.org/scenes.zip'}})"), 'https://example.org/scenes.zip');
  assert.equal(page.evaluate("importProgressText({stage:'importing',progress:{phase:'downloading',download_bytes:1048576,total_bytes:2097152}})"), 'Downloading · 1.0 MiB of 2.0 MiB (50%)');
  assert.equal(page.evaluate("importProgressText({stage:'importing',progress:{phase:'reading',items:3}})"), 'Reading images · 3 images processed');
  assert.equal(page.evaluate("importProgressText({stage:'remembering',progress:{phase:'complete',items:3}})"), 'Adding memories');
});
