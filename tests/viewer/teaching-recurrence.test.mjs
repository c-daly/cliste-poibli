import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

const source = (await readFile(new URL('../../src/cliste/viewer/static/teaching.js', import.meta.url), 'utf8')).split("onForm('create-form'")[0];

function workspace(globals = {}) {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      id, children: [], dataset: {}, style: {}, disabled: false, checked: false, value: '',
      classList: { toggle() {} }, setAttribute() {}, addEventListener() {},
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; },
    });
    return elements.get(id);
  }
  const document = {
    getElementById: element,
    createElement: (tag) => element(`${tag}-${elements.size}`),
    querySelectorAll: (selector) => selector.startsWith('[data-') ? [] : [...elements.values()],
  };
  const context = vm.createContext({ document, setTimeout, clearTimeout, ...globals });
  vm.runInContext(source, context);
  element('lidar-file').files = [];
  return { element, elements, evaluate: (code) => vm.runInContext(code, context) };
}

function text(element) {
  return [element.textContent || '', ...element.children.map(text)].join(' ');
}

test('recurrence is opt-in per learner and cannot be enabled twice through the controls', () => {
  const page = workspace();
  page.evaluate("state.selected = 'learner'; state.a = 'query'; state.learner = {recurrence:{enabled:false}}; updateControls();");
  assert.equal(page.element('recurrence-enable').disabled, false);
  assert.equal(page.element('recurrence-query').disabled, true);
  assert.equal(page.element('recurrence-alignment').disabled, true);
  page.evaluate('state.learner.recurrence.enabled = true; updateControls();');
  assert.equal(page.element('recurrence-enable').disabled, true);
  assert.equal(page.element('recurrence-query').disabled, false);
  assert.equal(page.element('recurrence-alignment').disabled, false);
  assert.equal(page.element('associate').disabled, false);
  page.evaluate('state.busy = true; updateControls();');
  assert.equal(page.element('recurrence-query').disabled, true);
  assert.equal(page.element('recurrence-alignment').disabled, true);
});

test('status distinguishes earlier memories, acquired encounters, and added storage', () => {
  const page = workspace();
  page.evaluate(`state.learner = {episodes:7,recurrence:{enabled:true,local_patterns:14,local_capacity:128,patterns:9,arrangement_capacity:512,occurrence_episodes:4,older_memories:3,presentations:4,distinct_sources:3,repeated_presentations:1,added_storage_bytes:2048,local_bank_bytes:4096}}; renderRecurrenceStatus();`);
  assert.match(page.element('recurrence-status').textContent, /4 of 7 memories; 3 earlier memories/);
  assert.match(page.element('recurrence-status').textContent, /4 acquired encounters, 3 distinct pixel sources, 1 repeated/);
  assert.match(page.element('recurrence-storage').textContent, /2.0 KiB/);
  assert.match(page.element('recurrence-storage').textContent, /additional retained state/);
});

test('recall compares three separate methods and shows missing evidence plainly', () => {
  const page = workspace();
  page.evaluate(`renderRecurrence({query_card:'query',min_support:2,ordinary:{status:'empty',matches:[]},pieces:{status:'insufficient_support',matches:[]},arrangements:{status:'no_matches',matches:[]}});`);
  const displayed = text(page.element('results'));
  assert.match(displayed, /Ordinary visual association/);
  assert.match(displayed, /Acquired pieces/);
  assert.match(displayed, /Acquired arrangements/);
  assert.match(displayed, /insufficient support/);
  assert.match(displayed, /scores are not comparable/);
  assert.match(displayed, /Queries do not acquire patterns/);
});

test('contribution boxes use decoded-memory coordinates and images, not original cards', () => {
  const page = workspace();
  page.evaluate(`recurrenceMemoryFigure({episode:4,image_url:'/api/learners/a/memory/4/image',width:200,height:100,evidence:[{handle:3,box:[40,10,60,20],similarity:.9,support:2},{handle:4,box:[0,0,201,20],similarity:.8,support:2}]});`);
  const image = [...page.elements.values()].find((item) => item.id.startsWith('img-'));
  assert.equal(image.src, '/api/learners/a/memory/4/image');
  const boxes = [...page.elements.values()].filter((item) => item.className === 'recurrence-box');
  assert.equal(boxes.length, 1);
  assert.equal(boxes[0].style.left, '20%');
  assert.equal(boxes[0].style.top, '10%');
  assert.equal(boxes[0].style.width, '30%');
  assert.equal(boxes[0].style.height, '20%');
});

test('slow search retains ordinary methods and explains returned memories, time, and offset', () => {
  const page = workspace();
  page.evaluate(`renderRecurrence({query_card:'query',min_support:2,elapsed_ms:3200,ordinary:{status:'matched',matches:[]},pieces:{status:'matched',matches:[]},arrangements:{status:'no_matches',matches:[]},aligned_pieces:{status:'matched',matches:[{episode:7,score:.4,width:80,height:80,sampling_offset:[2,-4],image_url:'/api/learners/a/memory/7/image'}]},alignment:{query:{phases:64},timing:{total_seconds:2.5}}});`);
  const displayed = text(page.element('results'));
  assert.match(displayed, /Ordinary visual association/);
  assert.match(displayed, /Acquired pieces · alignment search/);
  assert.match(displayed, /Acquired arrangements/);
  assert.match(displayed, /returns stored memories/);
  assert.match(displayed, /x -4, y 2 pixels/);
  assert.match(displayed, /not a recovered object movement/);
  assert.match(displayed, /wrong layout can win/);
  assert.match(displayed, /Associate A includes those lessons/);
  assert.match(displayed, /search itself took 2.50 s/);
  assert.equal(page.element('result-timing').textContent, '3.20 s');
});

test('slow request keeps earlier results visible and stops elapsed updates on completion', async () => {
  const timers = new Map(); let nextTimer = 0;
  const page = workspace({
    setTimeout: (callback) => { timers.set(++nextTimer, callback); return nextTimer; },
    clearTimeout: (id) => timers.delete(id),
  });
  const pending = page.evaluate(`
    state.selected = 'learner'; state.a = 'query';
    $('recurrence-support').value = '2';
    $('results').append(node('p', 'Earlier ordinary answer'));
    globalThis.request = null;
    api = (url, body) => { request = {url,body}; return new Promise(resolve => {globalThis.finishQuery = resolve;}); };
    refresh = async () => {};
    searchRecurrenceAlignments();
  `);
  assert.match(text(page.element('results')), /Earlier ordinary answer/);
  assert.match(page.element('recurrence-progress').textContent, /Searching 64 sampling alignments/);
  assert.equal(timers.size, 1);
  assert.equal(page.evaluate('request.url'), '/api/learners/learner/recurrence/alignment');
  assert.deepEqual(JSON.parse(page.evaluate('JSON.stringify(request.body)')), {card_id:'query',min_support:2,top_k:3});
  page.evaluate(`finishQuery({query_card:'query',min_support:2,elapsed_ms:1230,ordinary:{matches:[]},pieces:{matches:[]},arrangements:{matches:[]},aligned_pieces:{matches:[]},alignment:{query:{phases:64},timing:{total_seconds:1}}});`);
  await pending;
  assert.equal(timers.size, 0);
  assert.match(page.element('recurrence-progress').textContent, /completed in 1.23 s/);
  assert.match(text(page.element('results')), /Acquired pieces · alignment search/);
});

test('slow request failure leaves the earlier result visible and clears its timer', async () => {
  const timers = new Map();
  const page = workspace({
    setTimeout: (callback) => { timers.set(1, callback); return 1; },
    clearTimeout: (id) => timers.delete(id),
  });
  page.evaluate(`state.selected='learner';state.a='query';$('recurrence-support').value='2';$('results').append(node('p','Earlier ordinary answer'));api=async()=>{throw new Error('Execution failed');};`);
  await assert.rejects(page.evaluate('searchRecurrenceAlignments()'), /Execution failed/);
  assert.equal(timers.size, 0);
  assert.match(text(page.element('results')), /Earlier ordinary answer/);
  assert.match(page.element('recurrence-progress').textContent, /failed or its result could not be received/);
});
