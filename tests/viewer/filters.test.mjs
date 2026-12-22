import test from "node:test";
import assert from "node:assert/strict";

import {
  evidenceFloor,
  evidenceRange,
  gridOf,
  seededRng,
  rankGroups,
  sensorsInRect,
  supportRange,
  visible,
} from "../../src/cliste/viewer/static/filters.js";

const node = (i, row, col, evidence, grid = 4) => ({ i, sensor: row * grid + col, row, col, evidence });

// Five linked appearances and one lonely one, on a 4 x 4 eye.
const graph = {
  format: 2,
  min_support: 3,
  grid: 4,
  nodes: [node(0, 0, 0, 10), node(1, 0, 1, 50), node(2, 0, 2, 5), node(3, 1, 1, 100),
          node(4, 1, 2, 100), node(5, 2, 2, 2)],
  edges: [[0, 1, 5, 10], [0, 2, 9, 3], [1, 3, 2, 4], [2, 3, 50, 1], [3, 4, 3, 8]],
};
const settings = (over = {}) => ({
  minSupport: 1, minEvidence: 0, sensors: null, group: null, groupOf: new Map(), focus: null,
  hideUnlinked: false, ...over,
});
const sorted = (set) => [...set].sort();

test("no filter shows everything", () => {
  const v = visible(graph, settings());
  assert.deepEqual(sorted(v.nodes), ["0", "1", "2", "3", "4", "5"]);
  assert.deepEqual(sorted(v.edges), ["0", "1", "2", "3", "4"]);
});

test("the support floor drops weakly supported links but no node", () => {
  const v = visible(graph, settings({ minSupport: 3 }));
  assert.deepEqual(sorted(v.edges), ["0", "1", "2", "4"]);  // the link with 1 shared moment is gone
  assert.equal(v.nodes.size, 6);
  assert.deepEqual(sorted(visible(graph, settings({ minSupport: 5 })).edges), ["0", "4"]);
});

test("the evidence floor drops light appearances and the links that ended there", () => {
  const v = visible(graph, settings({ minEvidence: 20 }));
  assert.deepEqual(sorted(v.nodes), ["1", "3", "4"]);
  assert.deepEqual(sorted(v.edges), ["2", "4"]);
});

test("region selection keeps the chosen sensors only; null keeps the whole eye", () => {
  const v = visible(graph, settings({ sensors: new Set([5, 6]) }));  // row 1, columns 1 and 2
  assert.deepEqual(sorted(v.nodes), ["3", "4"]);
  assert.deepEqual(sorted(v.edges), ["4"]);
  assert.equal(visible(graph, settings({ sensors: new Set() })).nodes.size, 0);
});

test("group selection keeps one group and the links inside it", () => {
  const groupOf = new Map([["0", 0], ["1", 0], ["2", 0], ["3", 1], ["4", 1]]);
  const v = visible(graph, settings({ group: 1, groupOf }));
  assert.deepEqual(sorted(v.nodes), ["3", "4"]);
  assert.deepEqual(sorted(v.edges), ["4"]);
  const zero = visible(graph, settings({ group: 0, groupOf }));
  assert.deepEqual(sorted(zero.edges), ["0", "1"]);
});

test("focus keeps the node and its neighbours through passing edges only", () => {
  const v = visible(graph, settings({ minSupport: 3, focus: "3" }));
  assert.deepEqual(sorted(v.nodes), ["1", "3", "4"]);  // node 2 is linked to 3 by a weak link
  assert.deepEqual(sorted(v.edges), ["2", "4"]);
  const all = visible(graph, settings({ focus: "3" }));
  assert.deepEqual(sorted(all.nodes), ["1", "2", "3", "4"]);
  assert.deepEqual(sorted(all.edges), ["2", "3", "4"]);  // no link among the neighbours
});

test("focus respects the node filters of its neighbours", () => {
  const v = visible(graph, settings({ focus: "3", minEvidence: 60 }));
  assert.deepEqual(sorted(v.nodes), ["3", "4"]);  // node 1 (evidence 50) is filtered out
  assert.deepEqual(sorted(v.edges), ["4"]);
});

test("hide unlinked drops nodes without a passing link, and is applied last", () => {
  assert.deepEqual(sorted(visible(graph, settings({ hideUnlinked: true })).nodes),
                   ["0", "1", "2", "3", "4"]);
  const strict = visible(graph, settings({ minSupport: 9, hideUnlinked: true }));
  assert.deepEqual(sorted(strict.nodes), ["0", "1"]);  // only the link with 10 shared moments
});

test("a focused node is never hidden", () => {
  const lonely = visible(graph, settings({ focus: "5", hideUnlinked: true }));
  assert.deepEqual(sorted(lonely.nodes), ["5"]);
  const filtered = visible(graph, settings({ focus: "5", minEvidence: 50, sensors: new Set([0]) }));
  assert.deepEqual(sorted(filtered.nodes), ["5"]);
});

test("an old graph without min_support and grid still works", () => {
  const old = {
    format: 2,
    nodes: [{ i: 0, sensor: 0, row: 0, col: 0, evidence: 4 }, { i: 1, sensor: 5, row: 1, col: 2, evidence: 9 }],
    edges: [[0, 1, 3, 2]],
  };
  assert.equal(gridOf(old), 3);
  assert.deepEqual(supportRange(old), { min: 1, max: 20, initial: 3 });
  assert.equal(visible(old, settings({ minSupport: 2 })).edges.size, 1);
  assert.equal(visible(old, settings({ minSupport: 3 })).edges.size, 0);
  const bare = { nodes: [{ i: 0, row: 1, col: 2, evidence: 4 }], edges: [] };  // not even a sensor
  assert.equal(visible(bare, settings({ sensors: new Set([5]) })).nodes.size, 1);  // 1 * 3 + 2
  assert.equal(visible(bare, settings({ sensors: new Set([6]) })).nodes.size, 0);
});

test("the support range starts at the graph min_support", () => {
  assert.deepEqual(supportRange(graph), { min: 3, max: 20, initial: 3 });
  assert.deepEqual(supportRange({ min_support: 5, nodes: [], edges: [] }), { min: 5, max: 20, initial: 5 });
  assert.equal(gridOf(graph), 4);
});

test("the evidence floor is log-scaled over the nodes range", () => {
  const range = evidenceRange(graph);
  assert.deepEqual(range, { min: 2, max: 100 });
  assert.equal(evidenceFloor(range, 0), 0);
  assert.ok(Math.abs(evidenceFloor(range, 1) - 100) < 1e-9);
  assert.ok(Math.abs(evidenceFloor(range, 0.5) - Math.sqrt(200)) < 1e-9);
  assert.equal(evidenceFloor({ min: 1, max: 1 }, 0.7), 0);
});

test("a dragged rectangle selects the sensors inside it, either corner first", () => {
  const a = sensorsInRect(4, { row: 1, col: 2 }, { row: 0, col: 1 });
  assert.deepEqual(sorted(a), [1, 2, 5, 6]);
  assert.deepEqual(sorted(sensorsInRect(4, { row: 3, col: 3 }, { row: 3, col: 3 })), [15]);
});

test("groups are ranked largest first and unlinked appearances belong to none", () => {
  const community = new Map([["a", 7], ["b", 7], ["c", 2], ["d", 2], ["e", 2], ["f", 9]]);
  const { groupOf, sizes } = rankGroups(community);
  assert.deepEqual(sizes, [3, 2]);
  assert.equal(groupOf.get("c"), 0);
  assert.equal(groupOf.get("a"), 1);
  assert.equal(groupOf.has("f"), false);
});

test("the seeded generator repeats itself and stays in [0, 1)", () => {
  const draw = (seed) => { const r = seededRng(seed); return Array.from({ length: 50 }, r); };
  assert.deepEqual(draw(1), draw(1));
  assert.notDeepEqual(draw(1), draw(2));
  assert.ok(draw(1).every((x) => x >= 0 && x < 1));
});
