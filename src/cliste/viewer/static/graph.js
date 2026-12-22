import Graph from "https://cdn.jsdelivr.net/npm/graphology@0.25.4/+esm";
import Sigma from "https://cdn.jsdelivr.net/npm/sigma@3.0.0/+esm";
import { EdgeRectangleProgram } from "https://cdn.jsdelivr.net/npm/sigma@3.0.0/rendering/+esm";
import forceAtlas2 from "https://cdn.jsdelivr.net/npm/graphology-layout-forceatlas2@0.10.1/+esm";
import louvain from "https://cdn.jsdelivr.net/npm/graphology-communities-louvain@2.0.1/+esm";
import { createNodeImageProgram } from "https://cdn.jsdelivr.net/npm/@sigma/node-image@3.0.0/+esm";
import {
  evidenceFloor, evidenceRange, gridOf, rankGroups, seededRng, sensorOf, sensorsInRect, supportRange, visible,
} from "/static/filters.js";

const PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
                 "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"];
const FOLLOW = "__latest__";
const RELAYOUT_DELAY = 300;  // ms of quiet before the layout is recomputed
const SLICE_MS = 40;  // a layout slice never holds the page longer than this
const $ = (id) => document.getElementById(id);
const els = {
  snapshot: $("snapshot"), support: $("support"), supportValue: $("support-value"),
  weight: $("weight"), weightValue: $("weight-value"), group: $("group"), swatch: $("group-swatch"),
  hideUnlinked: $("hide-unlinked"), status: $("status"), details: $("details"), tile: $("tile"),
  graph: $("graph"), region: $("region"), regionAll: $("region-all"), regionNote: $("region-note"),
};
let renderer = null;
let shown = null;
let view = null;  // everything about the graph on show: data, filters, groups, what is visible
let neutral = "#6b6b66";
let timer = null;

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`could not load ${url}`));
    img.src = url;
  });
}

function tile(img, index, columns, size) {
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  c.getContext("2d").drawImage(img, (index % columns) * size, Math.floor(index / columns) * size,
                               size, size, 0, 0, size, size);
  return c;
}

function withAlpha(color, alpha) {
  if (!color.startsWith("#") || color.length !== 7) return color;
  const n = parseInt(color.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha.toFixed(3)})`;
}

// The neutral link colour is the page muted text colour, so it contrasts in both themes.
function readTheme() {
  const muted = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim();
  if (muted) neutral = muted;
}

// Width and opacity follow support (shared moments), on a log scale up to the best supported link.
function edgeLook(edge) {
  const [a, b, , co] = view.data.edges[Number(edge)];
  const ga = view.groupOf.get(String(a));
  const inside = ga !== undefined && ga === view.groupOf.get(String(b));
  const t = view.maxCo > 1 ? Math.min(1, Math.log(co) / Math.log(view.maxCo)) : 1;
  const base = inside ? PALETTE[ga % PALETTE.length] : neutral;
  return { color: withAlpha(base, 0.3 + 0.7 * t), size: 0.5 + 2 * t };
}

async function refreshSnapshots() {
  const info = await getJSON("/api/snapshots");
  const selected = els.snapshot.value || FOLLOW;
  els.snapshot.innerHTML = "";
  els.snapshot.add(new Option(`latest (follow): ${info.latest ?? "none"}`, FOLLOW));
  for (const name of [...info.snapshots].reverse()) els.snapshot.add(new Option(name, name));
  const known = [...els.snapshot.options].some((o) => o.value === selected);
  els.snapshot.value = known ? selected : FOLLOW;
  return info.latest;
}

const chosen = (latest) => (els.snapshot.value === FOLLOW ? latest : els.snapshot.value);

function showTiles(...indexes) {
  els.tile.innerHTML = "";
  for (const i of indexes) els.tile.appendChild(tile(view.atlas, i, view.data.columns, view.data.tile));
}

function describeNode(node) {
  const attrs = view.graph.getNodeAttributes(node);
  els.details.innerHTML = `<p><b>Sensor</b> row ${attrs.row}, column ${attrs.col}<br>` +
                          `<b>Absorbed</b> about ${Math.round(attrs.evidence)} patches<br>` +
                          `<span class="note">Click to focus on it and its neighbours.</span></p>`;
  showTiles(Number(node));
}

function describeEdge(edge) {
  const [a, b, lift, co] = view.data.edges[Number(edge)];
  els.details.innerHTML = `<p><b>Link</b> seen together in ${co} sampled moments<br>` +
                          `<b>Lift</b> ${lift.toFixed(1)}× what chance alone would give</p>`;
  showTiles(a, b);
}

function clearDrawing() {
  job++;
  if (renderer) {
    renderer.kill();
    renderer = null;
  }
  clearTimeout(timer);
  view = null;
  els.details.innerHTML = "";
  els.tile.innerHTML = "";
  els.region.innerHTML = "";
  els.group.innerHTML = "";
}

function settings() {
  return {
    minSupport: view.minSupport, minEvidence: view.minEvidence, sensors: view.sensors,
    group: view.group, groupOf: view.groupOf, focus: view.focus,
    hideUnlinked: els.hideUnlinked.checked,
  };
}

function updateStatus() {
  const { data, current } = view;
  const focus = view.focus === null ? "" : `, focused on one appearance (Esc clears)`;
  els.status.textContent = `${shown}: showing ${current.nodes.size} of ${data.nodes.length} appearances, ` +
    `${current.edges.size} of ${data.edges.length} links, ${view.groupSizes.length} groups${focus}`;
}

// Cheap changes (focus, hide unlinked) and the first step of every other change.
function applyVisible() {
  view.current = visible(view.data, settings());
  if (renderer) renderer.refresh();
  updateStatus();
}

// Louvain groups over all appearances, on the links that pass the support filter. Groups are
// ranked largest first and, being seeded, come out the same for the same graph and support. A
// change of support renumbers them, so the group choice is cleared. Runs at once, not debounced.
function regroup() {
  const sub = new Graph({ type: "undirected" });
  for (const n of view.data.nodes) sub.addNode(String(n.i));
  view.data.edges.forEach(([a, b, , co]) => {
    if (co >= view.minSupport) sub.addEdge(String(a), String(b));
  });
  const community = new Map();
  if (sub.size > 0) {
    louvain.assign(sub, { rng: seededRng(1) });
    sub.forEachNode((id, attrs) => community.set(id, attrs.community));
  }
  const { groupOf, sizes } = rankGroups(community);
  view.groupOf = groupOf;
  view.groupSizes = sizes;
  view.group = null;
  els.group.innerHTML = "";
  els.group.add(new Option("all groups", ""));
  sizes.forEach((size, rank) => els.group.add(new Option(`group ${rank + 1} (${size} appearances)`, String(rank))));
  paintSwatch();
}

// The selected group colour, beside the dropdown (links inside a group are drawn in it).
function paintSwatch() {
  const g = view ? view.group : null;
  els.swatch.style.background = g === null ? "transparent" : PALETTE[g % PALETTE.length];
}

let job = 0;  // a newer layout, or any new change, cancels the one under way

// ForceAtlas2 on the visible subgraph (node filters, support and, when on, hide unlinked, so
// isolates are left out; not focus). Run in small time-boxed slices so the page stays responsive,
// then all positions are written in one batch. Resolves true when done, false when cancelled.
function layout(iterations) {
  const token = ++job;
  const v = visible(view.data, { ...settings(), focus: null });
  const sub = new Graph({ type: "undirected" });
  for (const id of v.nodes) {
    const { x, y } = view.graph.getNodeAttributes(id);
    sub.addNode(id, { x, y });
  }
  for (const edge of v.edges) {
    const [a, b] = view.data.edges[Number(edge)];
    sub.addEdge(String(a), String(b));
  }
  view.layoutIds = v.nodes;
  const options = sub.order > 1 ? forceAtlas2.inferSettings(sub) : null;
  let left = options ? iterations : 0;
  return new Promise((resolve) => {
    const slice = () => {
      if (token !== job || !view) return resolve(false);
      const until = performance.now() + SLICE_MS;
      while (left > 0 && performance.now() < until) {
        forceAtlas2.assign(sub, { iterations: 2, settings: options });
        left -= 2;
      }
      if (left > 0) return setTimeout(slice, 0);
      const moved = new Map();
      sub.forEachNode((id, { x, y }) => moved.set(id, { x, y }));
      view.graph.updateEachNodeAttributes((id, attrs) => {
        const at = moved.get(id);
        return at ? { ...attrs, x: at.x, y: at.y } : attrs;
      });
      return resolve(true);
    };
    slice();
  });
}

// Frame the camera on the nodes that were laid out (hidden ones would stretch the view).
function frame() {
  if (!renderer || !view) return;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const id of view.layoutIds) {
    const { x, y } = view.graph.getNodeAttributes(id);
    x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (x0 === Infinity) return;
  const pad = Math.max(x1 - x0, y1 - y0, 1) * 0.05;
  renderer.setCustomBBox({ x: [x0 - pad, x1 + pad], y: [y0 - pad, y1 + pad] });
  renderer.getCamera().setState({ x: 0.5, y: 0.5, ratio: 1, angle: 0 });  // no animation: one render
  renderer.refresh();
}

async function relayout(iterations = 100) {
  if (!view) return;
  if (await layout(iterations)) frame();
}

// A change of which appearances can be seen: show it now, re-layout once things settle.
function structural() {
  job++;
  applyVisible();
  clearTimeout(timer);
  timer = setTimeout(() => relayout(), RELAYOUT_DELAY);
}

function setFocus(node) {
  if (!view || view.focus === node) return;
  view.focus = node;
  applyVisible();
  if (node !== null) describeNode(node);
}

function paintRegion(preview) {
  const picked = preview ?? view?.sensors;
  els.region.querySelectorAll(".cell").forEach((cell) => {
    cell.classList.toggle("on", Boolean(picked && picked.has(Number(cell.dataset.sensor))));
  });
  const n = view?.sensors?.size ?? 0;
  els.regionNote.textContent = n === 0 ? "whole eye" : `${n} sensor${n === 1 ? "" : "s"} selected`;
}

function buildRegion() {
  const occupied = new Set(view.data.nodes.map((n) => sensorOf(n, view.grid)));
  els.region.innerHTML = "";
  els.region.style.setProperty("--grid", String(view.grid));
  for (let s = 0; s < view.grid * view.grid; s++) {
    const cell = document.createElement("div");
    cell.className = occupied.has(s) ? "cell has" : "cell";
    cell.dataset.sensor = String(s);
    els.region.appendChild(cell);
  }
  paintRegion(null);
}

function cellAt(event) {
  const el = document.elementFromPoint(event.clientX, event.clientY);
  if (!el || !els.region.contains(el) || el.dataset.sensor === undefined) return null;
  const s = Number(el.dataset.sensor);
  return { row: Math.floor(s / view.grid), col: s % view.grid };
}

// Click toggles a sensor; dragging selects the rectangle between the first and the last cell.
let drag = null;
els.region.addEventListener("pointerdown", (event) => {
  if (!view) return;
  const cell = cellAt(event);
  if (!cell) return;
  drag = { start: cell, last: cell };
  els.region.setPointerCapture(event.pointerId);
  event.preventDefault();
});
els.region.addEventListener("pointermove", (event) => {
  if (!drag) return;
  const cell = cellAt(event);
  if (!cell) return;
  drag.last = cell;
  const moved = cell.row !== drag.start.row || cell.col !== drag.start.col;
  paintRegion(moved ? sensorsInRect(view.grid, drag.start, cell) : null);
});
els.region.addEventListener("pointerup", (event) => {
  if (!drag) return;
  const { start } = drag;
  const cell = cellAt(event) ?? drag.last;
  drag = null;
  const picked = new Set(view.sensors ?? []);
  if (cell.row === start.row && cell.col === start.col) {
    const s = start.row * view.grid + start.col;
    if (!picked.delete(s)) picked.add(s);
    view.sensors = picked.size ? picked : null;
  } else {
    view.sensors = sensorsInRect(view.grid, start, cell);
  }
  paintRegion(null);
  structural();
});
els.region.addEventListener("pointercancel", () => {
  drag = null;
  if (view) paintRegion(null);
});
els.regionAll.addEventListener("click", () => {
  if (!view || view.sensors === null) return;
  view.sensors = null;
  paintRegion(null);
  structural();
});

function setupControls() {
  const { min, max, initial } = supportRange(view.data);
  els.support.min = String(min);
  els.support.max = String(max);
  els.support.value = String(initial);
  els.supportValue.textContent = String(initial);
  els.weight.value = "0";
  els.weightValue.textContent = "any";
  buildRegion();
}

async function show(name) {
  if (!name) {
    clearDrawing();
    els.status.textContent = "No snapshots yet: run cliste birth and cliste live.";
    return;
  }
  els.status.textContent = `Loading ${name}…`;
  const q = `?snapshot=${encodeURIComponent(name)}`;
  let data;
  try {
    data = await getJSON(`/api/graph${q}`);
  } catch (err) {
    clearDrawing();
    els.status.textContent = `${name} has no graph to show (${err.message}); ` +
                             "graphs are drawn at the end of a run and by cliste sleep and cliste graph.";
    shown = name;
    return;
  }
  const atlas = await loadImage(`/api/atlas${q}`);
  clearDrawing();
  const graph = new Graph({ type: "undirected" });
  for (const n of data.nodes) {
    graph.addNode(String(n.i), {
      x: Math.random(), y: Math.random(), size: 3 + 2 * Math.log1p(n.evidence),
      image: tile(atlas, n.i, data.columns, data.tile).toDataURL(),
      label: "", row: n.row, col: n.col, evidence: n.evidence,
    });
  }
  data.edges.forEach(([a, b, lift, co], index) => {
    graph.addEdgeWithKey(String(index), String(a), String(b), { lift, co });
  });
  shown = name;
  view = {
    data, atlas, graph, grid: gridOf(data), evidenceRange: evidenceRange(data),
    maxCo: data.edges.reduce((m, e) => Math.max(m, e[3]), 1),
    minSupport: supportRange(data).initial, minEvidence: 0, sensors: null, group: null,
    groupOf: new Map(), groupSizes: [], layoutIds: new Set(), focus: null, current: null,
  };
  setupControls();
  regroup();
  view.current = visible(data, settings());
  renderer = new Sigma(graph, els.graph, {
    defaultNodeType: "image",
    nodeProgramClasses: { image: createNodeImageProgram() },
    defaultEdgeType: "rectangle",  // the default line type ignores edge width
    edgeProgramClasses: { rectangle: EdgeRectangleProgram },
    enableEdgeEvents: true,
    labelRenderedSizeThreshold: Number.POSITIVE_INFINITY,
    nodeReducer: (node, attrs) => (view.current.nodes.has(node) ? attrs : { ...attrs, hidden: true }),
    edgeReducer: (edge, attrs) =>
      (view.current.edges.has(edge) ? { ...attrs, ...edgeLook(edge) } : { ...attrs, hidden: true }),
  });
  renderer.on("enterNode", ({ node }) => describeNode(node));
  renderer.on("enterEdge", ({ edge }) => describeEdge(edge));
  renderer.on("clickNode", ({ node }) => setFocus(node));
  renderer.on("clickStage", () => setFocus(null));
  updateStatus();
  relayout(200);
}

async function update() {
  try {
    const latest = await refreshSnapshots();
    const want = chosen(latest);
    if (want !== shown) await show(want);
  } catch (err) {
    els.status.textContent = `Error: ${err.message}`;
  }
}

els.support.addEventListener("input", () => {
  if (!view) return;
  view.minSupport = Number(els.support.value);
  regroup();  // groups for the new links, at once (only the layout waits)
  els.supportValue.textContent = els.support.value;
  structural();
});
els.weight.addEventListener("input", () => {
  if (!view) return;
  view.minEvidence = evidenceFloor(view.evidenceRange, Number(els.weight.value) / 100);
  els.weightValue.textContent = view.minEvidence === 0 ? "any" : String(Math.round(view.minEvidence));
  structural();
});
els.group.addEventListener("change", () => {
  if (!view) return;
  view.group = els.group.value === "" ? null : Number(els.group.value);
  paintSwatch();
  structural();
});
els.hideUnlinked.addEventListener("change", () => {
  if (!view) return;
  if (els.hideUnlinked.checked) applyVisible();
  else structural();  // isolates come back and need a place in the layout
});
els.snapshot.addEventListener("change", () => update());
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") setFocus(null);
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  readTheme();
  if (renderer) renderer.refresh();
});
readTheme();
update();
setInterval(update, 10000);
