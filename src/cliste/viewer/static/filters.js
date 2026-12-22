// Pure filter logic for the Graph page: no DOM, no sigma, no network. graph.js applies it.
//
// A graph is the JSON the viewer serves: nodes [{i, sensor, row, col, evidence}] and edges
// [[a, b, lift, co]], where co is the number of sampled moments both appearances share.
// Node ids are String(node.i); an edge id is String(its index in graph.edges).

export const MAX_SUPPORT = 20;
export const DEFAULT_SUPPORT = 3;

export const nodeId = (node) => String(node.i);

// Sensor index of a node (old graphs carry it too, but fall back to row and column).
export function sensorOf(node, grid) {
  return node.sensor ?? node.row * grid + node.col;
}

// The sensor grid size: the graph own grid, or for old graphs max(row, col) + 1.
export function gridOf(graph) {
  if (graph.grid) return graph.grid;
  return graph.nodes.reduce((m, n) => Math.max(m, n.row, n.col), -1) + 1;
}

// The link-support slider: from the graph min_support (1 for old graphs) up to MAX_SUPPORT.
export function supportRange(graph) {
  const min = graph.min_support ?? 1;
  return { min, max: Math.max(min, MAX_SUPPORT), initial: Math.max(DEFAULT_SUPPORT, min) };
}

// The evidence range of the nodes, for the log-scale weight slider.
export function evidenceRange(graph) {
  const values = graph.nodes.map((n) => n.evidence);
  if (values.length === 0) return { min: 1, max: 1 };
  return { min: Math.max(1, Math.min(...values)), max: Math.max(1, ...values) };
}

// Evidence floor at position t in [0, 1] on a log scale over the range (t = 0 passes everyone).
export function evidenceFloor(range, t) {
  if (t <= 0 || range.max <= range.min) return 0;
  return range.min * Math.pow(range.max / range.min, Math.min(1, t));
}

// Sensor indexes inside the rectangle spanned by two cells (row, col), either corner first.
export function sensorsInRect(grid, a, b) {
  const out = new Set();
  for (let r = Math.min(a.row, b.row); r <= Math.max(a.row, b.row); r++) {
    for (let c = Math.min(a.col, b.col); c <= Math.max(a.col, b.col); c++) out.add(r * grid + c);
  }
  return out;
}

// A small seeded PRNG (mulberry32) returning floats in [0, 1): Louvain given this finds the
// same groups every time for the same graph.
export function seededRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Rank Louvain communities (Map nodeId -> community) by size, largest first. Only communities of
// at least two appearances count as groups; the rest are unlinked and belong to none.
// Returns { groupOf: Map nodeId -> rank, sizes: number[] } with rank 0 the largest.
export function rankGroups(communityOf) {
  const members = new Map();
  for (const [id, community] of communityOf) {
    if (!members.has(community)) members.set(community, []);
    members.get(community).push(id);
  }
  const ranked = [...members.values()].filter((m) => m.length >= 2).sort((a, b) => b.length - a.length);
  const groupOf = new Map();
  ranked.forEach((ids, rank) => ids.forEach((id) => groupOf.set(id, rank)));
  return { groupOf, sizes: ranked.map((m) => m.length) };
}

// What to draw, as { nodes: Set<nodeId>, edges: Set<edgeId> }.
//
// settings: {
//   minSupport,        links need co >= minSupport
//   minEvidence,       appearances need evidence >= minEvidence
//   sensors,           Set of sensor indexes, or null for the whole eye
//   group, groupOf,    a group rank (or null) and the Map nodeId -> rank
//   focus,             a node id, or null
//   hideUnlinked,      drop nodes with no remaining link
// }
// Order: node filters (evidence, region, group); edges (support, both ends pass); focus (the
// node and its direct neighbours through passing edges); hide unlinked last. A focused node is
// never hidden, even when it fails a node filter.
export function visible(graph, settings) {
  const { minSupport, minEvidence, sensors, group, groupOf, focus, hideUnlinked } = settings;
  const grid = gridOf(graph);
  const nodes = new Set();
  for (const node of graph.nodes) {
    const id = nodeId(node);
    if (node.evidence < minEvidence) continue;
    if (sensors && !sensors.has(sensorOf(node, grid))) continue;
    if (group !== null && group !== undefined && groupOf.get(id) !== group) continue;
    nodes.add(id);
  }
  let edges = new Set();
  graph.edges.forEach(([a, b, , co], index) => {
    if (co >= minSupport && nodes.has(String(a)) && nodes.has(String(b))) edges.add(String(index));
  });
  let kept = nodes;
  if (focus !== null && focus !== undefined) {
    kept = new Set([focus]);
    const near = new Set();
    for (const edge of edges) {
      const [a, b] = graph.edges[Number(edge)];
      if (String(a) === focus) kept.add(String(b));
      else if (String(b) === focus) kept.add(String(a));
      else continue;
      near.add(edge);
    }
    edges = near;
  }
  if (hideUnlinked) {
    const linked = new Set();
    for (const edge of edges) {
      const [a, b] = graph.edges[Number(edge)];
      linked.add(String(a));
      linked.add(String(b));
    }
    kept = new Set([...kept].filter((id) => linked.has(id) || id === focus));
  }
  return { nodes: kept, edges };
}
