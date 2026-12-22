const $ = (id) => document.getElementById(id);
const AVERAGE = "_average";
const state = { frames: [], film: [] };

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function picture(frame, name) {
  return frame.rendered.includes(name)
    ? `<img alt="${esc(name)}" src="/api/render/${frame.age}/${encodeURIComponent(name)}">`
    : '<div class="blank"></div>';
}

function filmstrip() {
  const head = state.frames.map((f) => `<th>${f.age}</th>`).join("");
  const rows = [AVERAGE, ...state.film].map((u) => {
    const label = u === AVERAGE ? "(average scene)" : u;
    return `<tr><th class="u" data-unit="${esc(u)}">${esc(label)}</th>` +
      state.frames.map((f) => `<td>${picture(f, u)}</td>`).join("") + "</tr>";
  }).join("");
  $("film").innerHTML = `<table class="film"><tr><th></th>${head}</tr>${rows}</table>` +
    '<div class="muted">Columns show Cliste\'s age in moments at each sleep. A blank means the unit was not pictured at that sleep.</div>';
}

function stats(f) {
  const t = f.totals;
  const fi = f.fidelity || {};
  const items = [
    ["appearances", t.appearances], ["per sensor (median)", t.appearances_per_sensor_median],
    ["settledness", t.settledness], ["units known", t.units_known],
    ["units established", t.units_established], ["groupings", t.groupings],
    ["units read back", fi.units_read_back], ["descriptions read back", fi.descriptions_read_back],
    ["reading disagreement", fi.reading_disagreement], ["decode error", fi.decode_mae],
  ];
  $("stats").innerHTML = items.map(([k, v]) =>
    `<div class="card stat"><b>${v ?? "–"}</b><span class="muted">${k}</span></div>`).join("");
}

async function diffFor(i) {
  if (i === 0) {
    $("diff").innerHTML = '<div class="muted">Cliste\'s first recorded sleep</div>';
    return;
  }
  let d;
  try {
    d = await getJSON(`/api/diff/${state.frames[i].age}`);
  } catch {
    $("diff").innerHTML = '<div class="muted">no diff recorded</div>';
    return;
  }
  const line = (s) => `<div class="ev">${s}</div>`;
  const words = (list) => esc(list.join(" "));
  let h = line(`units born: ${words(d.units_born.slice(0, 40))}${d.units_born.length > 40 ? " …" : ""}`);
  h += line(`newly established: ${words(d.units_newly_established.slice(0, 40))}`);
  h += line(`beliefs turned (median cos to previous ${d.belief_turned_median_cos}); most: ` +
    esc(d.belief_turned_most.map(([u, c]) => `${u} ${c}`).join(", ")));
  h += line(`sharpened most (z before → after): ` +
    esc(d.sharpened_most.map(([u, a, b]) => `${u} ${a}→${b}`).join(", ")));
  h += line(`links gained ${d.links_gained}, lost ${d.links_lost}`);
  for (const e of d.group_events) {
    if (e.event === "continued") {
      h += line(`continued: ${words(e.members)}${e.joined.length ? " +" + words(e.joined) : ""}` +
        `${e.left.length ? " −" + words(e.left) : ""}`);
    } else if (e.event === "split") {
      h += line(`split: ${words(e.was)} → ${e.into.map(words).join(" | ")}`);
    } else if (e.event === "merged") {
      h += line(`merged: ${e.from.map(words).join(" | ")} → ${words(e.into)}`);
    } else if (e.event === "born") {
      h += line(`born: ${words(e.members)}`);
    } else {
      h += line(`dissolved: ${words(e.was)}`);
    }
  }
  $("diff").innerHTML = h;
}

function tiles(f) {
  const units = Object.entries(f.units).sort((a, b) => b[1].z - a[1].z).slice(0, 48);
  $("tiles").innerHTML = units.map(([u, v]) =>
    `<div class="tile" data-unit="${esc(u)}">${picture(f, u)}${esc(u)}<br>` +
    `<span class="muted">z ${v.z} · ${v.evidence}</span></div>`).join("");
}

function groups(f) {
  $("groups").innerHTML = f.groups.map((g) =>
    `<div class="card" style="margin:4px 0">${g.map((u) =>
      `<span class="tile" data-unit="${esc(u)}">${picture(f, u)}${esc(u)}</span>`).join("")}</div>`)
    .join("") || '<div class="muted">none yet</div>';
}

function unit(u) {
  const rows = state.frames.map((f) => {
    const v = f.units[u];
    const g = f.groups.find((grp) => grp.includes(u));
    return `<tr><td>${f.age}</td><td>${picture(f, u)}</td><td>${v ? v.evidence : "–"}</td>` +
      `<td>${v ? v.z : "–"}</td><td class="ev">${g ? esc(g.join(" ")) : ""}</td></tr>`;
  }).join("");
  $("unit").innerHTML = `<b>${esc(u)}</b><table class="film"><tr><th>age</th><th>belief</th>` +
    `<th>evidence</th><th>z</th><th>grouped with</th></tr>${rows}</table>`;
}

function concepts() {
  const words = Object.keys(state.frames[state.frames.length - 1].concepts || {});
  if (!words.length) { $("concepts").innerHTML = '<div class="muted">none recorded</div>'; return; }
  const head = "<tr><th>word</th><th>age</th><th>first</th><th>second</th><th>z</th><th>z first</th><th>seen</th><th>read</th></tr>";
  const rows = words.map((w) => state.frames.map((f) => {
    const c = (f.concepts || {})[w];
    if (!c) return "";
    return `<tr><th class="u">${esc(w)}</th><td>${f.age}</td><td>${c.evidence_first}</td><td>${c.evidence_second}</td>` +
      `<td>${c.z}</td><td>${c.z_first}</td><td>${c.gains.seen.toFixed(2)}</td><td>${c.gains.read.toFixed(2)}</td></tr>`;
  }).join("")).join("");
  $("concepts").innerHTML = `<table class="film">${head}${rows}</table>`;
}

async function replayFor(i) {
  let e;
  try {
    e = await getJSON(`/api/sleep/${state.frames[i].age}`);
  } catch {
    $("replay").textContent = "no sleep record";
    return;
  }
  const r = e.replay || {};
  let h = `mode ${esc(r.mode)}; budget ${r.budget}; recent ${r.recent}; fidelity ${r.replay_fidelity} ` +
    `(content-only ${r.replay_content_only}, chance ${r.replay_chance}); stretches ${r.stretches} ` +
    `(called ${r.called}, random ${r.random})`;
  for (const c of (r.called_records || []).slice(0, 20)) {
    h += `<div>${esc(c.by_source)} → ${esc(c.source)} (surprise ${c.surprise}, uncertainty ${c.uncertainty})</div>`;
  }
  $("replay").innerHTML = h;
}

async function show(i) {
  const f = state.frames[i];
  $("when").textContent = `after ${f.age} moments`;
  stats(f);
  tiles(f);
  groups(f);
  await diffFor(i);
  await replayFor(i);
}

async function main() {
  try {
    const info = await getJSON("/api/history");
    if (!info.ages.length) {
      $("status").textContent = "No sleeps recorded yet: run cliste live or cliste watch.";
      return;
    }
    state.frames = await Promise.all(info.ages.map((a) => getJSON(`/api/keyframe/${a}`)));
    const last = state.frames[state.frames.length - 1];
    state.film = Object.entries(last.units).sort((a, b) => b[1].z - a[1].z).slice(0, 30).map(([u]) => u);
    for (const u of ["a", "the"]) if (!state.film.includes(u)) state.film.push(u);
    filmstrip();
    concepts();
    const r = $("t");
    r.max = String(state.frames.length - 1);
    r.value = r.max;
    r.oninput = () => show(Number(r.value));
    await show(state.frames.length - 1);
    $("status").textContent = `${info.ages.length} sleeps recorded`;
  } catch (err) {
    $("status").textContent = `Error: ${err.message}`;
  }
}

document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-unit]");
  if (el && el.dataset.unit !== AVERAGE) unit(el.dataset.unit);
});
$("add").addEventListener("change", (e) => {
  const u = e.target.value.toLowerCase().replace(/[^a-z]/g, "");
  if (u && !state.film.includes(u)) {
    state.film.push(u);
    filmstrip();
  }
  e.target.value = "";
});
main();
