/* The page is an observer and controller. Written cards reach the learner as PNG pixels. */
const $ = (id) => document.getElementById(id);
const state = { learners: [], cards: [], learner: null, reader: null, selected: null, a: null, b: null, busy: false, textValid: false, firstRender: true };
const grounding = { reading: null, regions: null, image: null, selected: new Set() };
const fonts = { sans: 'Arial, sans-serif', serif: 'Georgia, serif', mono: 'monospace' };
const composer = { revision: 0, sourceId: null, source: null, annotation: null };
const imports = { jobs: [], capabilities: null, timer: null, polling: false, pending: new Set(), signature: '', needsRefresh: false };

function node(tag, text, className) {
  const value = document.createElement(tag);
  if (text !== undefined && text !== null) value.textContent = String(text);
  if (className) value.className = className;
  return value;
}
function cardById(id) { return state.cards.find((card) => card.id === id); }
function cardLabel(id) { return cardById(id)?.label || (id ? String(id) : 'Unknown card'); }
function cardUrl(card) { return card.url || `/api/cards/${encodeURIComponent(card.id)}/image`; }
function endpoint(action) { return `/api/learners/${encodeURIComponent(state.selected)}/${action}`; }
function number(value) { return value !== null && value !== undefined && Number.isFinite(Number(value)) ? Number(value).toFixed(4) : '—'; }
function bytes(value) {
  if (!Number.isFinite(Number(value))) return 'Not reported';
  if (value < 1024) return `${value} B`;
  const unit = Math.min(Math.floor(Math.log(value) / Math.log(1024)), 3);
  return `${(value / 1024 ** unit).toFixed(1)} ${['B', 'KiB', 'MiB', 'GiB'][unit]}`;
}
function count(value) { return Array.isArray(value) ? value.length : Number(value || 0); }
function activeLessons(value) { return Array.isArray(value) ? value.filter((lesson) => !lesson.revoked && lesson.active !== false).length : count(value); }
function image(url, alt, className) {
  const img = node('img', null, className);
  // Only application routes and our own PNG data URLs are accepted as media sources.
  if (typeof url === 'string' && (url.startsWith('/api/') || url.startsWith('data:image/png;base64,'))) img.src = url;
  img.alt = alt;
  img.loading = 'lazy';
  return img;
}
async function api(url, body) {
  const response = await fetch(url, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = result.detail || result.error || `Request failed (${response.status}).`;
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  return result;
}
function status(text, busy = false) { $('status').textContent = text; $('status').classList.toggle('busy', busy); }
function updateControls() {
  document.querySelectorAll('button,input,select,textarea').forEach((element) => { element.disabled = state.busy; });
  const active = !!state.selected;
  $('remember').disabled = state.busy || !active || !state.a;
  const scanSelected = $('lidar-file').files.length > 0;
  $('lidar-pair').disabled = state.busy || !active || !state.a || !scanSelected;
  $('lidar-query').disabled = state.busy || !active || !scanSelected;
  $('lidar-read').disabled = state.busy || !active || !state.a;
  $('associate').disabled = state.busy || !active || !state.a;
  $('recurrence-enable').disabled = state.busy || !active || !!state.learner?.recurrence?.enabled;
  $('recurrence-query').disabled = state.busy || !active || !state.a || !state.learner?.recurrence?.enabled;
  $('recurrence-alignment').disabled = state.busy || !active || !state.a || !state.learner?.recurrence?.enabled;
  $('recurrence-support').disabled = state.busy || !state.learner?.recurrence?.enabled;
  const readingCard = cardById(state.a);
  const readableGeometry = readingCard?.height === 64 && readingCard.width >= 64 && readingCard.width <= 1024;
  $('read').disabled = state.busy || !active || !state.reader?.available || !readableGeometry;
  $('read').title = !state.reader?.available ? 'No reader checkpoint is loaded.' : !readableGeometry ? 'Choose a single-line image 64 pixels high and 64–1024 pixels wide.' : 'Read the image through its visual vectors.';
  const groundedReading = grounding.reading?.card_id === state.a && !!grounding.reading?.reading_token;
  const canGround = active && state.reader?.available && readableGeometry && state.b;
  $('grounding-regions').disabled = state.busy || !state.b;
  $('grounding-query').disabled = state.busy || !canGround;
  $('grounding-confirm').disabled = state.busy || !groundedReading;
  for (const id of ['grounding-positive', 'grounding-negative']) $(''+id).disabled = state.busy || !canGround || !groundedReading || !$('grounding-confirm').checked || !grounding.selected.size || grounding.regions?.card_id !== state.b;
  $('compare').disabled = state.busy || !active || !state.a || !state.b;
  $('teach').disabled = state.busy || !active || !state.a || !state.b || state.a === state.b;
  $('swap-cards').disabled = state.busy || !state.a || !state.b;
  $('send-text').disabled = state.busy || !state.textValid;
  $('text-single-line').disabled = state.busy || $('text-background').value === 'image';
  $('start-import').disabled = state.busy || imports.pending.has('start');
  document.querySelectorAll('[data-import-action]').forEach((element) => {
    const job = imports.jobs.find((value) => value.id === element.dataset.jobId);
    element.disabled = imports.pending.has(element.dataset.jobId) || !job || (element.dataset.importAction === 'cancel' ? !importRunning(job) : state.busy || !state.selected || importRunning(job) || !uniqueImportedCount(job) || rememberedCount(job) >= uniqueImportedCount(job));
  });
  $('learner-tools').hidden = !active;
  document.querySelectorAll('[data-revoked=true]').forEach((element) => { element.disabled = true; });
  $('workspace').setAttribute('aria-busy', String(state.busy));
}
async function run(message, operation) {
  if (state.busy) return;
  state.busy = true;
  $('error').hidden = true;
  status(message, true);
  updateControls();
  try { await operation(); }
  catch (error) { $('error').textContent = error.message; $('error').hidden = false; status('The request could not be completed or confirmed. Refresh to check the saved state.'); }
  finally { state.busy = false; updateControls(); }
}
function renderLearners() {
  if (state.firstRender) { $('create-details').open = state.learners.length === 0; state.firstRender = false; }
  const list = $('learners'); const previousScroll = list.scrollTop; list.replaceChildren();
  if (!state.learners.length) list.append(node('p', 'No learners yet.', 'muted small'));
  for (const learner of state.learners) {
    const button = node('button', null, 'learner-button'); button.type = 'button';
    button.setAttribute('aria-pressed', String(learner.id === state.selected));
    button.append(node('span', learner.name), node('span', `${learner.variant} · ${count(learner.episodes)} memories · ${activeLessons(learner.lessons)} associations · ${learner.grounding_lessons || 0} distinction lessons`, 'muted small'));
    button.addEventListener('click', () => run('Opening learner…', async () => {
      state.selected = learner.id; await refresh(); clearResponse(); status(`Opened ${learner.name}.`);
    }));
    list.append(button);
  }
  list.scrollTop = previousScroll;
  const learner = state.learner;
  $('active-name').textContent = learner?.name || 'A place to begin an exchange';
  $('active-description').textContent = learner
    ? `${learner.variant === 'selective' ? 'Selective' : 'Broad'} activation of taught examples. Each response can be explored, questioned, and revised.`
    : 'Create a learner, offer an image, and explore what it brings to mind.';
  $('active-stats').replaceChildren();
  if (learner) {
    for (const [value, label] of [[count(learner.episodes), 'Memories'], [activeLessons(learner.lessons), 'Associations'], [learner.grounding_lessons || 0, 'Distinction lessons'], [learner.revision ?? 0, 'Revision']]) {
      const stat = node('div', value, 'stat'); stat.append(node('span', label)); $('active-stats').append(stat);
    }
  }
  const select = $('fork-state'); select.replaceChildren(new Option('Current state', ''));
  for (const checkpoint of learner?.checkpoints || []) select.add(new Option(checkpoint.name || checkpoint.id, checkpoint.id));
}
function selectCard(id, slot) {
  state[slot] = id;
  if (slot === 'a') {
    grounding.reading = null; $('grounding-confirm').checked = false;
    $('grounding-reading').textContent = 'Read A before teaching a distinction.';
  }
  if (slot === 'b') {
    grounding.regions = null; grounding.image = null; grounding.selected.clear();
    $('grounding-selection').replaceChildren(node('p', 'Choose regions in B to show what matters.', 'muted small'));
    $('grounding-selected').textContent = 'No regions selected.';
  }
  renderCards(); renderSelections(); updateControls();
  if (slot === 'a' && $('text-background').value === 'image') renderTextPreview();
}
function renderCards() {
  const tray = $('card-tray'); tray.replaceChildren();
  if (!state.cards.length) { tray.append(node('p', 'Uploaded images and written cards will appear here.', 'empty')); return; }
  for (const card of [...state.cards].reverse()) {
    const item = node('article', null, 'image-card');
    item.classList.toggle('selected-a', card.id === state.a); item.classList.toggle('selected-b', card.id === state.b);
    item.append(image(cardUrl(card), card.label), node('p', card.label, 'card-label'), node('p', `${card.width} × ${card.height}`, 'dimensions'));
    const selectors = node('div', null, 'card-selectors');
    for (const slot of ['a', 'b']) {
      const button = node('button', `Use as ${slot.toUpperCase()}`); button.type = 'button';
      button.setAttribute('aria-label', `Use ${card.label} as ${slot.toUpperCase()}`);
      button.setAttribute('aria-pressed', String(state[slot] === card.id));
      button.addEventListener('click', () => selectCard(card.id, slot)); selectors.append(button);
    }
    item.append(selectors); tray.append(item);
  }
}
function renderSelections() {
  for (const slot of ['a', 'b']) {
    const target = $(`selection-${slot}`); const card = cardById(state[slot]); target.replaceChildren();
    if (card) target.append(image(cardUrl(card), card.label));
    const details = node('div'); details.append(node('span', slot === 'a' ? 'A · query' : 'B · comparison / connection', 'selection-label'));
    details.append(node('p', card?.label || `Choose card ${slot.toUpperCase()} from the tray.`, card ? '' : 'muted'));
    if (card) details.append(node('p', `${card.width} × ${card.height} pixels`, 'muted small'));
    target.append(details);
  }
}
function readableRef(value) {
  if (typeof value === 'string') return cardLabel(value);
  if (typeof value === 'number') return `Memory ${value}`;
  if (value && typeof value === 'object') return value.card_id || value.card ? cardLabel(value.card_id || value.card) : `Memory ${value.episode ?? '?'}`;
  return 'Unspecified';
}
function renderHistory() {
  const target = $('lessons'); target.replaceChildren();
  const lessons = Array.isArray(state.learner?.lessons) ? state.learner.lessons : state.learner?.lesson_records || [];
  if (!lessons.length) target.append(node('p', 'No whole-image association lessons yet.', 'empty'));
  const list = node('div', null, 'lesson-list');
  for (const lesson of [...lessons].reverse()) {
    const id = lesson.id || lesson.lesson_id;
    const revoked = lesson.revoked || lesson.active === false;
    const item = node('div', null, `lesson${revoked ? ' revoked' : ''}`);
    const details = node('div');
    details.append(node('p', `${readableRef(lesson.source || lesson.source_ref || lesson.source_card)} → ${readableRef(lesson.target || lesson.target_ref || lesson.target_card)}`));
    details.append(node('p', revoked ? 'Revoked · no longer contributes to responses' : 'Provisional taught association', 'muted'));
    const button = node('button', revoked ? 'Revoked' : 'Revoke', 'text-button'); button.type = 'button'; button.dataset.revoked = String(!!revoked);
    button.addEventListener('click', () => run('Revoking lesson…', async () => { await api(endpoint('revoke'), { lesson_id: id }); await refresh(); status('Lesson revoked. Ask again to inspect the change.'); }));
    item.append(details, button); list.append(item);
  }
  target.append(list);
  const groundingLessons = state.learner?.grounding?.lessons || [];
  if (groundingLessons.length) {
    target.append(node('h3', 'Visual distinction lessons · experimental'));
    if (!state.learner.grounding.compatible) target.append(node('p', 'These lessons were made with a different reader checkpoint. Load that reader to query or revise them.', 'reading-warning'));
    for (const lesson of [...groundingLessons].reverse()) {
      const item = node('div', null, `lesson${lesson.active ? '' : ' revoked'}`);
      const details = node('div');
      details.append(node('p', `Read “${lesson.reading_text}” · ${lesson.positive ? 'examples' : 'nonexamples'} in ${cardLabel(lesson.target)}`));
      details.append(node('p', `${lesson.regions.length} selected region${lesson.regions.length === 1 ? '' : 's'} · ${lesson.active ? 'provisional visual distinction' : 'revoked'}`, 'muted'));
      const button = node('button', lesson.active ? 'Revoke' : 'Revoked', 'text-button'); button.type = 'button';
      button.dataset.revoked = String(!lesson.active || !state.learner.grounding.compatible);
      button.addEventListener('click', () => run('Revoking distinction lesson…', async () => { await api(endpoint('ground-revoke'), {lesson_id: lesson.lesson_id}); await refresh(); status('Distinction lesson revoked.'); }));
      item.append(details, button); target.append(item);
    }
  }
  const events = $('events'); events.replaceChildren();
  for (const event of [...(state.learner?.events || [])].reverse()) {
    const item = node('li'); const kind = event.kind || event.action || event.type || 'Event';
    item.append(node('strong', kind.replaceAll('_', ' ')));
    const data = event.payload || event.data || event;
    const taught = Array.isArray(data.lessons) ? data.lessons.map((lesson) => `${readableRef(lesson.source)} → ${readableRef(lesson.target)}`).join('; ') : null;
    const descriptions = [data.card_id && cardLabel(data.card_id), data.source && `${readableRef(data.source)} → ${readableRef(data.target)}`, taught, data.name].filter(Boolean);
    if (descriptions.length) item.append(document.createTextNode(` · ${descriptions.join(' · ')}`));
    const time = event.created || event.created_at || event.time || event.timestamp;
    if (time) { const stamp = node('div', time, 'small'); item.append(stamp); }
    events.append(item);
  }
  if (!events.childElementCount) events.append(node('li', 'No session events yet.'));
}
function renderModel(data) {
  const target = $('model-info'); target.replaceChildren();
  const model = typeof data.model === 'object' ? data.model : { codec: data.model };
  for (const [key, value] of Object.entries(model || {})) {
    const row = node('div', null, 'model-row'); row.append(node('strong', key.replaceAll('_', ' ')), node('span', typeof value === 'object' ? JSON.stringify(value) : value, 'model-value')); target.append(row);
  }
  $('storage-info').textContent = `Workspace storage: ${bytes(data.storage_bytes)}. Shared cards and identical stored state are counted once.`;
  const reader = data.reader;
  $('reader-status').textContent = reader?.available
    ? `Visual reading: ${reader.scope} ${reader.qualified ? 'Reader qualification recorded.' : 'Reader accuracy remains unqualified.'} Check the result against the image.`
    : 'Reading is unavailable until an experimental reader checkpoint is loaded. Other workspace operations remain available.';
  if (reader?.available) {
    const row = node('div', null, 'model-row'); row.append(node('strong', 'Reader checkpoint'), node('span', reader.checkpoint_sha256 || 'Unsaved candidate', 'model-value')); target.append(row);
  }
}
function renderRecurrenceStatus() {
  const recurrence = state.learner?.recurrence;
  $('recurrence-storage').textContent = '';
  if (!state.learner) { $('recurrence-status').textContent = 'Select a learner to inspect acquisition.'; return; }
  if (!recurrence?.enabled) { $('recurrence-status').textContent = 'Not enabled for this learner. Existing memories and teaching rules are preserved.'; return; }
  $('recurrence-status').textContent = `${recurrence.local_patterns} / ${recurrence.local_capacity} local pieces; ${recurrence.patterns} / ${recurrence.arrangement_capacity} arrangements. Occurrences recorded for ${recurrence.occurrence_episodes} of ${state.learner.episodes} memories; ${recurrence.older_memories} earlier memories have no occurrence history. ${recurrence.presentations} acquired encounters, ${recurrence.distinct_sources} distinct pixel sources, ${recurrence.repeated_presentations} repeated presentations.`;
  $('recurrence-storage').textContent = `Recurrence tensor payload: ${bytes(recurrence.added_storage_bytes)} of additional retained state. Shared local-bank payload: ${bytes(recurrence.local_bank_bytes)}. Full accounting is in Representation and storage.`;
}
async function refresh(preferredId) {
  const data = await api('/api/state'); state.learners = data.learners || []; state.cards = data.cards || [];
  state.reader = data.reader || null;
  if (preferredId) state.selected = preferredId;
  if (!state.learners.some((learner) => learner.id === state.selected)) state.selected = state.learners[0]?.id || null;
  state.learner = state.selected ? await api(`/api/learners/${encodeURIComponent(state.selected)}`) : null;
  if (state.a && !cardById(state.a)) state.a = null;
  if (state.b && !cardById(state.b)) state.b = null;
  renderLearners(); renderCards(); renderSelections(); renderHistory(); renderModel(data); renderRecurrenceStatus(); renderImports(); updateControls();
}
function clearResponse(message = 'Choose an image card and ask for an association, or compare a pair.') { $('results').replaceChildren(node('p', message, 'empty')); $('result-timing').textContent = ''; }
function showMessage(text) { $('results').replaceChildren(node('p', text, 'flash-note')); $('result-timing').textContent = ''; }
function timing(data) { $('result-timing').textContent = Number.isFinite(data.elapsed_ms) ? `${(data.elapsed_ms / 1000).toFixed(2)} s` : ''; }
function renderReading(data) {
  grounding.reading = data; $('grounding-confirm').checked = false;
  $('grounding-reading').textContent = `A was read as “${data.text || '(empty)'}”. Check this before teaching; typed annotations do not correct the reading.`;
  const target = $('results'); target.replaceChildren(); timing(data);
  target.append(node('p', `Reading of ${cardLabel(data.card_id || state.a)}, recovered from the predicted character sequence vector. This operation recognizes writing and does not execute instructions.`, 'result-note'));
  target.append(node('pre', data.text || '(No characters recovered.)', 'reading-answer'));
  if (!data.reader?.qualified) target.append(node('p', 'Reader accuracy remains unqualified. Check the answer against the image.', 'reading-warning'));
  if (!data.sequence_matches) target.append(node('p', `The output vector did not reproduce the classifier prediction: ${data.classifier_text || '(empty)'}`, 'reading-warning'));
  if (!data.ended) target.append(node('p', 'No end marker was recovered; this result may be incomplete.', 'reading-warning'));
  target.append(node('p', `Frame score ${number(data.confidence)}. This is a model score, not a calibrated probability that the writing is correct.`, 'result-note'));
  target.append(node('p', `Character sequence: ${bytes(data.sequence_bytes)}. Original visual appearance remains available in the image card. Reading does not add a memory or train this learner.`, 'muted small'));
}
function renderAssociations(data) {
  const target = $('results'); target.replaceChildren(); timing(data);
  target.append(node('p', `Associations for ${cardLabel(state.a)}. Visual score measures resemblance; the taught contribution comes from active lessons. Scores are not probabilities or judgments of meaning.`, 'result-note'));
  if (!data.matches?.length) { target.append(node('p', 'There are no memories to associate with yet. Remember a few cards or teach a connection.', 'empty')); return; }
  const grid = node('div', null, 'association-results');
  for (const [index, match] of data.matches.entries()) {
    const item = node('article', null, 'result-card'); const header = node('header');
    header.append(node('strong', `#${match.rank ?? index + 1} · Memory ${match.episode}`), node('span', match.baseline_rank ? `Visual-only rank #${match.baseline_rank}` : 'Visual-only rank unavailable', 'rank-move'));
    item.append(header, image(match.image_url || endpoint(`memory/${match.episode}/image`), `Reconstruction of memory ${match.episode}`));
    item.append(node('p', match.card_id ? cardLabel(match.card_id) : 'Remembered visual content', 'source-link'));
    const scores = node('dl', null, 'score-list');
    for (const [label, value, total] of [['Visual score', match.visual_score, false], ['Taught contribution', match.teaching_score, false], ['Combined score', match.score, true]]) {
      scores.append(node('dt', label, total ? 'total' : ''), node('dd', number(value), total ? 'total' : ''));
    }
    item.append(scores);
    if (match.card_id && cardById(match.card_id)) {
      const button = node('button', 'Use original as B', 'text-button'); button.type = 'button'; button.addEventListener('click', () => selectCard(match.card_id, 'b')); item.append(button);
    }
    grid.append(item);
  }
  target.append(grid);
  const activated = data.activated_lessons || [];
  if (activated.length) {
    const details = node('details', null, 'activated'); details.append(node('summary', `${activated.length} lesson${activated.length === 1 ? '' : 's'} contributed`));
    const list = node('ul');
    for (const lesson of activated) list.append(node('li', `${readableRef(lesson.source_ref)} → ${readableRef(lesson.target_ref)} · cue similarity ${number(lesson.similarity)}, activation ${number(lesson.activation)}`));
    details.append(list); target.append(details);
  } else target.append(node('p', 'No active lesson contributed to this response.', 'activated'));
}
function recurrenceMemoryFigure(match) {
  const figure = node('figure', null, 'recurrence-memory');
  const surface = node('div', null, 'recurrence-image');
  const img = image(match.image_url, `Decoded memory ${match.episode}`);
  img.loading = 'eager'; surface.append(img);
  // Evidence geometry is [x, y, width, height] in the decoded memory's pixels.
  const evidence = (match.evidence || []).slice(0, 8);
  for (const [index, occurrence] of evidence.entries()) {
    const box = occurrence.box;
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite) || !(match.width > 0 && match.height > 0)) continue;
    const [x, y, width, height] = box;
    if (x < 0 || y < 0 || width <= 0 || height <= 0 || x + width > match.width || y + height > match.height) continue;
    const outline = node('span', null, 'recurrence-box');
    outline.style.left = `${100 * x / match.width}%`; outline.style.top = `${100 * y / match.height}%`;
    outline.style.width = `${100 * width / match.width}%`; outline.style.height = `${100 * height / match.height}%`;
    outline.title = `Contribution ${index + 1}: prototype ${occurrence.handle}, query-to-prototype cosine ${number(occurrence.similarity)}, score contribution ${number(occurrence.weight)}, support ${occurrence.support} acquired encounters`;
    outline.setAttribute('aria-hidden', 'true'); surface.append(outline);
  }
  figure.append(surface, node('figcaption', evidence.length ? 'Decoded remembered image · up to 8 contributing occurrences outlined' : 'Decoded remembered image'));
  return figure;
}
function renderRecurrence(data) {
  const target = $('results'); target.replaceChildren(); timing(data);
  target.append(node('p', `${data.aligned_pieces ? 'Ordinary recall and a slower alternative' : 'Three ways to bring an image to mind'} from ${cardLabel(data.query_card)}. Each column ranks memories independently; its scores are not comparable with another column. Queries do not acquire patterns or change the learner.`, 'result-note'));
  target.append(node('p', `Acquired methods require support from ${data.min_support} acquired encounter${data.min_support === 1 ? '' : 's'}. A blank column means there was no qualifying match, not that the query has no meaning. Earlier memories without recorded occurrences are available only to ordinary association.`, 'result-note'));
  if (data.aligned_pieces) {
    const seconds = data.alignment?.timing?.total_seconds;
    target.append(node('p', `Slow search compares acquired pieces at ${data.alignment?.query?.phases ?? 64} sampling alignments and returns stored memories. It does not choose between its answer and ordinary recall or change the images. Familiar pieces in the wrong layout can win. Taught A → B connections are excluded from every column; Associate A includes those lessons.${Number.isFinite(seconds) ? ` The alignment search itself took ${seconds.toFixed(2)} s; total request time is shown above.` : ''}`, 'result-note'));
  }
  const methods = node('div', null, `recurrence-methods${data.aligned_pieces ? ' with-alignment' : ''}`);
  const choices = [
    ['ordinary', 'Ordinary visual association', 'Uses the maintained visual association operation. Taught connection bonuses are excluded for this comparison.'],
    ['pieces', 'Acquired pieces', 'Matches individual acquired local pieces through their remembered occurrences.'],
    ['arrangements', 'Acquired arrangements', 'Matches acquired pieces of spatial structure through their remembered occurrences.'],
  ];
  if (data.aligned_pieces) choices.push(['aligned_pieces', 'Acquired pieces · alignment search', 'An optional slower ranking using the same acquired pieces. It can recover missed matches and can also select the wrong memory.']);
  for (const [key, label, description] of choices) {
    const section = node('section', null, 'recurrence-method'); section.append(node('h3', label), node('p', description, 'muted small'));
    const result = data[key];
    if (!result?.matches?.length) section.append(node('p', `No qualifying memories (${(result?.status || 'unavailable').replaceAll('_', ' ')}).`, 'empty'));
    for (const [index, match] of (result?.matches || []).entries()) {
      const item = node('article', null, 'result-card');
      item.append(node('strong', `#${index + 1} · Memory ${match.episode}`), recurrenceMemoryFigure(match));
      item.append(node('p', cardLabel(match.card_id), 'source-link'), node('p', `Method score ${number(match.score)}`, 'small'));
      if (key === 'aligned_pieces' && Array.isArray(match.sampling_offset) && match.sampling_offset.length === 2) {
        const [y, x] = match.sampling_offset;
        item.append(node('p', `Selected sampling offset: x ${x}, y ${y} pixels. This describes where the encoder sampled the query; it is not a recovered object movement.`, 'muted small'));
      }
      if (match.evidence?.length) {
        const evidence = node('details'); evidence.append(node('summary', 'Why this memory appeared'));
        const list = node('ul');
        for (const entry of match.evidence.slice(0, 8)) list.append(node('li', `Prototype ${entry.handle}: query-to-prototype cosine ${number(entry.similarity)}, score contribution ${number(entry.weight)}, support in ${entry.support} acquired encounters. Image box: x ${entry.box[0]}, y ${entry.box[1]}, width ${entry.box[2]}, height ${entry.box[3]}.`));
        evidence.append(list); item.append(evidence);
      }
      section.append(item);
    }
    methods.append(section);
  }
  target.append(methods);
}
async function searchRecurrenceAlignments() {
  const started = Date.now();
  let timer;
  let result;
  const waiting = () => {
    $('recurrence-progress').textContent = `Searching 64 sampling alignments… ${Math.floor((Date.now() - started) / 1000)} s elapsed. Earlier results remain below while this request runs.`;
    timer = setTimeout(waiting, 1000);
  };
  waiting();
  try {
    result = await api(endpoint('recurrence/alignment'), { card_id: state.a, min_support: Number($('recurrence-support').value), top_k: 3 });
  } catch (error) {
    $('recurrence-progress').textContent = 'Alignment search failed or its result could not be received. Earlier results remain available; the query does not change learned state.';
    throw error;
  } finally { clearTimeout(timer); }
  renderRecurrence(result);
  $('recurrence-progress').textContent = `Search completed in ${(result.elapsed_ms / 1000).toFixed(2)} s. Ordinary recall and the searched alternative are both shown below.`;
  await refresh();
  status('Alignment search complete. Compare the recalled images; no answer was automatically selected and no learning occurred.');
}
async function loadCardImage(card) {
  const img = new Image(); img.src = cardUrl(card); await img.decode(); return img;
}
function regionCanvas(img, box, label) {
  const figure = node('figure'); figure.append(node('figcaption', label));
  const canvas = node('canvas'); const scale = Math.min(1, 400 / Math.max(img.width, img.height));
  canvas.width = Math.max(1, Math.round(img.width * scale)); canvas.height = Math.max(1, Math.round(img.height * scale));
  canvas.setAttribute('aria-label', `${label}, highlighted region ${box?.join(', ') || 'unavailable'}`);
  const ctx = canvas.getContext('2d'); ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  if (Array.isArray(box) && box.length === 4) {
    const [y, x, h, w] = box;
    ctx.fillStyle = 'rgba(13, 21, 25, .55)'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, x, y, w, h, x * scale, y * scale, w * scale, h * scale);
    ctx.strokeStyle = label === 'A' ? '#a4d8c7' : '#c8b9ed'; ctx.lineWidth = 2;
    ctx.strokeRect(x * scale + 1, y * scale + 1, Math.max(0, w * scale - 2), Math.max(0, h * scale - 2));
  }
  figure.append(canvas); return figure;
}
async function renderComparison(data) {
  const target = $('results'); target.replaceChildren(); timing(data);
  target.append(node('p', 'Regional visual correspondence between A and B. Highlighted boxes show which content was compared. A weak match is a visual distinction, not an identified object or semantic explanation.', 'result-note'));
  const left = cardById(data.left_card?.id || data.left_card || state.a); const right = cardById(data.right_card?.id || data.right_card || state.b);
  if (!left || !right) throw new Error('Comparison returned an unavailable image card.');
  const [a, b] = await Promise.all([loadCardImage(left), loadCardImage(right)]);
  for (const [label, pairs] of [['Closest visual correspondences', data.matches], ['Least-matched visual regions', data.differences]]) {
    const section = node('div', null, 'comparison-group'); section.append(node('h3', label));
    const grid = node('div', null, 'region-pairs');
    for (const pair of (pairs || []).slice(0, 6)) {
      const item = node('div', null, 'region-pair'); const canvases = node('div', null, 'region-canvases');
      canvases.append(regionCanvas(a, pair.left, 'A'), regionCanvas(b, pair.right, 'B'));
      item.append(canvases, node('p', `Regional cosine similarity ${number(pair.score)}`)); grid.append(item);
    }
    section.append(grid.childElementCount ? grid : node('p', 'No regional results were returned.', 'empty')); target.append(section);
  }
}
function drawGroundingSelection() {
  const canvas = $('grounding-canvas');
  if (!canvas || !grounding.image || !grounding.regions) return;
  const {width, regions} = grounding.regions;
  const scale = canvas.width / width; const ctx = canvas.getContext('2d');
  ctx.drawImage(grounding.image, 0, 0, canvas.width, canvas.height);
  for (const region of regions) {
    const [y, x, h, w] = region.box; const selected = grounding.selected.has(region.index);
    ctx.strokeStyle = selected ? '#a4d8c7' : 'rgba(20,30,35,.35)'; ctx.lineWidth = selected ? 3 : 1;
    if (selected) { ctx.fillStyle = 'rgba(100,220,170,.3)'; ctx.fillRect(x * scale, y * scale, w * scale, h * scale); }
    ctx.strokeRect(x * scale + 1, y * scale + 1, w * scale - 2, h * scale - 2);
  }
  $('grounding-selected').textContent = `${grounding.selected.size} region${grounding.selected.size === 1 ? '' : 's'} selected. Click again to remove; overlap is resolved to the closest region center. Up to 64 regions per lesson.`;
  for (const option of $('grounding-region-list').options) option.selected = grounding.selected.has(Number(option.value));
  updateControls();
}
async function prepareGroundingRegions() {
  const card = cardById(state.b); if (!card) return;
  const [metadata, img] = await Promise.all([api(`/api/cards/${card.id}/regions`), loadCardImage(card)]);
  grounding.regions = metadata; grounding.image = img; grounding.selected.clear();
  const target = $('grounding-selection'); target.replaceChildren();
  const canvas = node('canvas'); canvas.id = 'grounding-canvas';
  const scale = Math.min(1, 900 / Math.max(metadata.width, metadata.height));
  canvas.width = Math.round(metadata.width * scale); canvas.height = Math.round(metadata.height * scale);
  canvas.setAttribute('aria-label', 'Click regions of B that illustrate the visual distinction. A keyboard region selector follows.');
  canvas.addEventListener('click', (event) => {
    if (state.busy) return;
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) * metadata.width / rect.width;
    const y = (event.clientY - rect.top) * metadata.height / rect.height;
    const candidates = metadata.regions.filter((r) => y >= r.box[0] && x >= r.box[1] && y < r.box[0] + r.box[2] && x < r.box[1] + r.box[3]);
    candidates.sort((a, b) => (x-a.box[1]-a.box[3]/2)**2 + (y-a.box[0]-a.box[2]/2)**2 - ((x-b.box[1]-b.box[3]/2)**2 + (y-b.box[0]-b.box[2]/2)**2));
    const index = candidates[0]?.index; if (index === undefined) return;
    if (grounding.selected.has(index)) grounding.selected.delete(index);
    else if (grounding.selected.size < 64) grounding.selected.add(index);
    drawGroundingSelection();
  });
  target.append(canvas);
  const label = node('label', 'Selected regions (keyboard alternative; hold Ctrl/Command for multiple)'); label.htmlFor = 'grounding-region-list';
  const select = node('select'); select.id = 'grounding-region-list'; select.multiple = true; select.size = Math.min(5, metadata.regions.length);
  for (const region of metadata.regions) { const [y,x,h,w] = region.box; select.add(new Option(`Region ${region.index + 1}: x ${x}, y ${y}, ${w} × ${h} pixels`, region.index)); }
  select.addEventListener('change', () => { grounding.selected = new Set([...select.selectedOptions].slice(0, 64).map((option) => Number(option.value))); drawGroundingSelection(); });
  target.append(label, select); drawGroundingSelection();
}
async function renderGrounding(data) {
  const target = $('results'); target.replaceChildren(); timing(data);
  target.append(node('p', `A was read as “${data.reading?.text || '(empty)'}”. These experimental scores measure a taught visual distinction, not general understanding.`, 'result-note'));
  const descriptions = {
    empty: 'No visual distinction has been taught to this learner yet.',
    unknown_word: 'No taught word form matched this reading. Check the reading or teach examples for this word.',
    no_signal_word: 'The word form carried no usable signal.',
    needs_contrast: 'This word needs both examples and nonexamples before it can make a visual distinction.',
  };
  if (data.status !== 'resolved') { target.append(node('p', descriptions[data.status] || `No usable response: ${data.status}`, 'reading-warning')); return; }
  const card = cardById(data.target);
  const [metadata, img] = await Promise.all([api(`/api/cards/${card.id}/regions`), loadCardImage(card)]);
  target.append(node('p', 'Higher scores favor the examples you marked; lower scores favor your nonexamples. Zero is the fitted dividing point, not a calibrated probability or a guarantee that the concept is present.', 'result-note'));
  const canvas = node('canvas', null, 'grounding-scores'); const scale = Math.min(1, 900 / Math.max(metadata.width, metadata.height));
  canvas.width = Math.round(metadata.width * scale); canvas.height = Math.round(metadata.height * scale);
  canvas.setAttribute('aria-label', 'B with positive-scoring regions in green and negative-scoring regions in amber');
  const ctx = canvas.getContext('2d'); ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  const noSignal = new Set(data.no_signal_regions || []);
  for (const region of metadata.regions) {
    const score = data.scores[region.index]; if (!Number.isFinite(score) || noSignal.has(region.index)) continue;
    const [y,x,h,w] = region.box; ctx.fillStyle = score >= 0 ? 'rgba(80,210,155,.22)' : 'rgba(235,155,70,.22)';
    ctx.fillRect(x*scale,y*scale,w*scale,h*scale);
    ctx.strokeStyle = score >= 0 ? '#77d5aa' : '#e7ae6e'; ctx.lineWidth = 1; ctx.strokeRect(x*scale,y*scale,w*scale,h*scale);
  }
  target.append(canvas, node('p', 'Green: favors examples. Amber: favors nonexamples. Ranked regions and supporting lesson images follow.', 'muted small'));
  if (noSignal.size) target.append(node('p', `${noSignal.size} regions had no usable visual signal and are left uncolored.`, 'reading-warning'));
  const ranked = metadata.regions.filter((r) => Number.isFinite(data.scores[r.index]) && !noSignal.has(r.index)).sort((a,b) => data.scores[b.index] - data.scores[a.index]);
  const grid = node('div', null, 'region-pairs');
  for (const region of ranked.slice(0,6)) {
    const item = node('div', null, 'region-pair'); item.append(regionCanvas(img, region.box, `B · region ${region.index + 1}`), node('p', `Distinction score ${number(data.scores[region.index])}`));
    for (const [label, support] of [['Closest taught example', data.positive_support?.[region.index]], ['Closest taught nonexample', data.negative_support?.[region.index]]]) {
      if (!support?.source_ref) continue;
      let ref; try { ref = JSON.parse(support.source_ref); } catch { continue; }
      const source = cardById(ref.card_id); if (!source) continue;
      item.append(regionCanvas(await loadCardImage(source), ref.box, `${label}: ${source.label}`));
      item.append(node('p', `Visual similarity ${number(support.similarity)}`, 'muted small'));
    }
    grid.append(item);
  }
  target.append(grid);
}
function wrapLine(ctx, paragraph, width) {
  if (!paragraph) return [''];
  const lines = []; let line = '';
  for (const character of Array.from(paragraph)) {
    if (line && ctx.measureText(line + character).width > width) {
      const space = line.lastIndexOf(' ');
      if (space > 0 && character !== ' ') { lines.push(line.slice(0, space)); line = line.slice(space + 1) + character; }
      else { lines.push(line); line = character; }
    } else line += character;
  }
  lines.push(line); return lines;
}
function importRunning(job) {
  return !['completed', 'complete', 'failed', 'cancelled', 'canceled', 'interrupted'].includes(job.status);
}
function importedCount(job) { return count(job.imported ?? job.cards); }
function uniqueImportedCount(job) {
  if (Number.isInteger(job.unique_cards) && job.unique_cards >= 0) return job.unique_cards;
  if (Array.isArray(job.cards)) {
    const ids = job.cards.map((card) => typeof card === 'string' ? card : card.id).filter(Boolean);
    if (ids.length === job.cards.length) return new Set(ids).size;
  }
  return importedCount(job);
}
function rememberedCount(job) { return count(job.remembered_by?.[state.selected] ?? (typeof job.remembered === 'object' ? job.remembered?.[state.selected] : 0)); }
function importPath(job, action) { return `/api/imports/${encodeURIComponent(job.id)}${action ? `/${action}` : ''}`; }
function importTitle(job) { return job.label || job.parameters?.url || job.url || job.source_url || `Import ${job.id}`; }
function importProgressText(job) {
  if (job.stage === 'remembering') return importRunning(job) ? 'Adding memories' : ['completed', 'complete'].includes(job.status) ? 'Memory admission finished' : 'Memory admission stopped';
  const progress = job.progress || {};
  const labels = { resolving_video: 'Finding video stream', downloading: 'Downloading', reading: 'Reading images', complete: 'Import finished' };
  const pieces = [labels[progress.phase] || String(progress.phase || job.stage || '').replaceAll('_', ' ')];
  if (Number.isFinite(progress.download_bytes)) {
    const total = progress.total_bytes;
    pieces.push(Number.isFinite(total) && total > 0 ? `${bytes(progress.download_bytes)} of ${bytes(total)} (${Math.min(100, Math.round(progress.download_bytes / total * 100))}%)` : `${bytes(progress.download_bytes)} downloaded`);
  }
  if (Number.isFinite(progress.items)) pieces.push(`${progress.items} image${progress.items === 1 ? '' : 's'} processed`);
  return pieces.filter(Boolean).join(' · ');
}
function renderImports() {
  const signature = JSON.stringify([imports.jobs, state.selected, state.learner?.name]);
  if (signature === imports.signature) return;
  imports.signature = signature;
  const focused = document.activeElement?.dataset;
  const focusAction = focused?.importAction; const focusJob = focused?.jobId;
  const target = $('import-jobs'); target.replaceChildren();
  if (!imports.jobs.length) target.append(node('p', 'No imports yet. Saved progress will appear here, including after you reopen the page.', 'muted small'));
  for (const job of imports.jobs) {
    const item = node('article', null, 'import-job');
    item.append(node('h3', importTitle(job)));
    const total = importedCount(job); const unique = uniqueImportedCount(job); const remembered = rememberedCount(job);
    const kind = job.cards?.[0]?.provenance?.source_kind || job.parameters?.kind;
    const sourceNoun = ['video', 'youtube'].includes(kind) ? 'frame' : 'image';
    item.append(node('p', `${String(job.status || 'queued').replaceAll('_', ' ')} · ${total} ${sourceNoun}${total === 1 ? '' : 's'} imported · ${unique} distinct image card${unique === 1 ? '' : 's'}`, 'muted small'));
    const progress = importProgressText(job);
    if (progress) item.append(node('p', progress, 'muted small'));
    if (job.error) item.append(node('p', typeof job.error === 'string' ? job.error : JSON.stringify(job.error), 'import-error'));
    const actions = node('div', null, 'actions');
    if (importRunning(job)) {
      const cancel = node('button', imports.pending.has(job.id) ? 'Requesting cancel…' : 'Cancel import', 'secondary');
      cancel.type = 'button'; cancel.dataset.importAction = 'cancel'; cancel.dataset.jobId = job.id;
      cancel.addEventListener('click', async () => {
        if (imports.pending.has(job.id)) return;
        imports.pending.add(job.id); updateControls();
        try { await api(importPath(job, 'cancel'), {}); $('import-notice').textContent = 'Cancellation requested. Cards already imported remain available.'; }
        catch (error) { $('import-notice').textContent = `Could not confirm cancellation: ${error.message}`; }
        finally { imports.pending.delete(job.id); await refreshImports(); updateControls(); }
      });
      actions.append(cancel);
    } else if (unique) {
      const remember = node('button', remembered >= unique ? 'Remembered by selected learner' : state.selected ? `Remember cards in ${state.learner?.name || 'selected learner'}` : 'Select a learner to remember these cards', 'secondary');
      remember.type = 'button'; remember.dataset.importAction = 'remember'; remember.dataset.jobId = job.id;
      remember.addEventListener('click', () => run('Adding imported cards to this learner’s memories…', async () => {
        const learnerId = state.selected;
        const response = await api(importPath(job, 'remember'), { learner_id: learnerId });
        const updated = response.job || response;
        if (updated.id) { imports.jobs = imports.jobs.map((value) => value.id === updated.id ? updated : value); renderImports(); }
        await refresh(); await refreshImports();
        status('Remembering requested. Saved progress and the number of memories are shown in the import panel.');
      }));
      actions.append(remember);
    }
    if (unique) item.append(node('p', state.selected ? `${remembered} of ${unique} distinct cards remembered by the selected learner. Importing alone does not teach a connection.` : 'Cards are available in the tray. Choose a learner before adding memories.', 'muted small'));
    item.append(actions); target.append(item);
  }
  if (focusAction && focusJob) {
    const replacement = [...target.querySelectorAll('[data-import-action]')].find((element) => element.dataset.importAction === focusAction && element.dataset.jobId === focusJob);
    replacement?.focus({ preventScroll: true });
  }
  updateControls();
}
async function refreshImports() {
  if (imports.polling) return;
  imports.polling = true;
  clearTimeout(imports.timer);
  try {
    const previous = JSON.stringify(imports.jobs.map((job) => [job.id, importedCount(job), job.status]));
    const data = await api('/api/imports');
    imports.jobs = data.jobs || []; imports.capabilities = data.capabilities || {};
    const youtube = imports.capabilities.youtube_available ?? imports.capabilities.youtube;
    const video = imports.capabilities.video;
    $('import-capabilities').textContent = `${video === false ? 'Video decoding is unavailable on this server. ' : ''}${youtube ? 'YouTube import is available.' : 'YouTube import is unavailable on this server; use a direct image, ZIP or supported video download.'} Video intervals may be at most 300 seconds.`;
    const option = $('import-kind').querySelector('option[value="youtube"]'); option.disabled = !youtube;
    if (previous !== JSON.stringify(imports.jobs.map((job) => [job.id, importedCount(job), job.status]))) imports.needsRefresh = true;
    renderImports();
    if (imports.needsRefresh && !state.busy) { await refresh(); imports.needsRefresh = false; }
  } catch (error) {
    $('import-notice').textContent = `Import progress could not be refreshed: ${error.message} Saved jobs continue on the server; this page will retry.`;
  } finally {
    imports.polling = false;
    imports.timer = setTimeout(refreshImports, imports.jobs.some(importRunning) || imports.needsRefresh ? 1500 : 6000);
  }
}
async function renderTextPreview() {
  const revision = ++composer.revision;
  const canvas = $('text-preview'); const text = $('card-text').value; const size = Number($('text-size').value);
  state.textValid = false; composer.annotation = null;
  const overlay = $('text-background').value === 'image';
  $('text-placement').hidden = !overlay; $('text-source-info').hidden = !overlay;
  if (overlay) $('text-single-line').checked = false;
  updateControls();
  const ctx = canvas.getContext('2d');
  if (!Number.isInteger(size) || size < 16 || size > 64) { $('text-preview-info').textContent = 'Choose a whole-number font size from 16 to 64.'; updateControls(); return; }
  const font = `${size}px ${fonts[$('text-font').value]}`; ctx.font = font;
  const color = $('text-color').value;
  const annotation = { kind: 'typed_text', text, font: $('text-font').value, size, color };
  if (overlay) {
    const card = cardById(state.a);
    if (!card) { canvas.width = 720; canvas.height = 160; $('text-source-info').textContent = 'Choose image A from the card tray.'; $('text-preview-info').textContent = 'Select an image before adding writing.'; return; }
    $('text-source-info').textContent = `Image A: ${card.label} · ${card.width} × ${card.height} pixels. Its dimensions stay unchanged; text wraps within the remaining width.`;
    const x = Number($('text-x').value); const y = Number($('text-y').value);
    if (![x, y].every((value) => Number.isInteger(value) && value >= 0)) { $('text-preview-info').textContent = 'Left and top must be whole numbers of pixels, zero or greater.'; return; }
    try {
      if (composer.sourceId !== card.id) {
        $('text-preview-info').textContent = 'Loading the selected image…';
        const source = await loadCardImage(card);
        if (revision !== composer.revision) return;
        composer.sourceId = card.id; composer.source = source;
      }
      if (revision !== composer.revision) return;
      canvas.width = composer.source.naturalWidth; canvas.height = composer.source.naturalHeight;
      ctx.drawImage(composer.source, 0, 0); ctx.font = font; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = color;
      if (x >= canvas.width || y >= canvas.height) { $('text-preview-info').textContent = 'The writing starts outside the image. Move it inside; no clipped card will be sent.'; return; }
      const lines = text.replaceAll('\t', '    ').split('\n').flatMap((paragraph) => wrapLine(ctx, paragraph, canvas.width - x));
      const metrics = lines.map((line) => ctx.measureText(line || 'Ag'));
      const ascent = Math.max(...metrics.map((value) => value.actualBoundingBoxAscent));
      const descent = Math.max(...metrics.map((value) => value.actualBoundingBoxDescent));
      const lineHeight = Math.max(Math.ceil(size * 1.4), ascent + descent);
      const fitsWidth = metrics.every((value) => x + Math.max(value.width, Math.max(0, value.actualBoundingBoxLeft) + value.actualBoundingBoxRight) <= canvas.width);
      if (!fitsWidth || y + ascent + descent + (lines.length - 1) * lineHeight > canvas.height) { $('text-preview-info').textContent = 'The writing does not fit here. Move it, shorten it, or reduce the type size; no clipped card will be sent.'; return; }
      lines.forEach((line, index) => ctx.fillText(line, x + Math.max(0, metrics[index].actualBoundingBoxLeft), y + ascent + index * lineHeight));
      state.textValid = !!text.trim();
      composer.annotation = { ...annotation, kind: 'text_overlay', source_card_id: card.id, x, y };
      $('text-preview-info').textContent = state.textValid ? `${canvas.width} × ${canvas.height} pixels · this exact composite PNG is sent. The original image card stays available.` : 'Add writing to the selected image.';
    } catch (error) { $('text-preview-info').textContent = `Could not load image A: ${error.message}`; }
    updateControls(); return;
  }
  if ($('text-single-line').checked) {
    if (/[^\x20-\x7e]/.test(text)) { $('text-preview-info').textContent = 'The experimental reader accepts one line of printed ASCII. Remove newlines, tabs, and other characters; nothing will be silently replaced.'; updateControls(); return; }
    const measured = ctx.measureText(text || 'Ag');
    if (measured.actualBoundingBoxAscent + measured.actualBoundingBoxDescent > 48) { $('text-preview-info').textContent = 'This lettering is too tall for a 64-pixel card with margins. Reduce the type size; no clipped card will be sent.'; updateControls(); return; }
    const width = [256, 512, 768, 1024].find((candidate) => ctx.measureText(text).width <= candidate - 32);
    if (!width) { $('text-preview-info').textContent = 'This line is too wide for the experimental reader. Shorten it or choose a smaller type size; no clipped card will be sent.'; updateControls(); return; }
    canvas.width = width; canvas.height = 64;
    ctx.fillStyle = '#f5f1e8'; ctx.fillRect(0, 0, width, 64);
    ctx.font = font; ctx.fillStyle = color; ctx.textBaseline = 'alphabetic';
    const metrics = ctx.measureText(text || 'Ag');
    const baseline = (64 + metrics.actualBoundingBoxAscent - metrics.actualBoundingBoxDescent) / 2;
    ctx.fillText(text, 16, baseline);
    state.textValid = !!text.trim();
    composer.annotation = annotation;
    $('text-preview-info').textContent = state.textValid ? `${width} × 64 pixels · one line, sent as a PNG.` : 'Your writing will appear here.';
    updateControls(); return;
  }
  const lines = text.replaceAll('\t', '    ').split('\n').flatMap((paragraph) => wrapLine(ctx, paragraph, 656));
  const lineHeight = Math.ceil(size * 1.4); const height = Math.max(160, 64 + lineHeight * lines.length);
  if (height > 4096) { $('text-preview-info').textContent = 'This card is too tall. Shorten the text or reduce the type size; no clipped card will be sent.'; updateControls(); return; }
  canvas.width = 720; canvas.height = height;
  ctx.fillStyle = '#f5f1e8'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.font = font; ctx.fillStyle = color; ctx.textBaseline = 'top';
  for (const [index, line] of lines.entries()) ctx.fillText(line, 32, 32 + index * lineHeight);
  state.textValid = !!text.trim();
  composer.annotation = annotation;
  $('text-preview-info').textContent = state.textValid ? `${canvas.width} × ${canvas.height} pixels · this exact PNG is sent, without a text input channel.` : 'Your writing will appear here.';
  updateControls();
}
async function submitCard(imageData, label, annotation) {
  const card = await api('/api/cards', { image: imageData, label, ...(annotation ? { annotation } : {}) });
  if (!state.a) state.a = card.id; else state.b = card.id;
  await refresh(); return card;
}
function readFile(file) {
  if (file.size > 8 * 1024 * 1024) throw new Error(`${file.name} exceeds the 8 MiB upload limit.`);
  return new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = () => reject(new Error(`Could not read ${file.name}.`)); reader.readAsDataURL(file); });
}
function onForm(id, message, operation) { $(id).addEventListener('submit', (event) => { event.preventDefault(); run(message, operation); }); }
onForm('create-form', 'Creating learner…', async () => {
  const result = await api('/api/learners', { name: $('learner-name').value.trim(), variant: $('learner-variant').value });
  await refresh(result.id || result.learner?.id); $('learner-name').value = ''; $('create-details').open = false; clearResponse(); status('Learner created. Offer an image to begin.');
});
onForm('checkpoint-form', 'Saving checkpoint…', async () => { await api(endpoint('checkpoint'), { name: $('checkpoint-name').value.trim() }); await refresh(); $('checkpoint-name').value = ''; status('Checkpoint saved. It is available in the fork menu.'); });
onForm('fork-form', 'Forking learner…', async () => {
  const checkpoint = $('fork-state').value;
  const result = await api(endpoint('fork'), { name: $('fork-name').value.trim(), ...(checkpoint ? { checkpoint_id: checkpoint } : {}) });
  await refresh(result.id || result.learner?.id); $('fork-name').value = ''; clearResponse(); status('Fork opened. Changes here are independent of the parent learner.');
});
onForm('replay-form', 'Replaying teaching into a new learner…', async () => {
  const result = await api(endpoint('replay'), { name: $('replay-name').value.trim(), variant: $('replay-variant').value });
  await refresh(result.id || result.learner?.id); $('replay-name').value = ''; clearResponse(); status('Replay finished. The new learner is selected; compare its responses with the parent.');
});
$('refresh').addEventListener('click', () => run('Refreshing workspace…', async () => { await refresh(); await refreshImports(); status('Workspace refreshed.'); }));
$('import-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (imports.pending.has('start')) return;
  const body = {
    url: $('import-url').value.trim(), kind: $('import-kind').value,
    max_items: Number($('import-max').value), start_seconds: Number($('import-start').value),
    end_seconds: Number($('import-end').value), every_seconds: Number($('import-every').value),
  };
  if (['auto', 'video', 'youtube'].includes(body.kind) && (!(body.end_seconds > body.start_seconds) || body.end_seconds - body.start_seconds > 300)) {
    $('import-notice').textContent = 'Choose an end time after the start, with an interval of at most 300 seconds.'; return;
  }
  imports.pending.add('start'); updateControls(); $('import-notice').textContent = 'Starting import…';
  try {
    const response = await api('/api/imports', body); const job = response.job || response;
    imports.jobs = [job, ...imports.jobs.filter((previous) => previous.id !== job.id)]; renderImports();
    $('import-notice').textContent = 'Import started. Progress is saved on the server. Imported cards are not yet learner memories.';
    await refreshImports();
  } catch (error) { $('import-notice').textContent = `Could not start import: ${error.message}`; }
  finally { imports.pending.delete('start'); updateControls(); }
});
$('image-upload').addEventListener('change', () => {
  const files = [...$('image-upload').files];
  run('Adding image cards…', async () => {
    for (const file of files) { status(`Adding ${file.name}…`, true); await submitCard(await readFile(file), file.name); }
    $('image-upload').value = ''; status(`${files.length} image card${files.length === 1 ? '' : 's'} added. Select A and B to begin.`);
  });
});
for (const id of ['card-text', 'text-font', 'text-size', 'text-background', 'text-x', 'text-y', 'text-color']) $(id).addEventListener('input', renderTextPreview);
$('text-single-line').addEventListener('change', () => { if ($('text-single-line').checked) $('text-size').value = '24'; renderTextPreview(); });
$('digital-text').addEventListener('input', () => {
  $('digital-report').textContent = '';
  $('digital-output').textContent = '';
});
$('digital-read').addEventListener('click', () => run('Reading the digital signals…', async () => {
  $('digital-report').textContent = '';
  $('digital-output').textContent = '';
  const text = $('digital-text').value;
  const result = await api('/api/utf8', { text });
  if ($('digital-text').value !== text) return;
  $('digital-output').textContent = result.text;
  const summary = result.text === text ? 'Exact readback' : 'Readback differs';
  $('digital-report').textContent = `${summary} · ${result.rows} × ${result.width.toLocaleString()} complex coordinates`;
  status(summary);
}));
const intactLesson = [];
const partsInput = $('intact-parts');
const intactResults = $('intact-results');
function showIntact(message) {
  $('intact-report').textContent = `${intactLesson.length}/16 experiences · ${message}`;
  intactResults.replaceChildren();
}
partsInput.addEventListener('input', () => showIntact('Ready'));
$('intact-clear').addEventListener('click', () => {
  intactLesson.length = 0;
  partsInput.value = '';
  showIntact('Lesson cleared');
});
for (const [id, field] of [['intact-teach', 'teach'], ['intact-recall', 'cues']]) {
  $(id).addEventListener('click', () => run('Reading text parts…', async () => {
    const parts = partsInput.value.split('\n').filter(part => part.trim());
    const result = await api('/api/intact', { history: intactLesson, [field]: parts });
    if (result.taught) {
      intactLesson.push(result.taught);
      showIntact(`Taught ${result.taught.length} parts · ${result.width.toLocaleString()} coordinates each`);
    } else {
      const n = result.matches.length;
      showIntact(n === 0 ? 'No match' : n === 1 ? 'One match' : `${n} tied matches`);
      for (const row of result.matches) intactResults.append(node('li', row.join(' · ')));
    }
    status($('intact-report').textContent);
  }));
}
$('send-text').addEventListener('click', () => run('Adding the rendered text image…', async () => {
  if (!state.textValid || !composer.annotation) throw new Error('Wait for a valid image preview before sending.');
  const imageData = $('text-preview').toDataURL('image/png');
  const annotation = { ...composer.annotation };
  await submitCard(imageData, $('text-label').value.trim() || (annotation.kind === 'text_overlay' ? `${cardLabel(annotation.source_card_id)} with writing` : 'Written card'), annotation);
  status('Written card added. Cliste will receive its pixels; the text annotation stays outside the learner.');
}));
$('swap-cards').addEventListener('click', () => { const previousA = state.a; selectCard(state.b, 'a'); selectCard(previousA, 'b'); });
$('remember').addEventListener('click', () => run('Remembering image A…', async () => {
  await api(endpoint('remember'), { card_id: state.a }); await refresh(); showMessage(`${cardLabel(state.a)} is now available as remembered experience.`); status('Memory saved.');
}));
$('lidar-file').addEventListener('change', updateControls);
async function readScanFile() {
  const file = $('lidar-file').files[0];
  if (!file || file.size > 1024 * 1024) throw new Error('Choose a scan JSON file up to 1 MiB.');
  return JSON.parse(await file.text());
}
$('lidar-pair').addEventListener('click', () => run('Pairing LiDAR with image A…', async () => {
  const r = await api(endpoint('lidar/pair'), {card_id: state.a, scan: await readScanFile()});
  await refresh(); showMessage(`Paired the scan with episode ${r.episode}. This learner holds ${r.records} scan pairs.`); status('Scan paired.');
}));
$('lidar-query').addEventListener('click', () => run('Recalling the paired image…', async () => {
  const r = await api(endpoint('lidar/query'), {scan: await readScanFile(), include_images: true});
  const groups = r.image_groups;
  if (groups.length === 1) {
    const episodes = groups[0];
    showMessage(episodes.length === 1 ? `Image recalled from episode ${episodes[0]}.` : `The same remembered image is paired with this scan in ${episodes.length} episodes.`);
    $('results').append(image(endpoint(`memory/${episodes[0]}/image`), 'Reconstructed camera memory'));
  } else if (groups.length) {
    showMessage(`The scan matches ${groups.length} distinct remembered images. Select a view to inspect it.`);
    for (const episodes of groups) {
      const link = node('a', `View from episode ${episodes[0]} (${episodes.length} paired)`);
      link.href = endpoint(`memory/${episodes[0]}/image`);
      $('results').append(link, document.createElement('br'));
    }
  } else {
    showMessage(`Scan cue: ${r.status}.`);
  }
  status('LiDAR query complete.');
}));
$('lidar-read').addEventListener('click', () => run('Recalling the paired scan…', async () => {
  const r = await api(endpoint('lidar/from-image'), {card_id: state.a});
  if (!r.scan) { showMessage(`Image cue: ${r.status}.`); status('Image query complete.'); return; }
  const s = r.scan;
  showMessage(`Episode ${r.episode} · ${s.ranges.length} beams · ${s.frame_id}. Forward is up.`);
  const plot = document.createElement('canvas');
  plot.width = plot.height = 300; plot.style.maxWidth = '100%';
  plot.setAttribute('role', 'img'); plot.setAttribute('aria-label', 'Recalled LiDAR returns around the sensor, forward up');
  const ctx = plot.getContext('2d');
  const extent = Math.max(.01, ...s.ranges.filter(Number.isFinite));
  ctx.fillStyle = '#f7faf9'; ctx.fillRect(0,0,300,300);
  ctx.fillStyle = '#277582';
  s.ranges.forEach((range, i) => {
    if (!Number.isFinite(range)) return;
    const angle = s.angle_min + i * s.angle_increment, radius = 140 * range / extent;
    ctx.fillRect(150 - radius * Math.sin(angle), 150 - radius * Math.cos(angle), 2, 2);
  });
  ctx.fillStyle = '#98462e'; ctx.fillRect(148,148,4,4);
  $('results').append(plot, node('p', `Plot radius ${extent.toFixed(2)} metres. Numeric returns ${s.ranges.filter(Number.isFinite).length} of ${s.ranges.length}.`));
  status('Scan recalled.');
}));
$('associate').addEventListener('click', () => run('Bringing related memories to mind…', async () => {
  const result = await api(endpoint('associate'), { card_id: state.a, top_k: 6, teaching: true }); renderAssociations(result); await refresh(); status('Association complete. Visual resemblance and teaching contributions are shown separately.');
}));
$('recurrence-enable').addEventListener('click', () => run('Enabling acquisition for future memories…', async () => {
  await api(endpoint('recurrence/enable'), {}); await refresh(); status('Recurring visual structure is enabled. New remembered cards will contribute; older memories keep their existing history.');
}));
$('recurrence-query').addEventListener('click', () => run('Comparing ordinary, piece, and arrangement recall…', async () => {
  const result = await api(endpoint('recurrence/query'), { card_id: state.a, min_support: Number($('recurrence-support').value), top_k: 3 });
  renderRecurrence(result); await refresh(); status('Recall comparison complete. The results show decoded memories and any contributing occurrences.');
}));
$('recurrence-alignment').addEventListener('click', () => run('Searching sampling alignments; this can take a minute or longer…', searchRecurrenceAlignments));
$('read').addEventListener('click', () => run('Reading the image through its visual vectors…', async () => {
  const result = await api(endpoint('read'), { card_id: state.a }); renderReading(result); await refresh(); status('Reading complete. Compare the recovered characters with the original image.');
}));
$('compare').addEventListener('click', () => run('Comparing visual content…', async () => {
  const result = await api(endpoint('compare'), { left: state.a, right: state.b }); await renderComparison(result); status('Comparison complete. Highlighted regions show the evidence.');
}));
$('teach').addEventListener('click', () => run('Saving the suggested connection…', async () => {
  await api(endpoint('teach'), { source: state.a, target: state.b, both: $('both-directions').checked, strength: 1 });
  await refresh(); showMessage('The connection is retained as a provisional lesson. Ask for an association, then try a new image to explore how far the lesson carries.'); status('Lesson saved. You can revoke it in the teaching history.');
}));
$('grounding-confirm').addEventListener('change', updateControls);
$('grounding-regions').addEventListener('click', () => run('Preparing native regions…', async () => { await prepareGroundingRegions(); status('Click the regions in B that matter for this lesson.'); }));
for (const [id, positive] of [['grounding-positive', true], ['grounding-negative', false]]) $(id).addEventListener('click', () => run('Saving visual distinction examples…', async () => {
  const result = await api(endpoint('ground'), {source: state.a, target: state.b, regions: [...grounding.selected].sort((a,b) => a-b), positive, reading_token: grounding.reading.reading_token});
  await refresh(); showMessage(`Read “${result.reading.text}”: saved ${result.lesson.regions.length} ${positive ? 'example' : 'nonexample'} regions. Teach contrasting examples, then try a new image.`); status('Distinction lesson saved separately from whole-image associations.');
}));
$('grounding-query').addEventListener('click', () => run('Looking for the taught distinction…', async () => { await renderGrounding(await api(endpoint('ground-query'), {source: state.a, target: state.b})); await refresh(); status('Distinction query complete. Check the reading and highlighted regions.'); }));
renderTextPreview(); renderSelections();
run('Opening teaching workspace…', async () => { await refresh(); status(state.selected ? 'Ready. Select a card or offer a new example.' : 'Ready. Create your first learner to begin.'); });
refreshImports();
