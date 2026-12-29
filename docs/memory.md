# Memory API

`cliste.core.Memory` records vector states as occurrences and returns stored evidence for caller-supplied cues. Its core interface is independent of any particular sensor or language model.

## Record and recall

```python
import torch
from cliste.core import Memory

memory = Memory(seed=7)
generator = torch.Generator().manual_seed(9)
rain, garden, street = torch.randn(
    (3, memory.dim), dtype=torch.complex64, generator=generator
)

first = memory.observe(torch.stack((rain, garden)), ticks=4)
second = memory.observe(torch.stack((street, rain)), ticks=3)

both, specific = memory.lookup([rain, torch.stack((rain, street))])
assert len(both) == 2
assert torch.equal(specific[0], second)
assert torch.equal(memory.parts(first), torch.stack((rain, garden)))
```

The vectors in this example are synthetic identifiers. Observe preserves member order, even when one vector occurs in several experiences. A lookup with two cues requests a joint match using equal scalar contributions from the cues. Retrieval does not add a new observation.

| Method | Behavior |
| --- | --- |
| `observe(parts, ticks=1, projection=None)` | Admit vectors or nested groups as one occurrence and return its whole identity. |
| `observe_many(encounters, ticks=1, projections=None, return_times=False)` | Admit an ordered batch of independent occurrences atomically and return their whole identities. Optionally return the newly recorded time rows with those identities. |
| `parts(whole)` | Return the direct members of an exact occurrence or group identity, in order. |
| `members(whole, start=0, stop=None)` | Return the exact ordered members or the requested range, including explicitly represented vectors. |
| `member_count(whole)` | Return the number of direct members without decoding their payloads. |
| `time_at(row)` | Read the retained time vector for one occurrence. |
| `projection(whole)` | Read the content used for an encounter's temporal and replay projection. |
| `projection_at(row)` | Read the projection of one occurrence by chronological row without scanning the history or indexing flat replay rows. |
| `nested(wholes)` | Open whole identities used directly as members of the supplied wholes. |
| `lookup(questions, device="cpu", minimum=1-1e-6)` | Return matching whole identities for each question. Each question can contain one or more vectors. |
| `recall(cues, experiences=False, minimum=-1.0, tolerance=1e-6)` | Return all best-matching states, or whole identities when `experiences=True`. |
| `recall_members(cues, minimum=-1.0, tolerance=1e-6)` | Read all best-matching states with their retained representations. |
| `scores(cues, experiences=False)` | Return the full score matrix without selecting a winner. |
| `read_view()` | Capture a stable read-only history through the latest committed occurrence. |
| `advance(ticks)` | Advance the ongoing clock without admitting an occurrence. |
| `state()` / `Memory.from_state(payload)` | Export and restore the same owned versioned checkpoint used by file save and load. |
| `storage_bytes()` | Return the logical encounter and continuing-state tensor byte counts without materializing the history. |
| `ask(cues, minimum=1-1e-6)` | Recall first, then record the question and its actual returned experiences. |
| `follow(answers, contexts, ...)` | Ask follow-up questions using the members of returned occurrences and the supplied context. |

`Memory()` creates a 2,048-coordinate life, the standard width for Cliste's operational representations. The width remains an explicit parameter for tests and historical data. Ordinary tensor inputs must be finite `torch.complex64` tensors of shape `(memory.dim,)` or `(n, memory.dim)`. The same life keeps its declared width and temporal representation through admission, recall and restart. Explicitly represented vectors can retain their original widths and precisions, as described below. A zero vector cannot act as a similarity cue because it has no direction. Invalid whole identities are rejected rather than silently substituted with similar vectors.

Returned tensors are copies. `memory.states`, `memory.wholes`, `memory.times`, and `memory.whole_at(row)` expose stored state, occurrence identities and aligned time rows for inspection.

Use `observe_many` when one intake operation supplies several successive encounters. An integer `ticks` applies to every encounter. A sequence supplies individual elapsed intervals. Each entry in `projections`, when provided, selects the actual projection member of the corresponding encounter. The batch publishes once after every encounter validates. If one fails, the earlier entries in that batch, their identity draws and their elapsed times are discarded. A reader with a previously captured history continues to see its original prefix.

## Concurrent history reads

`Memory.read_view()` returns a `MemoryView` over a coherent prefix of the committed history. The writer can continue admitting experiences while a reader uses that view. `watermark` gives the number of visible occurrences. `is_current(memory)` checks whether the view belongs to that memory and still includes its latest committed occurrence.

```python
view = memory.read_view()
memory.observe(rain)

assert view.watermark == 2
assert len(view.lookup([rain])[0]) == 2
assert len(memory.lookup([rain])[0]) == 3
assert not view.is_current(memory)
```

All view lookups, scoring, iteration, member readback, projections and time rows use that same prefix. An ordinary live `lookup`, including its internal batches, also runs against one captured prefix. Use an explicit view when several operations need to share one history. A result from an older view remains a valid historical result; a caller can check `is_current` before treating it as a result from the latest history.

The view shares the retained vector payloads and freezes membership metadata. It holds the captured backing allocation alive until released, including when subsequent admissions grow the storage. Returned tensors and represented member values follow the same ownership rules as ordinary Memory reads. The first membership read of an older flat history may perform its existing one-time identity indexing. The view contains recorded times. When sharing a Memory across threads, use `memory.observe(...)` and `memory.advance(ticks)` for admission and live-clock advancement. Both operations serialize publication through the memory owner. Direct manipulation of the live `memory.context` object requires the owner to be quiescent.

## Structured members

A nested sequence of vectors describes a structural group within one encounter. Each group receives its own independently addressable whole identity and preserves its ordered members. Only the outer encounter owns a time row.

```python
structured = Memory(seed=7)
encounter = structured.observe([[rain, garden, rain], street], ticks=4)
group = structured.parts(encounter)[0]

assert len(structured) == 1
assert torch.equal(structured.parts(group), torch.stack((rain, garden, rain)))
assert torch.equal(structured.lookup([garden])[0][0], encounter)
```

Each tensor inside the nested sequence is a single state vector. Structural group identities and their actual descendants can contribute evidence for the enclosing encounter. The maximum individual score still applies per cue, regardless of repeated membership. If an earlier recorded encounter is supplied by its identity, that encounter remains a direct reference. Replay and clock blending use the raw sum of structural content, recursively composed in group order and with multiplicity preserved. The continuing clock advances once for the enclosing encounter.

`states` includes group identities alongside other retained states. The occurrence-aligned `wholes`, `times`, `whole_at` and experience recall expose only admitted encounters. An explicit call to `observe(..., ticks=0)` still records a distinct encounter at the current time.

## Recurring groups in memory

Call `memory.consolidated_members(whole)` to inspect the current grouping of
an encounter. Each learned pair is a tuple. A pair can join another pair or
a single member, repeatedly. `memory.consolidated_history()` applies the same
rule across successive encounters. Its leaves are the actual whole identities
in admission order. Each method also works on a captured `read_view()`.

```python
from cliste.core import Memory

memory = Memory()
first = memory.observe_many([[a, b], [c, d]] * 6)[0]
(pair,) = memory.consolidated_members(first)
later = memory.observe([pair, c])
group = memory.parts(later)[0]
assert torch.equal(memory.parts(group), torch.stack([a, b]))
```

Here `a`, `b`, `c` and `d` are distinct state vectors. In this example
the two pairs tie and the first wins. Greedy selection can make a later
pair fall below the cutoff.

Ordinary sleep calculates both groupings. The first request on a fresh
history view can also calculate them. The view caches the result until new
evidence or a change to `min_pair` requires another view. An existing view
retains its own result. Reopening a snapshot rebuilds the grouping from
the retained evidence.

Both orders use the sleep rule for learned units. A pair needs at least
`min_pair` observations (default 5) and lift above one. After each join,
the rule counts the new neighbours again. Support is measured separately
within encounters and across encounters. Matching uses exact retained
states and ordered structure. References to specific timed encounters keep
their individual identities. `SleepReport.member_joins` and
`SleepReport.temporal_joins` count currently supported joins.

Reading groups preserves the original members and clock. Passing a group
to `observe` admits it as ordinary nested membership in a new experience.
Changing evidence can withdraw or restore a grouping. Frequent neighbours
can coincide by chance, especially in short histories. Checking whether a
group improves a prediction requires a separate measurement.

## Explicit vector representations

An encounter can retain complete vectors of different widths, numerical precisions and coordinate spaces. `VectorMember` accepts a finite one-dimensional `complex64` or `complex128` tensor, or a `PackedVector` containing direct 4-bit or 8-bit quantized coordinates and their scalar `float32` scale. The `representation` string identifies a compatible coordinate space. The optional `producer` tuple identifies the source of the representation. Both identifiers are part of the retained state. Applications choose these identifiers for their encoders and numerical conventions.

```python
from cliste.core import VectorMember

detail = VectorMember(
    torch.randn(memory.dim, dtype=torch.complex128, generator=generator),
    representation="example-space-v1",
    producer=("example-encoder",),
)
mixed = Memory(seed=7)
recorded = mixed.observe([[detail, rain], street], projection=rain)
group = mixed.members(recorded)[0]
retained, summary = mixed.members(group)

assert isinstance(retained, VectorMember)
assert torch.equal(retained.decoded(), detail.decoded())
assert torch.equal(mixed.lookup([detail])[0][0], recorded)
```

Full-vector cosine compares represented cues with states that share the representation identifier, width and decoded dtype. Dense and direct packed vectors can therefore match when they share a compatible representation. Incompatible pairs have a score of negative infinity. Ordinary life-width states and whole identities share their existing comparison space. A joint experience query can use cues from several spaces and find occurrences that contain evidence for each cue.

An encounter with represented members must explicitly select one of its actual leaf members as `projection`. The selected vector must have the life width and support a finite `complex64` replay view. Historical content-blended clocks also use this member at its retained precision. The projection reference shares the retained member's storage. Packed content retains the quantized coordinates and scale, and `decoded()` reconstructs their full vector.

### Predictor-backed residuals

`PredictorBank` freezes a matrix of complex64 source vectors and an ordered matrix of compatible numerical role vectors. `ResidualVector` retains a `PackedVector`, a shared bank and one ordered integer reference per role. Readback composes the referenced vectors with their respective roles, sums the bound terms and adds the decoded residual. An all-minus-one reference row explicitly selects a zero base. Optional source indices retain the bank's original row provenance. The bank is identified by its complete numerical state and repeated use shares one stored dependency, including in a checkpoint. The original numerical payload and references remain available for inspection.

```python
from cliste.core import PackedVector, PredictorBank, ResidualVector
from cliste.core.packing import quantize

bank = PredictorBank(
    torch.randn(2, memory.dim, dtype=torch.complex64, generator=generator),
    torch.ones(3, memory.dim, dtype=torch.complex64),
)
references = torch.tensor([0, 1, 0], dtype=torch.int64)
coordinates, scales = quantize(rain[None] - bank.compose(references)[None], 8)
residual = ResidualVector(PackedVector(coordinates[0], scales[0], 8), bank, references)
member = VectorMember(residual, representation="example-space-v1")
packed_life = Memory(seed=7)
whole = packed_life.observe([garden, member], projection=garden)
assert torch.equal(packed_life.members(whole)[1].decoded(), residual.decoded())
```

Use compatible supplied roles and original predictor rows for an already recorded residual. A residual represents the reconstructed quantized value. The bank and references allow independent numerical restoration. Applications retain separate encoder and decoder dependencies if they need to interpret the reconstructed signal. Share a bank across its residual members to avoid repeating its numerical operands.

For mixed histories, use `members(whole)`, `iter_states()` and `recall_members(cues)` to read actual retained values. `iter_states()` follows the column order of raw `scores`. These reads return independent copies. The tensor-only reads `parts`, `states`, and `recall` with `experiences=False` require ordinary results. `wholes`, `times`, and experience recall continue to use life-width whole identities. A represented cue can be supplied directly or in a sequence with other represented or ordinary cues to `lookup`, `scores`, or `recall`.

## Represent a goal

```python
target = second
later = memory.future(5)
goal = memory.goal(target, later, rain)

assert torch.equal(memory.parts(goal)[0], target)
```

The goal records the target, a cue for a future time, and optional contextual state vectors. This operation does not advance the current clock by five ticks. The caller supplies the target and decides how any resulting association should influence subsequent behavior.

## Judge a proposed choice

`cliste.core.credit` accepts ordered states such as a perceived situation, a
desired state and a proposed action. Choosing to pursue an intermediate state
is also a choice. Preserve the active goal at the time of each decision.

```python
from cliste.core.credit import Critic, grade

critic = Critic(seed=647)
decision = critic.judge([street, garden, rain])
reply_for_actor = decision.reply
# After acting, an independent teacher reports whether the goal was attained.
attained = True
critic.learn(decision, grade(decision.reply, attained))
assert critic.judge([street, garden, rain]).reply == 1
```

Commit the reply before revealing the consequence. The actor experiences
+1 or −10. A teacher rewards correct advice with +1 and corrects an inaccurate
reply with −1. This includes correct warnings. Leave the grade pending if
the result is unknown. During a frozen check, call only `judge`. An action
can succeed for a child while the decision to adopt that child receives
negative feedback once its parent finishes.

`appraise` recovers both the actor's value and the critic's recommendation
from a chronological history of committed replies and their grades for the
same evidence. Use ordinary recalled experiences for that history. The
temporary preference counts in a standalone `Critic` are process-local.
The actor chooses by its own accumulated value. An endorsement adds one and
a warning resets the value to −10. `ranked` supplies a stable shuffled tie
order for a repeated menu in the same order. Exact evidence has a repeatable
seeded prior until accepted feedback favors a reply.

## Save and reopen

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    checkpoint = Path(directory) / "memory.pt"
    memory.save(checkpoint)
    restored = Memory.load(checkpoint)
    assert torch.equal(restored.parts(goal), memory.parts(goal))
    assert torch.equal(restored.observe(garden), memory.observe(garden))
```

`Memory.save` writes a new file and refuses to overwrite an existing checkpoint. The saved representation includes vector storage, exact membership links, time rows, current clock and generator state. The loader verifies the format and content digest. It accepts schemas 1 through 5 for independent memory checkpoints. Schema 2 preserves extra temporal settings when required. Ordinary histories containing structural groups use schema 3 with an explicit ordered occurrence index. Histories with explicit projections use schema 4, which also retains represented vector payloads. Histories retaining predictor banks use schema 5 and store each shared bank once. Restoring these histories requires a reader supporting their respective schema. A standalone checkpoint preserves the numerical predictor dependencies and external codec weights remain a separate dependency when needed for interpretation.

For a full `Mind`, use the snapshot module:

```python
from cliste.core import Mind, snapshot

mind = Mind.from_memory(memory)
with TemporaryDirectory() as home:
    snapshot.save(mind, Path(home))
    resumed = snapshot.load(Path(home))
    assert torch.equal(resumed.memory.parts(first), memory.parts(first))
```

`Mind.from_memory` uses the supplied memory without re-recording its occurrences. A new Mind can select a retained encounter explicitly with `mind.recall_episode(row)`. Its `working` value contains the selected core replay projection, actual retained time, origin role and encounter row. `hold()` retains work across ordinary perception, and `release()` allows the next observation to replace it. Explicit recall selects an encounter even while work is held. Association queries return evidence independently of the working selection.

The full Mind checkpoint includes the current working selection, hold control and acquired learning state. The episode formats distinguish flat, ordinary associative, structured, typed and predictor-backed histories. New checkpoints include a separately checksummed working-state record, validated against the actual retained encounter on restore. The snapshot writer retains a bounded number of complete snapshots in its home directory, with a configurable `keep` argument.

An ordinary replay learner can admit additional encoded regional evidence with the same observation. `regions.part(overview, vectors, stamps=[...], layout=...)` prepares the local vectors at eight-bit precision. Supply an event with its source end stamp and named parts to `mind.perceive_state(state, observation=event)`. The normalized replay state, actual encoded regional overviews, original packed coordinates and scales, and ordered source envelope belong to the same Memory occurrence. Regional scoring retains the originating part name and offset. `regions.read_observation(mind.memory.read_view(), row)` reads the original encoded evidence from a common Memory checkpoint, and `mind.episodes.search_regions(cues)` searches the regional members. Live checkpoints using the former separate regional replay block require their historical reader. Standalone `regions.save` and `regions.load` remain available for offline recordings.

Ordinary photo acquisition retains the actual encoded scene when using an innate visual model and the ordered description vectors supplied by the text encoder in the same occurrence. `mind.episodes.meanings` reads the scene rows used in replay. `mind.episodes.descriptions` reads the current description encodings used by sleep. The original encoded descriptions remain available through `mind.memory.members(whole)`. Sleep may learn joins and encode a revised sequence. The complete Mind checkpoint retains those learned revisions with references to their exact original occurrence and member, including repeated identical descriptions. Reopening a bare Memory recovers the original vectors, while recovering a complete learner also restores its learned units and revisions. Historical complete Mind checkpoints containing separate scene or description evidence require their original reader.

## Import an existing chronological history

When a source provides its retained encounter members, exact time rows and current clock, use `Memory.from_history(settings, clock, encounters)`. Supply a `Givens` configuration, the original `complex128` clock and an iterable of `RecordedEncounter(parts, time, projection=None)` values with `complex64` time rows of the configured temporal width. The supplied current clock may be later than the final encounter's time. The import generates deterministic whole identities in source order, retains the exact members and times and begins continuation at the supplied live clock. `whole_at(row)` maps the original encounter ordinal to its new whole identity. The imported memory can be saved and reopened using the ordinary checkpoint API. Existing Memory checkpoints already carry their issued identities and can be reopened through `Memory.load`.

For visual experience, `create_visual_mind(codec)` configures a core `Mind` with visual acquisition and recall operations. Its `memory` retains the encoded dimensions, overview, regional vectors, precision and codec identity. A Memory checkpoint can supply the retained percept to a compatible decoder using `read_native_encounter(memory, whole)`. Visual construction uses the shared working-state lifecycle with codec-specific content and operation validation. This example reopens a home containing at least one visual encounter.

```python
from pathlib import Path
from cliste.life.visual import persistence
from cliste.life.visual.history import read_native_encounter

mind, _, _ = persistence.load(Path("visual-home"), device="cpu")
mind.memory.save(Path("visual-memory.pt"))
row = mind.perception.history.read_view().eligible_indices[0]
percept = read_native_encounter(mind.memory, mind.memory.whole_at(row))
codec = mind.perception.codec_for_content(percept)
image = codec.model.decode(codec.materialize_dense(percept))
```

The configured Mind can retain ordinary and represented encounters in the same chronological history. Use `mind.observe` or `mind.observe_batch` for native visual acquisition and `mind.admit_encoded(parts, ticks=..., projection=...)` for supplied encoded experience. The latter returns the actual occurrence ordinal and selects its retained replay projection when the working state is released. Use `select_working=False` for admissions that leave the existing selection in place. `mind.memory.whole_at(row)` resolves the exact occurrence identity.

Regional visual search uses the supported visual envelopes in a captured history. Its returned episode ordinals still refer to the common Memory. Selecting a nonvisual occurrence reconstructs its ordinary projection, which is available to the common working state. Visual rendering requires visual content.

Optional visual recurrence retains the learned assignments of local constituents and arrangements at acquisition. Recurrence lookup derives its postings from those assignments. Each assignment is bound to the actual ordered members of its shared Memory occurrence, and snapshot restoration validates the binding. Recurrence checkpoints require schema 3, which includes this evidence reference.

For planar scans, `mind.perception.observe_scan(scan, ticks=...)` admits an independent encoded scan. `mind.perception.remember_lidar(scan, visual_episode)` retains a scan linked to an earlier visual occurrence at the current clock, with zero additional elapsed ticks. The paired encounter stores the actual encoded scan and the exact earlier whole identity. `mind.perception.query_lidar(scan)` retrieves compatible retained scans, while `mind.perception.lidar_from_episode(episode)` reads a scan from its actual encounter or associated reference. Full visual snapshots retain the common Memory and the scan geometry required for decoding.

For acoustic experience, `mind.perception.enable_audio(configuration)` attaches a calibrated acoustic encoder. `mind.perception.observe_audio(samples, ticks=...)` admits its actual encoded output as an independent encounter. `mind.perception.remember_audio(samples, visual_episode)` admits the same kind of acoustic member with an exact reference to an earlier visual encounter. `mind.perception.recall_audio(samples)` compares compatible retained acoustic vectors directly and returns the selected actual occurrence and its `audio_row` evidence ordinal. Identical or insufficiently distinguished candidates can produce an ambiguous result. `mind.perception.sounds_at(episode)` returns the actual acoustic vectors retained at or linked to that occurrence. `audio_from_image(frame)` first resolves the familiar visual cue and returns linked vectors for a unique visual match. These are encoded acoustic states. The appropriate independently qualified decoder is required for waveform reconstruction.

`recall_audio_sequence` uses four distinct acoustic encounters and their actual clock relationships, with the referenced encounter time for paired evidence and the occurrence's own time for independent evidence. Its `path` reports the associated common ordinals and `acoustic_path` identifies the acoustic evidence. These operations leave the retained Memory intact. An accepted query can select work using the `install` argument. Encoder configuration is preserved in the visual checkpoint, and acoustic members and links are stored once in the common Memory.

For track movement, `TrackMotion(mind).remember(motion, tracks, before, after, episode=...)` retains separate encoded motion, command and position members. With measured feedback it also retains the final position and actual displacement. Omitting `after` preserves an attempt with unavailable feedback. An optional `episode` links the movement to an exact earlier encounter. `movement(motion, episode=...)` or `movement(motion, displacement=...)` derives a candidate command from applicable recorded transitions and reports the actual common occurrence ordinal. The supplied motor representation and decision policy determine eligibility. Evidence from failed and successful attempts remains available for further review. `cliste.core.action_effects` also supplies general measured-effect mean prediction and bundled transformation cleanup from explicit supporting observations and offered actions. Both return the actual supporting occurrence ordinals.

The teaching workspace retains directed lessons and signed grounding examples in the same Mind's Memory. A directed lesson stores its actual source and target cues, with exact references to their earlier visual encounters. A signed example retains the encoded word form and regional vectors with their supplied polarity. Learning operations read those examples through validated occurrence references. The workspace persists lesson interpretation, active or revoked status and associated provenance alongside the learner checkpoint. Revocation changes the learning operation's use of an example while preserving its retained evidence. The original visual cards and their annotations remain workspace assets. Saved lesson cues and grounding vectors can be read independently of the original card pixels or reader model.

The `cliste native` CLI offers `enable-audio`, `observe-audio`, `remember-audio`, `query-audio`, `query-audio-sequence` and `audio-from-episode`. The last command exports the retained acoustic vectors and encoder identity to a tensor file. The optional render argument on an accepted audio query produces an image when the selected encounter has a visual envelope.

For archived packed visual records, `PackedArchive.load(path)` opens a validated read-only archive, and `iter_packed_members(archive, indices=None)` reads retained member sequences and their overview projections by source ordinal. These records may lack a chronological clock, in which case admission can use newly encountered times or supply independently retained historical times. `PackedPerceptCodec` prepares and reconstructs individual records for common Memory admission. Predictor-backed records use a canonical CPU reconstruction. When importing through an accelerator reader, the adapter checks that its reconstructed coordinates match the canonical result and rejects unequal representations.

## Contextual co-occurrence learning

`cliste.core.cooccurrence.CooccurrenceLearner` admits content vectors and caller-supplied indexed features to a common `Memory`. Supply the content producer SHA-256, the feature namespace SHA-256, and a feature count. Each appended content vector is an actual member and projection of an encounter. Its present features have individual generated vector identities in the declared feature namespace. The optional `memory` argument attaches the learner to an existing compatible history, including one containing other types of encounter.

`append(episode_keys, contents, incidence, ticks=...)` accepts finite complex64 content rows and a Boolean incidence matrix. Reusing a source key is rejected. Use `read_view()` to capture the eligible retained members and their derived statistics together. Its `query(feature_ids, mode=...)` returns bundled vectors, support by feature, effective occurrence counts and maximum occurrence weights. `direct` uses centered occurrence means, `company` incorporates learned feature co-occurrence, and `context` weights actual matching occurrences by other supplied query features. Source keys and update boundaries preserve acquisition receipts. Saving the learner embeds one common Memory checkpoint. A read view holds temporary decoded numerical arrays; the checkpoint stores the actual members and receipts.

The caller assigns meaning to feature positions using stable acquired form indices or other compatible declared features. These operations query unordered feature sets.

## Integration considerations

- Keep one memory instance for a continuing history and save it at appropriate application boundaries.
- Use compatible codecs for observations and queries. The memory can retrieve encoded similarity without requiring a modality label.
- Retain all relevant ties or allow the application to abstain. A returned occurrence is associative evidence, and its members may need further evaluation.
- For model-backed signals, keep the corresponding encoder and decoder parameters available separately.
