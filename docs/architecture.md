# Architecture and representation

Cliste separates the representation of a signal from the storage and retrieval of experience. Codecs turn inputs into vectors. Core memory admits those vectors, stores their occurrence relationships, and compares them with cues. A caller opens retrieved experiences and interprets their members in the context of its application.

```mermaid
flowchart LR
    A[Signal or supplied vector] --> B[Matching codec, if needed]
    B --> C[Encoded state vectors]
    C --> D[Memory admission]
    D --> E[Stored states and whole identities]
    D --> F[Temporal context]
    G[Encoded cue] --> H[Similarity and membership lookup]
    E --> H
    H --> I[Matching whole identities]
    I --> J[Original members]
```

## Vector space

The maintained independent `Memory` interface uses finite, strided, `torch.complex64` vectors with 2,048 coordinates. The last tensor axis is the vector dimension. One vector can be supplied directly, and multiple vectors can be supplied as rows of a matrix. Stored vectors retain their original CPU bits. Similarity calculations can use the input device for dense computation and return CPU results.

The [`vsa`](../src/cliste/core/vsa.py) module includes elementwise complex binding and conjugate unbinding with unitary keys, superposition, and coordinate keys generated from real-valued coordinates and frequencies. Vectors must have compatible shapes, devices and numerical representations for these operations. Codecs determine the relationship between vector geometry and the input signal.

## Occurrences and membership

Each call to `Memory.observe` admits an encounter and assigns a distinct whole identity. The identity links to the ordered sequence of its actual constituent states. Byte-identical vectors share storage. Repeated admission of identical content still creates separate occurrences. Existing whole identities can themselves be members of later occurrences.

Memory can return a whole identity and open its original members using exact identity. It can also compare a cue to the complete vector bank. Core storage has no required set of sensors or predefined categories. Modality conventions and their semantic interpretation belong at the boundary.

## Associative recall

The similarity primitive uses the real component of a normalized complex inner product. `Memory.scores` compares each cue with stored vectors. For experience-level lookup, it uses the best score among a whole identity and its members for each cue, then averages the cue scores to rank occurrences. Member repetition therefore does not multiply its vote. The order in which parts were stored remains available when the occurrence is opened.

`Memory.recall` and `Memory.lookup` return all equally good matches within a tolerance, subject to a minimum similarity. Low-confidence interpretation, competing matches and decisions about what to do next are external responsibilities. `Memory.lookup` defaults to near-exact similarity, whereas `recall` permits explicitly selected lower thresholds.

## Temporal context and goals

Memory maintains a live `Context` and an aligned sequence of time vectors, one per occurrence. Its clock encodes intervals in complex-valued frequency bands at different time scales. `observe` advances time by the supplied number of ticks. `future` creates a cue for a later tick without advancing the live clock.

`Memory.goal` represents a desired state and a future time as an ordinary experience. Other context vectors can be included. It records a goal at the present tick. It does not execute an action or determine whether a desired state has been reached.

The [`TemporalStateCodec`](../src/cliste/core/temporal_state.py) provides a role-qualified time constituent in the ordinary vector space and clock/content packing operations. The default memory and replay checkpoint still stores aligned time rows separately.

## Learning and replay

`Mind` owns the continuing memory, temporal context, and working state. Its ordinary replay learning component maintains appearances, units, beliefs, and learned description revisions. Episodic replay uses encoded encounter traces. A multipart trace can be constructed from its members for replay calculations or use an explicitly retained projection, while the intact membership remains available for recall. Ordinary acquisition retains encoded regional evidence, source envelopes, innate scene vectors and ordered description vectors alongside its replay projection in the shared Memory. Reconsolidation preserves the original descriptions and links each learned revision to its actual source member.

The shared [working-state lifecycle](../src/cliste/core/working.py) manages explicit selection, hold/release, construction provenance and bounded undo history. Codec-specific operations supply their content and validate the meaning of each operation.

The [pattern bank](../src/cliste/core/patterns.py) stores acquired vector exemplars with stable handles. Callers supply the comparison roles and acquisition policy. Matching uses full-vector cosine similarity and bounded top-two ranking. Prospective acquisition can fork the active bank, and compact tensor checkpoints restore its acquired exemplars and role indices with validation. Native visual feature acquisition and arrangements use this shared bank.

An independent `Memory` checkpoint stores the associative states, membership, times, clock and generator state. A full `Mind` snapshot additionally preserves its application learning state. Attaching a new `Mind` to an existing memory retains that history but initializes separate learning structures. See [the memory guide](memory.md#save-and-reopen) for how to select a checkpoint type.

## Runtime and representations

The installed package separates common history and learning under `cliste.core`, signal representations and reusable encoding operations under `cliste.codecs`, and configured acquisition, recall, media, persistence and teaching under `cliste.life`. Regional visual coordination is grouped in `cliste.life.visual`. The full application includes the CLI and viewer; embedded core and codec distributions expose their own modules independently.

`create_visual_mind(codec)` configures the common `Mind` with a visual perception component. That component prepares acquisitions and learning updates and provides visual search, reconstruction, and operation validation. The Mind admits the encoded geometry and regional constituents to its actual Memory, advances its clock, and maintains the working selection. Generic encoded experience can be admitted to the same history. The visual reader identifies its eligible encounters while retaining the actual occurrence ordinals. Planar scan and acoustic lookup use derived views of actual encoded sensory members and their optional exact earlier encounter references. Acoustic sequence paths are derived from the retained occurrence clocks and their actual supporting members. The track-motion boundary uses the same common history to retain and recover observed states, commands and available measured effects. Teaching and grounding operations retain their encoded examples in common Memory and own the rules that interpret or revise their influence. Visual checkpoint restoration reopens the same kind of Mind with its mixed retained history, codec configurations and learned visual parameters. The teaching workspace also restores its associated learning metadata and validates the lesson references.

`create_perceptual_mind(vision)` configures a common `Mind` for the frozen 64 × 64 PatchSum visual codec. Each frame is retained as an exact complex128 vector member selected as its encounter projection. The codec provides raw readback and rendering through `fixed_frame(mind)`. The Mind owns acquisition, the clock, explicit recall, hold and release. Perceptual checkpoints preserve the common Memory and working selection together with the frozen model identity. Historical fixed-frame snapshots can be reopened through this runtime.

For model-backed reconstruction, the same learned parameters must be available where encoding and decoding occur. The [codec guide](codecs.md) describes the maintained signal interfaces.
