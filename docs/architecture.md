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

`Mind` builds on the same memory and temporal context. It maintains appearances, units, beliefs, and replay state. Episodic replay uses encoded encounter traces. A multipart trace is constructed from its members for replay calculations while the intact membership remains available for recall.

An independent `Memory` checkpoint stores the associative states, membership, times, clock and generator state. A full `Mind` snapshot additionally preserves its application learning state. Attaching a new `Mind` to an existing memory retains that history but initializes separate learning structures. See [the memory guide](memory.md#save-and-reopen) for how to select a checkpoint type.

## Runtime and representations

The application also contains native and perceptual memory interfaces, including representations whose geometry and persistence differ from the independent `Memory` format. Saved states and codec parameters must match their reader. For model-backed reconstruction, the same learned parameters must be available where encoding and decoding occur. The [codec guide](codecs.md) describes the maintained signal interfaces.
