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
| `observe(parts, ticks=1)` | Admit one or more vectors as one occurrence and return its whole identity. |
| `parts(whole)` | Return the members of an exact whole identity, in order. |
| `nested(wholes)` | Open whole identities used directly as members of the supplied occurrences. |
| `lookup(questions, device="cpu", minimum=1-1e-6)` | Return matching whole identities for each question. Each question can contain one or more vectors. |
| `recall(cues, experiences=False, minimum=-1.0, tolerance=1e-6)` | Return all best-matching states, or whole identities when `experiences=True`. |
| `scores(cues, experiences=False)` | Return the full score matrix without selecting a winner. |
| `ask(cues, minimum=1-1e-6)` | Recall first, then record the question and its actual returned experiences. |
| `follow(answers, contexts, ...)` | Ask follow-up questions using the members of returned occurrences and the supplied context. |

Inputs must be finite `torch.complex64` tensors of shape `(2048,)` or `(n, 2048)`. A zero vector cannot act as a similarity cue because it has no direction. Invalid whole identities are rejected rather than silently substituted with similar vectors.

Returned tensors are copies. `memory.states`, `memory.wholes`, `memory.times`, and `memory.whole_at(row)` expose stored state, occurrence identities and aligned time rows for inspection.

## Represent a goal

```python
target = second
later = memory.future(5)
goal = memory.goal(target, later, rain)

assert torch.equal(memory.parts(goal)[0], target)
```

The goal records the target, a cue for a future time, and optional contextual state vectors. This operation does not advance the current clock by five ticks. The caller supplies the target and decides how any resulting association should influence subsequent behavior.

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

`Memory.save` writes a new file and refuses to overwrite an existing checkpoint. The saved representation includes vector storage, exact occurrence links, time rows, current clock and generator state. The loader verifies the format and content digest. It accepts schema 1 and schema 2 independent memory checkpoints. Schema 2 preserves extra temporal settings when required. A standalone checkpoint does not include unrelated codec weights or data used to configure an external application.

For a full `Mind`, use the snapshot module:

```python
from cliste.core import Mind, snapshot

mind = Mind.from_memory(memory)
with TemporaryDirectory() as home:
    snapshot.save(mind, Path(home))
    resumed = snapshot.load(Path(home))
    assert torch.equal(resumed.memory.parts(first), memory.parts(first))
```

`Mind.from_memory` uses the supplied memory without re-recording its occurrences. Loading a full Mind snapshot also restores its saved learning state. The snapshot writer retains a bounded number of complete snapshots in its home directory, with a configurable `keep` argument. Historical formats can differ in width and representation, so use the matching reader and preserve a copy of the original when trying a conversion.

## Integration considerations

- Keep one memory instance for a continuing history and save it at appropriate application boundaries.
- Use compatible codecs for observations and queries. The memory can retrieve encoded similarity without requiring a modality label.
- Retain all relevant ties or allow the application to abstain. A returned occurrence is associative evidence, and its members may need further evaluation.
- For model-backed signals, keep the corresponding encoder and decoder parameters available separately.
