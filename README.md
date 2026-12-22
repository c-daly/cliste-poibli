# Cliste

Cliste is a Python research library and application for investigating cognition through vector symbolic representations (VSA). It represents experiences as collections of encoded states, associates those states with occurrences and temporal context, and retrieves earlier experiences from partial or combined cues.

An observation can include sensory input, digital text, a movement, a time cue, or a reference to an earlier experience. The memory engine operates on vectors. Separate codecs handle the representation of particular signals. Applications decide which observations to admit, when to consult memory, and how to use the returned evidence.

## Install from source

Requires Python 3.12 and Poetry. The full application uses PyTorch 2.8, supports CPU execution, and can use CUDA with a compatible local PyTorch installation.

```sh
poetry env use python3.12
poetry install
poetry run cliste --help
```

For a Python application that needs only vector memory, [build and install the component libraries](docs/installation.md). The `cliste-core` library works independently of the CLI, viewer and sensory codecs.

## Quick start

```python
import torch
from cliste.core import Memory

memory = Memory(seed=7)
generator = torch.Generator().manual_seed(12)

cue, first, second = torch.randn(
    (3, memory.dim), dtype=torch.complex64, generator=generator
)
whole_a = memory.observe(torch.stack((cue, first)))
whole_b = memory.observe(torch.stack((cue, second)))

matches = memory.lookup([cue])[0]
assert len(matches) == 2
assert torch.equal(memory.parts(whole_a), torch.stack((cue, first)))
assert torch.equal(memory.lookup([first])[0][0], whole_a)
```

Each admission creates a distinct whole identity. In the example, the same cue retrieves both experiences, while the more specific cue retrieves the first one. The returned identities allow the caller to inspect each experience's original members.

## Documentation

| Guide | Contents |
| --- | --- |
| [Installation](docs/installation.md) | Full application, separate wheels, dependencies and verification |
| [Architecture](docs/architecture.md) | Vector states, occurrence membership, similarity, and temporal context |
| [Memory API](docs/memory.md) | Record, recall, inspect, represent goals, and save a continuing history |
| [Codecs](docs/codecs.md) | Digital text, images, sound, planar scans, and movement representations |
| [Command line](docs/cli.md) | Independent memory files, text encoding, and application help |

## Research scope

Cliste provides mechanisms for associative and temporal memory, replay, encoding and memory continuation. It is a research implementation. Retrieval and reconstruction depend on the supplied representations, and successful recall does not by itself establish understanding, generalization or reliable action selection. The caller remains responsible for evaluating recalled evidence and deciding whether to act.

Run the included package tests with `poetry run pytest`. Trained checkpoints, recordings, and study datasets are supplied separately when a feature requires them.

## License

Cliste is distributed under the [MIT License](LICENSE).
