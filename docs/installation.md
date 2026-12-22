# Installation

Cliste shares one source tree between the full application and independent library distributions. It requires Python 3.12. The full application also requires PyTorch 2.8, NumPy, PyAV, Pillow, FastAPI, Uvicorn and NetworkX. Use the checked-in Poetry lock for the development environment.

## Full application

From the repository root:

```sh
poetry env use python3.12
poetry check --lock
poetry install
poetry run cliste --help
poetry run pytest
```

The full application includes the CLI, viewer, core and codec implementations, native memory routines and reusable training utilities. Use `--device cpu` for CPU-only application commands where the CLI supports device selection. CUDA commands require a compatible driver, device and PyTorch installation.

## Component libraries

The builder packages two independent component distributions from the same source revision. The components share the `cliste` Python namespace. Each wheel owns a different module set.

| Distribution | Dependencies and responsibilities |
| --- | --- |
| `cliste-core` | PyTorch `>=2.7.1,<2.9` and NumPy `>=1.26.4,<3`. Vector operations, intact memory, temporal context and core learning/replay primitives. |
| `cliste-codecs` | Matching `cliste-core` version. Signal encoders and decoders. The `video` extra installs PyAV for video-file input. |

The builder uses Poetry to create each wheel. Run it from the repository root with the Python and Poetry executables available.

```sh
poetry run python libraries/build.py
```

For an independent core consumer, create a fresh Python environment and install the generated wheel. Then install the matching codec wheel if the consumer needs signal representations.

```sh
python3.12 -m venv .venv-consumer
source .venv-consumer/bin/activate
python -m pip install dist/libraries/cliste_core-*.whl
python -m pip install dist/libraries/cliste_codecs-*.whl
python -m pip check
python -c 'from cliste.core import Memory; print(Memory().dim)'
```

Use the full application in a separate environment from the component wheels because their files overlap. Importing the core library does not start a network service or open a recorded dataset. The core distribution can be installed on its own and accepts encoded vectors directly.

## Optional inputs and assets

Direct vector memory and digital text encoding require no trained weights. Some vision and acoustic decoders require a compatible model or calibration. Supply the files explicitly and verify that their encoding is compatible with the vectors already stored. The repository does not include model checkpoints, external recordings or datasets.
