# Command-line interface

Install the full application with `poetry install` before using the `cliste` command. Run the commands from the repository root with `poetry run` to use the installed environment.

## Independent memory files

Each writing operation creates a new checkpoint. The `--load` argument continues an existing memory. These examples use short, supplied digital text, which the CLI encodes into ordinary state vectors.

```sh
poetry run cliste memory observe --text rain --text garden --save first.pt
poetry run cliste memory observe --load first.pt --text rain --text street --save second.pt
poetry run cliste memory recall --load second.pt --text rain
poetry run cliste memory goal --load second.pt --text garden --after 5 --save goal.pt
```

Recall prints a JSON list of matching experiences and their members. The CLI renders compatible text vectors as text, uses content digests for other ordinary states, and includes coordinate-space, producer, width and precision information alongside the digest of explicitly represented members. Observe, ask and goal require a new `--save` destination. Recall is read-only. New CLI memories use the default width. When continuing a declared-width memory created through the API, text uses that memory's width where the text codec supports it. `--vectors path.pt` accepts a file containing one or more finite `complex64` vectors of the memory width instead of `--text`.

## Digital text readback

```sh
poetry run cliste utf8 --text "A remembered observation."
poetry run cliste utf8 --text "A remembered observation." --save text.pt
poetry run cliste utf8 --vectors text.pt
```

`utf8` encodes supplied text and reads it back through its positional codebook. This uses a fixed digital representation and does not require a learned language model.

## Full application interfaces

```sh
poetry run cliste --help
poetry run cliste native --help
poetry run cliste teach --help
poetry run cliste view --help
```

The full application includes native visual memory operations, an interactive teaching interface, and a viewer for saved experiences. Commands that depend on learned codecs or existing state require compatible files or a home directory. For application commands that expose `--home`, this specifies where snapshots are stored. Commands that expose `--device` accept `auto`, `cpu` or `cuda`.

Use each command's help for the required inputs. The [memory API](memory.md) is the direct integration interface when a host application already constructs its own state vectors.
