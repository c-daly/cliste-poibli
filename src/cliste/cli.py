"""Cliste command line for memory, learning, intake, recall and inspection."""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import os
import pickle
import shlex
import shutil
import signal as signal
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw

from cliste.interrupts import _Interrupts
from cliste.core import snapshot
from cliste.core.associate import NothingToRecall, associate, associate_text
from cliste.viewer.derived_graph import build
from cliste.codecs.frames import ClipError, load_clip, patches, picture
from cliste.core.givens import BASELINES, BROUGHT_BASES, DISTINCTIVENESS_BY, REPLAY_SCORES, Givens
from cliste.codecs.innate import Innate, file_sha256
from cliste.core.mind import Mind
from cliste.core.text import letters_of, text_of
from cliste.life.media import (
    IMAGE_SUFFIXES,
    AnnotatedImage,
    MediaError,
    annotated_images,
    image_patches,
    read_annotations,
)
from cliste.life.runner import Life
from cliste.observer import history
from cliste.observer.log import ObserverLog


def default_home() -> Path:
    return Path(os.environ.get("CLISTE_HOME", Path.home() / ".cliste"))


def _device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available")
    return name


def _size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.iterdir() if f.is_file()) / 1e6


def _check_keep(args: argparse.Namespace) -> None:
    if getattr(args, "keep", 1) < 1:
        raise ValueError("--keep must be at least 1")
    if getattr(args, "renders", 0) < 0:
        raise ValueError("--renders must be at least 0")


def _surviving_snapshot(home: Path, life: Life, loaded: str) -> tuple[str, int]:
    """The name and age of the newest snapshot known to be whole after a forced stop: the last one
    this run wrote, else the one Cliste was loaded from (not LATEST, which load may have skipped).
    """
    name = life.last_snapshot or loaded
    manifest = json.loads((Path(home) / "snapshots" / name / "manifest.json").read_text())
    return name, int(manifest["episodes"])


def _continue_command(args: argparse.Namespace, index: int) -> str:
    """The live command that carries on from an arranged index, as the user would type it."""
    parts = ["cliste", "--home", str(args.home), "live", str(args.folder)]
    if args.shuffle is not None:
        parts += ["--shuffle", str(args.shuffle)]
    if args.until < 1.0:
        parts += ["--until", str(args.until)]
    parts += ["--start-index", str(index)]
    return "  i.e. " + " ".join(shlex.quote(p) for p in parts)


def _arrange(images: list[AnnotatedImage], shuffle: int | None) -> list[AnnotatedImage]:
    if shuffle is None:
        return list(images)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(shuffle))
    return [images[i] for i in order.tolist()]


def _portion(images: list[AnnotatedImage], start: float, until: float) -> list[AnnotatedImage]:
    if not 0.0 <= start < until <= 1.0:
        raise ValueError("--from must be before --until, both within 0..1")
    return images[int(start * len(images)) : int(until * len(images))]


def _selection(
    ordered: list[AnnotatedImage], args: argparse.Namespace
) -> tuple[int, list[AnnotatedImage]]:
    """The photos to live through, and the index in the arranged list of the first of them.

    --from is a fraction of the arranged list; --start-index is an exact position in it (what a
    stopped life prints). They are two ways to say the same thing, so giving both is refused;
    --until still ends the selection either way.
    """
    n = len(ordered)
    if args.start_index is None:
        chosen = _portion(ordered, args.start, args.until)
        if not chosen:
            raise ValueError(f"--from {args.start} --until {args.until} selects no photos")
        return int(args.start * n), chosen
    if args.start > 0.0:
        raise ValueError("--start-index and --from both say where to start; give only one")
    if not 0 <= args.start_index <= n:
        raise ValueError(f"--start-index must be between 0 and {n}, got {args.start_index}")
    chosen = _portion(ordered, 0.0, args.until)[args.start_index :]
    if not chosen:
        raise ValueError(f"--start-index {args.start_index} --until {args.until} selects no photos")
    return args.start_index, chosen


def cmd_birth(args: argparse.Namespace) -> int:
    if args.perceptual is not None:
        return cmd_perceptual_birth(args)
    device = _device(args.device)
    if snapshot.exists(args.home):
        print(
            f"cliste: a mind already lives at {args.home}; refusing to overwrite it",
            file=sys.stderr,
        )
        return 1
    givens = Givens(seed=args.seed) if args.grey else Givens.colour(seed=args.seed)
    givens = dataclasses.replace(
        givens,
        grid=args.grid,
        word_space=args.word_space,
        belief_baseline=args.belief_baseline,
        distinctiveness_by=args.distinctiveness_by,
        replay_score=args.replay_score,
        brought_base=args.brought_base,
        second_fade=args.second_fade,
    )
    innate = None
    sha = None
    if args.innate is not None:
        try:
            sha = file_sha256(args.innate)
        except OSError as e:
            print(f"cliste: cannot read innate vision {args.innate}: {e}", file=sys.stderr)
            return 2
        try:
            givens = dataclasses.replace(
                givens, innate_vision="innate-vision.pt", innate_sha256=sha
            )
        except ValueError as e:
            print(f"cliste: {e}", file=sys.stderr)
            return 2
        try:  # the source is loaded before anything is written: a refused birth leaves nothing
            innate = Innate.load(args.innate, sha, device)
        except Exception as e:  # torch.load or load_state_dict: not Cliste's innate vision
            print(f"cliste: {args.innate} is not an innate vision: {e}", file=sys.stderr)
            return 2
        assert givens.innate_vision is not None
        home = Path(args.home)
        made = not home.exists()
        home.mkdir(parents=True, exist_ok=True)
        dest = home / givens.innate_vision
        shutil.copyfile(args.innate, dest)
        if file_sha256(dest) != sha:
            dest.unlink()
            if made:
                home.rmdir()
            print(f"cliste: the copy at {dest} differs from {args.innate}", file=sys.stderr)
            return 2
    mind = Mind.born(givens, device, innate=innate)
    path = snapshot.save(mind, args.home, graph_builder=build)
    ObserverLog(args.home).append(
        "birth",
        seed=args.seed,
        channels=givens.channels,
        innate=sha,
        word_space=args.word_space,
    )
    eyes = "greyscale" if args.grey else "colour"
    vision = f", innate vision {sha[:12]}" if sha is not None else ""
    spaces = ", a space ends a word" if args.word_space else ""
    print(f"born at {args.home} ({path.name}), seed {args.seed}, {eyes} eyes{vision}{spaces}")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    _check_keep(args)
    mind, loaded = snapshot.load_named(args.home, _device(args.device))
    photos, skipped = annotated_images(args.folder, suffixes=frozenset({".jpg", ".jpeg", ".png"}))
    if not photos:
        raise ValueError(f"no photos with descriptions in {args.folder}")
    ordered = _arrange(photos, args.shuffle)
    first, chosen = _selection(ordered, args)
    life = Life(
        mind,
        args.home,
        keep=args.keep,
        renders=args.renders,
        graph_builder=build,
        replay_mode=args.replay,
    )
    life.log.append(
        "run",
        command="live",
        folder=str(Path(args.folder).resolve()),
        shuffle=args.shuffle,
        start=args.start,
        start_index=args.start_index,
        until=args.until,
        photos=len(chosen),
        skipped=skipped,
    )
    done = unreadable = 0
    forced = False
    # Cliste's age -> the next arranged index, as of each photo completed: a snapshot holds Cliste
    # at some age, and this says where to continue from it (skipped photos move the index only)
    resume = {life.age: first}
    with _Interrupts() as stop:
        try:
            for p in chosen:
                if stop.asked:
                    break
                try:
                    life.photo(p.image, read_annotations(p))
                except MediaError as exc:  # nothing of it reached Cliste: skip it and go on
                    unreadable += 1
                    life.log.append("skipped", source=str(p.image), reason=str(exc))
                resume[life.age] = first + done + 1  # set before the count, so no photo is lost
                done += 1
            interrupted = done < len(chosen)
            path = life.end("interrupted" if interrupted else "finished")  # under the guard too
        except KeyboardInterrupt:  # not the guarded stop: a moment, or the save, was cut short
            forced = True
    if forced:
        name, age = _surviving_snapshot(args.home, life, loaded)
        life.finish("forced", age=age, snapshot=name)
        # a snapshot written inside the moment under way holds that moment too
        next_index = resume.get(age, first + done + 1)
        print(
            f"forced stop: not saved; newest snapshot {name} at age {age}; "
            f"continue with --start-index {next_index}\n{_continue_command(args, next_index)}"
        )
        return 130
    if interrupted:
        print(
            f"interrupted after {done} photos; continue with --start-index {first + done}\n"
            f"{_continue_command(args, first + done)}"
        )
        return 130
    print(
        f"lived {done - unreadable} photos ({skipped} without descriptions, "
        f"{unreadable} unreadable skipped); age {life.age}, "
        f"{mind.appearances.size} appearances, {mind.units.size} units "
        f"({path.name}, {_size_mb(path):.1f} MB)"
    )
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    _check_keep(args)
    if not 0.0 <= args.start < args.until <= 1.0:
        raise ValueError("--from must be before --until, both within 0..1")
    if args.every < 1 or args.passes < 1:
        raise ValueError("--every and --passes must be at least 1")
    mind, loaded = snapshot.load_named(args.home, _device(args.device))
    g = mind.givens
    clip = load_clip(args.clip, g.side, g.channels)
    pats = patches(clip.frames, g.grid, g.patch)
    lo, hi = int(args.start * len(pats)), int(args.until * len(pats))
    # pass p starts at the first frame >= lo that is p (mod every), so parts of a clip compose
    plan = [
        f for p in range(args.passes) for f in range(lo + (p - lo) % args.every, hi, args.every)
    ]
    if not plan:
        raise ValueError(
            f"--from {args.start} --until {args.until} selects no frames of {clip.name}"
        )
    life = Life(
        mind,
        args.home,
        keep=args.keep,
        renders=args.renders,
        graph_builder=build,
        replay_mode=args.replay,
    )
    life.log.append(
        "run",
        command="watch",
        clip=clip.name,
        start=args.start,
        until=args.until,
        every=args.every,
        passes=args.passes,
        frames=len(plan),
    )
    done = 0
    forced = False
    prev: int | None = None
    with _Interrupts() as stop:
        try:
            for f in plan:
                if stop.asked:
                    break
                if prev is None or f <= prev:  # a run, or a new pass, starts after a pause
                    ticks = g.photo_ticks
                else:  # the frames' own times, at Cliste's 10 ms tick
                    ticks = max(1, round((f - prev) * 1000 / (clip.fps * g.tick_ms)))
                life.frame(pats[f], clip.name, f, ticks)
                prev = f
                done += 1
            interrupted = done < len(plan)
            path = life.end("interrupted" if interrupted else "finished")  # under the guard too
        except KeyboardInterrupt:  # not the guarded stop: a moment, or the save, was cut short
            forced = True
    if forced:
        name, age = _surviving_snapshot(args.home, life, loaded)
        life.finish("forced", age=age, snapshot=name)
        print(f"forced stop: not saved; newest snapshot {name} at age {age}")
        return 130
    if interrupted:
        reached = f"frame {plan[done - 1]}" if done else "before its first frame"
        print(
            f"interrupted after {done} of {len(plan)} frames of {clip.name} "
            f"(reached {reached}); age {life.age}"
        )
        return 130
    print(
        f"watched {len(plan)} frames of {clip.name}; age {life.age}, "
        f"{mind.appearances.size} appearances ({path.name}, {_size_mb(path):.1f} MB)"
    )
    return 0


def cmd_sleep(args: argparse.Namespace) -> int:
    _check_keep(args)
    mind = snapshot.load(args.home, _device(args.device))
    if mind.episodes.size in history.ages(args.home):
        raise ValueError(f"Cliste already slept at age {mind.episodes.size}; live more first")
    life = Life(
        mind,
        args.home,
        keep=args.keep,
        renders=args.renders,
        graph_builder=build,
        replay_mode=args.replay,
    )
    life.log.append("run", command="sleep", keep=args.keep, renders=args.renders, age=life.age)
    report = life.sleep(scheduled=False)
    life.finish("finished")
    print(
        f"slept at age {life.age}: {report.joins_added} new units, {report.merges} merges, "
        f"{report.seconds:.1f} s"
    )
    return 0


def cmd_read(args: argparse.Namespace) -> int:
    _check_keep(args)
    if not 0.0 <= args.start < args.until <= 1.0:
        raise ValueError("--from must be before --until, both within 0..1")
    mind, loaded = snapshot.load_named(args.home, _device(args.device))
    path = Path(args.file).resolve()
    if mind.units.space is not None:  # a space ends a unit: Cliste's words, a space between them
        words = text_of(path.read_text(encoding="utf-8")).split()
        letters = " ".join(words[int(args.start * len(words)) : int(args.until * len(words))])
    else:
        words = [letters_of(w) for w in path.read_text(encoding="utf-8").split()]
        words = [w for w in words if w]
        letters = "".join(words)
        letters = letters[int(args.start * len(letters)) : int(args.until * len(letters))]
    if not letters:
        raise ValueError(f"no letters to read in {path} between --from and --until")
    n_letters = len(letters.replace(" ", ""))  # letters only, never the spaces between words
    life = Life(
        mind,
        args.home,
        keep=args.keep,
        renders=args.renders,
        graph_builder=build,
        replay_mode=args.replay,
    )
    life.log.append(
        "run",
        command="read",
        file=str(path),
        start=args.start,
        until=args.until,
        letters=n_letters,
    )
    forced = interrupted = False
    done = 0
    with _Interrupts() as stop:
        try:
            done = life.read(letters, str(path), stop=lambda: stop.asked)
            interrupted = stop.asked
            saved = life.end("interrupted" if interrupted else "finished")
        except KeyboardInterrupt:  # not the guarded stop: a moment, or the save, was cut short
            forced = True
    if forced:
        name, age = _surviving_snapshot(args.home, life, loaded)
        life.finish("forced", age=age, snapshot=name)
        print(f"forced stop: not saved; newest snapshot {name} at age {age}")
        return 130
    print(
        f"read {done} units ({n_letters} letters) of {path}; age {life.age}, "
        f"{mind.units.size} units ({saved.name}, {_size_mb(saved):.1f} MB)"
    )
    return 130 if interrupted else 0


def _rebuild(mind: Mind, home: Path, name: str, log: ObserverLog) -> tuple[dict, bytes]:
    """Build the graph and replace the two files; a failure closes the logged run as failed."""
    try:
        graph, atlas = build(mind)
        snapshot.write_graph(home, name, graph, atlas)
    except BaseException as exc:
        log.append("run_end", outcome="failed", age=mind.episodes.size, snapshot=name)
        if type(exc) is FileNotFoundError:  # NoMind and the like already have clear messages
            raise ValueError(f"snapshot {name} disappeared while its graph was written") from exc
        raise
    return graph, atlas


def cmd_graph(args: argparse.Namespace) -> int:
    """Rebuild the derived graph of one snapshot; Cliste's mind files, manifest and LATEST stay as
    they are. graph.json and atlas.png are replaced one after the other, so a viewer open at
    that moment should be reloaded (it also needs a reload to notice a rebuilt graph)."""
    device = _device(args.device)
    if args.snapshot is None:
        mind, name = snapshot.load_named(args.home, device)
    else:
        name = args.snapshot
        known = snapshot.complete_snapshots(args.home)
        if name not in known:
            have = ", ".join(known) if known else "none"
            raise ValueError(f"no complete snapshot named {name} at {args.home} (have: {have})")
        mind = snapshot.load_snapshot(args.home, name, device)
    log = ObserverLog(args.home)
    log.append("run", command="graph", snapshot=name, age=mind.episodes.size)
    graph, atlas = _rebuild(mind, args.home, name, log)
    log.append("run_end", outcome="finished", age=mind.episodes.size, snapshot=name)
    shown, links, support = len(graph["nodes"]), len(graph["edges"]), graph["min_support"]
    print(
        f"graph rebuilt for {name}: {shown} appearances shown, {links} links (min support {support})"
    )
    return 0


def _png(image: torch.Tensor, scale: int = 4) -> bytes:
    array = (image.clamp(0, 1).cpu().numpy() * 255).round().astype("uint8")
    picture_ = Image.fromarray(array)
    picture_ = picture_.resize(
        (array.shape[1] * scale, array.shape[0] * scale), Image.NEAREST  # type: ignore[attr-defined]
    )
    buffer = io.BytesIO()
    picture_.save(buffer, format="PNG")
    return buffer.getvalue()


def _print_recalled(home: Path, recalled: list[tuple[int, float]]) -> None:
    sources = ObserverLog(home).sources_by_row()
    for row, weight in recalled:
        event = sources.get(row, {})
        where = event.get("source", "?")
        if "frame" in event:
            where = f"{where} frame {event['frame']}"
        print(f"  recalled {where} (weight {weight:.3f})")


def cmd_play(args: argparse.Namespace) -> int:
    if not 0.0 < args.cue_share < 1.0:
        raise ValueError(f"--cue-share must be between 0 and 1 exclusive, got {args.cue_share}")
    mind = snapshot.load(args.home, _device(args.device))
    g = mind.givens
    if args.text is not None:
        response = associate_text(mind, args.text)
        Path(args.out).write_bytes(
            _png(picture(response.pixels.cpu(), g.grid, g.patch, g.channels))
        )
        print(f"read as: {' '.join(response.read)} -> {args.out}")
        _print_recalled(args.home, response.recalled)
        return 0
    if args.source is None:
        raise ValueError("give an image or a video to play with, or --text")
    source = Path(args.source)
    if source.suffix.lower() in IMAGE_SUFFIXES:
        frame = image_patches(source, g)
        label = str(source)
    else:
        clip = load_clip(source, g.side, g.channels)
        pats = patches(clip.frames, g.grid, g.patch)
        end = len(pats) / clip.fps
        if not 0.0 <= args.at <= end:
            raise ValueError(f"--at {args.at} is outside the clip, which lasts {end:.2f} seconds")
        t = min(len(pats) - 1, round(args.at * clip.fps))
        frame = pats[t]
        label = f"frame {t} of {clip.name}"
    gen = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(g.sensors, generator=gen)
    k = max(1, int(g.sensors * args.cue_share))
    cue, target = order[:k], order[k:]
    response = associate(mind, cue, frame[cue], targets=target, chain=args.chain)
    cue_only = torch.full_like(frame, 0.5)
    cue_only[cue] = frame[cue]
    answered = cue_only.clone()
    answered[target] = response.pixels.cpu()
    gap = torch.ones((g.side, 4) if g.channels == 1 else (g.side, 4, g.channels))
    strip = torch.cat(
        [
            picture(cue_only, g.grid, g.patch, g.channels),
            gap,
            picture(answered, g.grid, g.patch, g.channels),
            gap,
            picture(frame, g.grid, g.patch, g.channels),
        ],
        1,
    )
    Path(args.out).write_bytes(_png(strip))
    print(f"{label}: cue {k} patches -> {args.out}")
    print("  brings to mind: " + " ".join(name for name, _ in response.units))
    _print_recalled(args.home, response.recalled)
    for i, step_ in enumerate(response.chained, start=2):
        print(f"  pass {i} brings to mind: " + " ".join(n for n, _ in step_["units"]))
        _print_recalled(args.home, step_["recalled"])
    return 0


def _sheet(pics: torch.Tensor, labels: list[str], per_row: int = 8, scale: int = 2) -> bytes:
    side = pics.shape[1] * scale
    rows = (len(pics) + per_row - 1) // per_row
    sheet = Image.new("RGB", (min(len(pics), per_row) * side, rows * (side + 14)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (pic, label) in enumerate(zip(pics, labels)):
        r, c = divmod(i, per_row)
        tile = Image.fromarray((pic.clamp(0, 1).cpu().numpy() * 255).round().astype("uint8"))
        tile = tile.resize((side, side), Image.NEAREST)  # type: ignore[attr-defined]
        sheet.paste(tile, (c * side, r * (side + 14)))
        draw.text((c * side + 4, r * (side + 14) + side), label, fill="black")
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    return buffer.getvalue()


def cmd_paint_words(args: argparse.Namespace) -> int:
    mind = snapshot.load(args.home, _device(args.device))
    if mind.innate is None:
        raise ValueError("cannot paint units without an innate visual decoder")
    if args.n < 1:
        raise ValueError("--n must be at least 1")
    known = min(mind.beliefs.size, mind.units.size)
    spelled = mind.units.spellings(list(range(known)))
    z = mind.beliefs.distinctiveness().cpu()
    evidence = mind.beliefs.evidence().cpu()
    units = [i for i, spelling in enumerate(spelled) if spelling.strip() and float(evidence[i]) > 0]
    if not units:
        raise ValueError("no units with learned visual evidence")
    chosen = sorted(units, key=lambda i: -float(z[i]))[: args.n]
    pics = mind.paint_units(chosen)
    Path(args.out).write_bytes(_sheet(pics, [spelled[i] for i in chosen]))
    print(f"{len(chosen)} units painted -> {args.out}: " + " ".join(spelled[i] for i in chosen))
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    import socket

    import uvicorn

    from cliste.viewer.server import create_app

    with socket.socket() as probe:  # fail politely if the port is taken
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as uvicorn binds
        try:
            probe.bind(("127.0.0.1", args.port))
        except OSError as exc:
            print(f"cliste: cannot serve on port {args.port}: {exc}", file=sys.stderr)
            return 2
    uvicorn.run(create_app(Path(args.home)), host="127.0.0.1", port=args.port)
    return 0


def _perceptual_device(args: argparse.Namespace) -> str:
    from cliste.codecs.perception import configure_perceptual_execution

    configure_perceptual_execution()
    return _device(args.device)


def cmd_perceptual_birth(args: argparse.Namespace) -> int:
    from cliste.life import fixed_frame_snapshot as perceptual_snapshot
    from cliste.life.fixed_frame import fixed_frame
    from cliste.observer.log import record_saved

    incompatible = (
        args.innate is not None
        or args.grey
        or args.grid != 16
        or args.word_space
        or args.belief_baseline != BASELINES[0]
        or args.distinctiveness_by != DISTINCTIVENESS_BY[0]
        or args.replay_score != REPLAY_SCORES[0]
        or args.brought_base != BROUGHT_BASES[0]
        or args.second_fade != Givens().second_fade
    )
    if incompatible:
        raise ValueError("--perceptual cannot be combined with core vision or belief options")
    _check_keep(args)
    mind, name = perceptual_snapshot.birth(
        args.home,
        args.perceptual,
        seed=args.seed,
        device=_perceptual_device(args),
        keep=args.keep,
        max_batch=args.max_batch,
        workspace_mib=args.workspace_mib,
    )
    component = fixed_frame(mind)
    record_saved(
        args.home,
        name,
        "perceptual-birth",
        seed=args.seed,
        model_sha256=component.vision.checkpoint_sha256,
        dim=component.spec.dim,
    )
    print(f"Born perceptual life at {args.home}: D={component.spec.dim}, snapshot {name}")
    return 0


def _perceptual_life(args: argparse.Namespace):
    from cliste.life import fixed_frame_snapshot as perceptual_snapshot
    from cliste.life.perceptual import PerceptualLife

    _check_keep(args)
    mind, intake, name = perceptual_snapshot.load_bundle_named(
        args.home,
        device=_perceptual_device(args),
        max_batch=args.max_batch,
        workspace_mib=args.workspace_mib,
    )
    life = PerceptualLife(mind, args.home, keep=getattr(args, "keep", 3), intake=intake)
    life.last_snapshot = name
    return life


def cmd_see(args: argparse.Namespace) -> int:
    life = _perceptual_life(args)
    episode = life.see(args.image, ticks=args.ticks)
    print(f"Observed episode {episode}; saved {life.last_snapshot}")
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    life = _perceptual_life(args)
    life.recall(args.episode)
    print(f"Recalled episode {args.episode}; saved {life.last_snapshot}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    life = _perceptual_life(args)
    life.render(args.out)
    print(f"Rendered working state to {args.out}")
    return 0


def cmd_pause(args: argparse.Namespace) -> int:
    life = _perceptual_life(args)
    life.pause(args.ticks)
    print(
        f"Advanced {args.ticks} ticks; retained {life.mind.size} episodes; saved {life.last_snapshot}"
    )
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from cliste.life.intake import ingest

    life = _perceptual_life(args)

    def progress(receipt: dict[str, Any]) -> None:
        print(
            f"Observed batch {receipt['batch_index']}: episodes "
            f"{receipt['episodes'][0]}–{receipt['episodes'][-1]}",
            flush=True,
        )

    with _Interrupts() as stop:
        try:
            result = ingest(
                life,
                args.source,
                resume=args.resume,
                start_frame=args.start_frame,
                stop_frame=args.stop_frame,
                every=args.every,
                batch_size=args.batch_size,
                ticks=args.ticks,
                checkpoint_batches=args.checkpoint_batches,
                max_batches=args.max_batches,
                stop_requested=lambda: stop.asked,
                on_batch=progress,
            )
        except KeyboardInterrupt:
            from cliste.life import fixed_frame_snapshot as perceptual_snapshot

            # An interrupt can arrive after LATEST replacement but before save returns.
            # Resolve the complete published pair rather than trust our previous receipt.
            try:
                durable, cursor, name = perceptual_snapshot.load_bundle_named(
                    args.home,
                    device=life.mind.device,
                    max_batch=args.max_batch,
                    workspace_mib=args.workspace_mib,
                )
                position = "none" if cursor is None else str(cursor.next_ordinal)
                print(
                    f"Forced stop; durable snapshot {name}: {durable.size} episodes, "
                    f"next source ordinal {position}",
                    file=sys.stderr,
                )
            except (ValueError, OSError, snapshot.NoMind):
                print(
                    "Forced stop; durable position could not be verified. "
                    "Resume will load the latest intact snapshot.",
                    file=sys.stderr,
                )
            return 130
    print(
        f"Intake {result.status}: admitted {result.admitted}, retained {result.episodes}; "
        f"next source ordinal {result.next_ordinal}; saved {result.snapshot}"
    )
    if result.status == "paused":
        print(
            "Resume with: "
            + shlex.join(
                [
                    "cliste",
                    "--home",
                    str(args.home),
                    "--device",
                    args.device,
                    "ingest",
                    str(args.source),
                    "--resume",
                ]
            )
        )
    return 0


def cmd_utf8(args: argparse.Namespace) -> int:
    """Exercise the native digital boundary without rendering an image."""
    from cliste.codecs.text import read_utf8, utf8_vectors

    if args.vectors is not None:
        try:
            signals = torch.load(args.vectors, weights_only=True, map_location="cpu")
        except (EOFError, IndexError, RuntimeError, pickle.UnpicklingError) as exc:
            raise ValueError("unreadable digital vectors") from exc
        if (
            not isinstance(signals, torch.Tensor)
            or signals.ndim != 2
            or signals.shape[1] != Givens.dim
            or signals.layout != torch.strided
        ):
            raise ValueError(f"expected digital vectors of width {Givens.dim}")
    else:
        signals = utf8_vectors(args.file.read_bytes() if args.file else args.text)
    result = read_utf8(signals)
    if args.save:
        with args.save.open("xb") as output:
            torch.save(signals, output)
    sys.stdout.write(result)
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    """Use explicit snapshots so a continuing memory never overwrites a different life."""
    from cliste.core.memory import Memory
    from cliste.core.tensors import content_digest
    from cliste.core.vector_storage import State, VectorMember, state_digest
    from cliste.codecs.text import read_utf8, utf8_vectors

    operation = args.operation
    if (operation != "recall") != bool(args.save):
        raise ValueError("use --save for observe, goal and ask only")
    if (operation == "goal") != (args.after is not None):
        raise ValueError("only a goal requires --after TICKS")
    try:
        memory = Memory.load(args.load) if args.load else Memory()
        if args.vectors:
            rows = [torch.load(p, weights_only=True, map_location="cpu") for p in args.vectors]
            for row in rows:
                if (
                    not isinstance(row, torch.Tensor)
                    or row.layout != torch.strided
                    or row.dtype != torch.complex64
                    or row.ndim not in (1, 2)
                    or row.shape[-1] != memory.dim
                    or not row.numel()
                ):
                    raise ValueError(f"expected complex64 states of width {memory.dim}")
        else:
            rows = [utf8_vectors(part, dim=memory.dim) for part in args.text]
    except (EOFError, IndexError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError("unreadable memory or state file") from exc
    cues = torch.vstack(rows)
    if operation == "goal":
        if not rows or len(cues) != len(rows):
            raise ValueError("supply a single wanted state and one state per optional cue")
        found = memory.goal(cues[0], memory.future(args.after), *cues[1:])[None]
    elif operation == "observe":
        found = memory.observe(cues)[None]
    elif operation == "ask":
        _, found = memory.ask(cues)
    else:
        found = memory.lookup([cues])[0]

    def render(part: State) -> str | dict:
        if isinstance(part, VectorMember):
            return {
                "digest": state_digest(part),
                "representation": part.representation,
                "producer": part.producer,
                "width": part.width,
                "dtype": str(part.dtype),
            }
        try:
            return read_utf8(part[None])
        except ValueError:
            return {"digest": content_digest(part)}

    result = [[render(part) for part in memory.members(w)] for w in found]
    if args.save:
        memory.save(args.save)
    print(json.dumps(result, ensure_ascii=False))
    return 0


COMMANDS = {
    "birth": cmd_birth,
    "live": cmd_live,
    "watch": cmd_watch,
    "sleep": cmd_sleep,
    "read": cmd_read,
    "play": cmd_play,
    "paint-words": cmd_paint_words,
    "view": cmd_view,
    "graph": cmd_graph,
    "see": cmd_see,
    "recall": cmd_recall,
    "render": cmd_render,
    "ingest": cmd_ingest,
    "pause": cmd_pause,
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cliste", description="Cliste's vector memory research runtime."
    )
    p.add_argument(
        "--home", type=Path, default=default_home(), help="where Cliste's snapshots live"
    )
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    shared = argparse.ArgumentParser(add_help=False)  # the same flags, valid after the subcommand
    shared.add_argument("--home", type=Path, default=argparse.SUPPRESS)
    shared.add_argument("--device", default=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("native", help="packed visual memory (cliste native --help)")
    sub.add_parser("teach", help="interactive visual teaching workspace (cliste teach --help)")
    memory = sub.add_parser("memory", help="remember and recall intact states together")
    memory.add_argument("operation", choices=["observe", "recall", "ask", "goal"])
    memory.add_argument("--load", type=Path, help="continue a saved memory")
    memory.add_argument("--save", type=Path, help="new snapshot for every operation except recall")
    memory.add_argument(
        "--after", type=int, help="ticks ahead for a goal (wanted state, then optional cues)"
    )
    parts = memory.add_mutually_exclusive_group(required=True)
    parts.add_argument("--text", action="append", help="one digital part, repeat for more")
    parts.add_argument(
        "--vectors",
        type=Path,
        action="append",
        help="file of intact states, repeatable",
    )
    digital = sub.add_parser("utf8", help="read back direct UTF-8 through ordered vectors")
    source = digital.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="read a UTF-8 file, preserving line endings")
    source.add_argument("--text", help="read Unicode directly")
    source.add_argument("--vectors", type=Path, help="decode a saved tensor")
    digital.add_argument("--save", type=Path, help="write just the vectors to a new file")

    def perceptual_flags(parser_: argparse.ArgumentParser, *, saving: bool = True) -> None:
        parser_.add_argument(
            "--max-batch", type=int, default=4, help="maximum perceptual inference batch (1–4)"
        )
        parser_.add_argument(
            "--workspace-mib",
            type=int,
            default=256,
            help="nominal place-tensor workspace bound in MiB",
        )
        if saving:
            parser_.add_argument(
                "--keep", type=int, default=3, help="number of perceptual snapshots to retain"
            )

    def life_flags(parser_: argparse.ArgumentParser) -> None:
        parser_.add_argument(
            "--keep", type=int, default=snapshot.KEEP, help="how many newest snapshots to keep"
        )
        parser_.add_argument(
            "--renders", type=int, default=48, help="units pictured at each sleep (most distinct)"
        )
        mode = parser_.add_mutually_exclusive_group()
        mode.add_argument(
            "--no-replay",
            dest="replay",
            action="store_const",
            const="none",
            default="signals",
            help="consolidate without replay",
        )
        mode.add_argument(
            "--uniform-replay",
            dest="replay",
            action="store_const",
            const="uniform",
            help="replay from uniformly sampled times",
        )

    b = sub.add_parser("birth", parents=[shared], help="create an empty mind with its givens")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument(
        "--perceptual",
        type=Path,
        default=None,
        help="use fixed 64x64 image intake with a PatchSum checkpoint",
    )
    perceptual_flags(b)
    b.add_argument("--grey", action="store_true", help="greyscale eyes instead of colour")
    b.add_argument("--grid", type=int, default=16, help="sensors per side of Cliste's retina")
    b.add_argument(
        "--innate",
        type=Path,
        default=None,
        help="Cliste's innate vision: a weights file, copied into Cliste's home and checksum-guarded "
        "(default: none)",
    )
    b.add_argument("--word-space", action="store_true", help="a space ends a unit")
    b.add_argument("--belief-baseline", choices=BASELINES, default=BASELINES[0],
                   help="what a unit's meaning is measured against")  # fmt: skip
    b.add_argument("--distinctiveness-by", choices=DISTINCTIVENESS_BY,
                   default=DISTINCTIVENESS_BY[0], help="how a unit's distinctiveness is read")  # fmt: skip
    b.add_argument("--replay-score", choices=REPLAY_SCORES, default=REPLAY_SCORES[0],
                   help="what calls up old stretches in replay")  # fmt: skip
    b.add_argument("--brought-base", choices=BROUGHT_BASES, default=BROUGHT_BASES[0],
                   help="the average moment taken off a recalled blend once, or per moment held")  # fmt: skip
    b.add_argument("--second-fade", type=float, default=Givens().second_fade,
                   help="what second-hand beliefs keep at each sleep (1.0: no fade)")  # fmt: skip

    see = sub.add_parser("see", parents=[shared], help="retain an image in a perceptual life")
    see.add_argument("image", type=Path)
    see.add_argument("--ticks", type=int, default=None, help="elapsed ticks (default: 200)")
    perceptual_flags(see)
    recall = sub.add_parser("recall", parents=[shared], help="read an episode into working state")
    recall.add_argument(
        "--episode",
        type=int,
        required=True,
        help="stored episode ordinal; this is administrative readback",
    )
    perceptual_flags(recall)
    render = sub.add_parser("render", parents=[shared], help="paint perceptual working state")
    render.add_argument("--out", type=Path, required=True)
    perceptual_flags(render, saving=False)
    intake = sub.add_parser("ingest", parents=[shared], help="stream images or video into a life")
    intake.add_argument("source", type=Path)
    intake.add_argument("--resume", action="store_true", help="continue the saved source cursor")
    intake.add_argument("--start-frame", type=int)
    intake.add_argument("--stop-frame", type=int, help="exclusive decoded video frame boundary")
    intake.add_argument("--every", type=int, help="video frame stride (default: 1)")
    intake.add_argument("--batch-size", type=int, help="canonical batch size (default: up to 4)")
    intake.add_argument("--ticks", type=int, help="encounter ticks per image/frame (default: 200)")
    intake.add_argument("--checkpoint-batches", type=int, help="save interval (default: 8 batches)")
    intake.add_argument("--max-batches", type=int, help="stop after this many complete batches")
    perceptual_flags(intake)
    pause = sub.add_parser("pause", parents=[shared], help="advance context without new input")
    pause.add_argument("--ticks", type=int, required=True)
    perceptual_flags(pause)

    li = sub.add_parser("live", parents=[shared], help="live through photos with descriptions")
    li.add_argument("folder", type=Path)
    li.add_argument("--shuffle", type=int, default=None, help="shuffle the photos with this seed")
    li.add_argument("--from", dest="start", type=float, default=0.0)
    li.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="start at this exact position in the arranged photos (after --shuffle); instead of "
        "--from, as printed when a life is stopped",
    )
    li.add_argument("--until", type=float, default=1.0)
    life_flags(li)
    w = sub.add_parser("watch", parents=[shared], help="absorb a video into Cliste's mind")
    w.add_argument("clip", type=Path)
    w.add_argument("--passes", type=int, default=1)
    w.add_argument("--every", type=int, default=1)
    w.add_argument("--from", dest="start", type=float, default=0.0)
    w.add_argument("--until", type=float, default=1.0)
    life_flags(w)
    s = sub.add_parser("sleep", parents=[shared], help="put Cliste to sleep now")
    life_flags(s)
    rd = sub.add_parser("read", parents=[shared], help="read a plain-text file as a life")
    rd.add_argument("file", type=Path)
    rd.add_argument("--from", dest="start", type=float, default=0.0)
    rd.add_argument("--until", type=float, default=1.0)
    life_flags(rd)
    pl = sub.add_parser("play", parents=[shared], help="recall from a partial image or text cue")
    pl.add_argument("source", type=Path, nargs="?", default=None, help="an image or a video")
    pl.add_argument("--at", type=float, default=0.0, help="seconds into a video")
    pl.add_argument("--cue-share", type=float, default=0.25)
    pl.add_argument("--seed", type=int, default=1)
    pl.add_argument("--text", default=None, help="a text cue: the picture it brings to mind")
    pl.add_argument("--out", type=Path, default=Path("play.png"))
    pl.add_argument("--chain", type=int, default=1, help="passes of chained recall")
    pw = sub.add_parser(
        "paint-words", parents=[shared], help="paint learned units ranked by distinctiveness"
    )
    pw.add_argument("--out", type=Path, default=Path("words.png"))
    pw.add_argument("--n", type=int, default=16)
    v = sub.add_parser("view", parents=[shared], help="start the read-only viewer")
    v.add_argument("--port", type=int, default=8790)
    gr = sub.add_parser("graph", parents=[shared], help="rebuild the viewer graph of a snapshot")
    gr.add_argument("--snapshot", default=None, help="snapshot name (default: the newest)")
    return p


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] == "teach":
        from cliste.viewer.teaching import main as teaching_main

        try:
            return teaching_main(arguments[1:])
        except (ValueError, OSError) as exc:
            print(f"cliste teach: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            return 130
    if arguments and arguments[0] == "native":
        from cliste.life.visual.cli import main as native_main

        try:
            native_main(arguments[1:])
            return 0
        except (ValueError, OSError) as exc:
            print(f"cliste native: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("cliste native: interrupted", file=sys.stderr)
            return 130
    args = parser().parse_args(argv)
    try:
        if args.command == "utf8":
            return cmd_utf8(args)
        if args.command == "memory":
            return cmd_memory(args)
        kind = snapshot.home_kind(args.home)
        if kind == "mixed":
            raise ValueError("home mixes incompatible checkpoint types")
        if kind == "visual":
            raise ValueError("packed visual home. Use cliste native --home PATH")
        perceptual_commands = {"see", "ingest", "pause", "recall", "render"}
        if kind == "perceptual" and args.command not in {"birth", *perceptual_commands}:
            raise ValueError(
                f"{args.command} is a core command. Use ingest, see, pause, recall or render here"
            )
        if args.command in perceptual_commands and kind != "perceptual":
            raise ValueError("this command requires a perceptual life")
        from cliste.life.lock import home_lock

        guard = (
            home_lock(args.home, read_only=args.command == "render")
            if args.command in perceptual_commands
            else nullcontext()
        )
        with guard:
            return COMMANDS[args.command](args)
    except (ClipError, snapshot.NoMind, NothingToRecall, ValueError, OSError) as exc:
        print(f"cliste: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # outside a life (live and watch end themselves cleanly)
        print("cliste: interrupted", file=sys.stderr)
        return 130
