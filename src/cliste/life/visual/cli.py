"""Durable native-resolution intake and recall, with packed visual checkpoints."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from cliste.interrupts import _Interrupts
from cliste.codecs.perception import configure_perceptual_execution
from cliste.life.lock import home_lock
from cliste.life.media import write_image
from cliste.life.visual import persistence
from cliste.life.media import load_native_image as load_image
from cliste.core.tensors import tensor_bytes
from cliste.life.visual.runtime import NativeLife, ingest, _outside


def _parser():
    parser = argparse.ArgumentParser(prog="cliste native", description=__doc__)
    parser.add_argument("--home", type=Path, required=True, help="separately versioned native life")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "cuda:0"))
    parser.add_argument("--keep", type=int, default=3, help="retained atomic snapshots")
    sub = parser.add_subparsers(dest="command", required=True)
    birth = sub.add_parser(
        "birth", help="create a new native life from a verified frozen checkpoint"
    )
    birth.add_argument("checkpoint", type=Path)
    birth.add_argument("--sha256", required=True)
    birth.add_argument("--seed", type=int, default=1)
    birth.add_argument("--max-patterns", type=int, default=512)
    birth.add_argument("--score-threshold", type=float, default=0.40)
    birth.add_argument("--margin-threshold", type=float, default=0.02)
    imported = sub.add_parser("import-state", help="import a state into a separate new native home")
    imported.add_argument("checkpoint", type=Path)
    imported.add_argument("state", type=Path)
    imported.add_argument("--sha256", required=True, help="expected checkpoint SHA-256")
    fork = sub.add_parser("fork", help="copy this life into a separate home")
    fork.add_argument("destination", type=Path)
    trial = sub.add_parser(
        "fork-codec-trial", help="fork an explicit isolated two-codec experimental life"
    )
    trial.add_argument("destination", type=Path)
    trial.add_argument("checkpoint", type=Path)
    trial.add_argument("--sha256", required=True)
    trial.add_argument("--manifest", type=Path, required=True)
    trial.add_argument("--active", choices=("original", "candidate"), default="candidate")
    switch = sub.add_parser(
        "switch-acquisition", help="select a retained trial encoder without rewriting memories"
    )
    switch.add_argument("active", choices=("original", "candidate"))
    sub.add_parser("hold", help="preserve working content while new observations enter memory")
    sub.add_parser("release", help="let subsequent observations replace working content")
    _sensor_arguments(sub)
    _working_arguments(sub)
    intake = sub.add_parser("ingest", help="admit native image/folder/video with durable resume")
    intake.add_argument("source", type=Path)
    intake.add_argument("--resume", action="store_true")
    for flag in (
        "start-frame",
        "stop-frame",
        "every",
        "batch-size",
        "ticks",
        "checkpoint-batches",
        "max-batches",
    ):
        intake.add_argument("--" + flag, type=int)
    _query_arguments(sub)
    _scene_arguments(sub)
    recall = sub.add_parser(
        "recall", help="explicit administrative episode readback, not partial recall"
    )
    recall.add_argument("episode", type=int)
    for name, help_text in (
        ("step", "recall the nearest earlier/later retained temporal context"),
        ("replay", "walk a bounded sequence through retained temporal contexts"),
    ):
        temporal = sub.add_parser(name, help=help_text)
        temporal.add_argument("direction", choices=("earlier", "later"))
        if name == "replay":
            temporal.add_argument("steps", type=int)
        temporal.add_argument("--reference", choices=("working", "now"), default="working")
        temporal.add_argument("--horizon-ticks", type=int, default=20_000)
        temporal.add_argument("--max-comparisons", type=int, default=4_000_000)
        temporal.add_argument("--render", type=Path, help="render final selected content")
    pause = sub.add_parser("pause", help="advance temporal context without an observation")
    pause.add_argument("ticks", type=int)
    render = sub.add_parser("render", help="render retained working vectors without source media")
    render.add_argument("output", type=Path)
    sub.add_parser(
        "status", aliases=["inspect"], help="inspect persisted state and acquisition progress"
    )
    return parser


def _sensor_arguments(sub):
    audio_enable = sub.add_parser("enable-audio", help="enable experimental fixed audio encoding")
    audio_enable.add_argument("configuration", type=Path, help="registered calibration JSON")
    audio_remember = sub.add_parser(
        "remember-audio", help="pair one sound with a retained visual encounter"
    )
    audio_remember.add_argument(
        "wave",
        type=Path,
        help="16 kHz mono PCM16: 0.5 s event, or 1.5 s including context for schema-2 audio",
    )
    audio_remember.add_argument("episode", type=int)
    audio_observe = sub.add_parser("observe-audio", help="admit a standalone acoustic encounter")
    audio_observe.add_argument("wave", type=Path, help="registered encoder's 16 kHz mono WAV input")
    audio_observe.add_argument("--ticks", type=int, help="elapsed clock ticks")
    audio_read = sub.add_parser(
        "audio-from-episode", help="export actual acoustic vectors at or linked to an encounter"
    )
    audio_read.add_argument("episode", type=int)
    audio_read.add_argument("output", type=Path, help="destination tensor checkpoint")
    laser_save = sub.add_parser(
        "remember-lidar", help="pair a metric planar scan with a visual episode"
    )
    laser_save.add_argument("scan", type=Path)
    laser_save.add_argument("episode", type=int)
    laser_observe = sub.add_parser("observe-lidar", help="admit a standalone planar scan encounter")
    laser_observe.add_argument("scan", type=Path)
    laser_observe.add_argument("--ticks", type=int, help="elapsed clock ticks")
    laser_query = sub.add_parser("query-lidar", help="recall an episode from an enrolled scan")
    laser_query.add_argument("scan", type=Path)
    laser_query.add_argument("--render", type=Path, help="save the recalled picture")
    laser_read = sub.add_parser(
        "lidar-from-image", help="decode the scan paired with a familiar picture"
    )
    laser_read.add_argument("image", type=Path)
    laser_episode = sub.add_parser("lidar-from-episode", help="decode a retained or linked scan")
    laser_episode.add_argument("episode", type=int)
    audio_query = sub.add_parser("query-audio", help="experimental sound-cued native visual recall")
    audio_query.add_argument("wave", type=Path)
    audio_query.add_argument(
        "--render", type=Path, help="decode an accepted retained visual memory"
    )
    sequence = sub.add_parser(
        "query-audio-sequence", help="experimental temporal sound recognition"
    )
    sequence.add_argument("wave", type=Path, help="2.08 seconds of mono 16 kHz PCM16")
    sequence.add_argument(
        "--policy", type=Path, required=True, help="registered sequence policy JSON"
    )
    sequence.add_argument("--render", type=Path, help="decode accepted final visual content")


def _working_arguments(sub):
    edit = sub.add_parser("exchange", help="exchange supplied feature positions in current work")
    edit.add_argument("region", type=int)
    edit.add_argument("slots", type=int, nargs=2)
    choice = edit.add_mutually_exclusive_group(required=True)
    choice.add_argument("--handles", type=int, nargs=2, help="explicit acquired pattern IDs")
    choice.add_argument(
        "--readout", type=Path, help="compatible native difference-readout artifact"
    )
    overlay = sub.add_parser("blend", help="overlay current work with one retained episode")
    overlay.add_argument("episode", type=int)
    overlay.add_argument("weight", type=float, help="contribution of the retained episode, 0..1")
    transfer = sub.add_parser(
        "transfer-region", help="copy an aligned retained feature rectangle into current work"
    )
    transfer.add_argument("source_episode", type=int, help="explicit retained source selection")
    transfer.add_argument(
        "--source-box", type=int, nargs=4, required=True, metavar=("Y", "X", "H", "W")
    )
    transfer.add_argument(
        "--destination-origin", type=int, nargs=2, required=True, metavar=("Y", "X")
    )
    transfer.add_argument("--readout", type=Path, required=True)
    for operation in (edit, overlay, transfer):
        operation.add_argument("--history-limit", type=int, default=16)
        operation.add_argument("--max-history-bytes", type=int, default=512 * 1024**2)
    sub.add_parser("undo", help="restore actual working vectors saved before the last operation")
    binding = sub.add_parser(
        "bind-readout", help="bind historical learned weights to this codec and original bank"
    )
    binding.add_argument("source", type=Path)
    binding.add_argument("output", type=Path)


def _query_arguments(sub):
    query = sub.add_parser(
        "query", help="recall from presented 80x80 RGB and a binary visibility PNG"
    )
    query.add_argument("presented", type=Path)
    query.add_argument("mask", type=Path)
    query.add_argument("--cleanup", choices=("none", "acquired"), default="none")
    query.add_argument("--acceptance", choices=("baseline", "support_scaled"), default="baseline")
    query.add_argument(
        "--blend-alpha",
        type=float,
        help="feature cleanup: prototype contribution from 0 to 1; preserves raw input",
    )
    query.add_argument(
        "--candidate-features", type=Path, help="compatible saved feature candidates for blending"
    )
    query.add_argument(
        "--candidate-kind",
        choices=("merged", "raw"),
        default="merged",
        help="saved merged features or their original observations",
    )
    query_search = query.add_mutually_exclusive_group()
    query_search.add_argument(
        "--placement-search",
        action="store_true",
        help="opt in to nine local-role offsets using common central support; confidence thresholds are unchanged",
    )
    query_search.add_argument(
        "--sampling-search",
        action="store_true",
        help="try ordinary recall first, then 64 input sampling alignments and nine positions after refusal",
    )
    query_search.add_argument(
        "--cooperative-search",
        action="store_true",
        help="try ordinary recall, then position search, then sampling search; stop at the first accepted memory",
    )
    query.add_argument("--render", type=Path)
    association = sub.add_parser(
        "associate", help="return similar remembered content without requiring recognition"
    )
    association.add_argument("input", type=Path, help="native-size image")
    association.add_argument("--count", type=int, default=3, help="number of memories to return")
    association.add_argument(
        "--aggregation",
        choices=("max", "mean", "heterogeneity"),
        default="max",
        help="strongest region, equal regional mean, or feature-variation-weighted mean",
    )
    association.add_argument(
        "--output", type=Path, help="new directory for remembered images and reusable vectors"
    )
    sub.add_parser(
        "enable-recurrence",
        help="acquire visual pieces and arrangements from future observations; preserve older memories",
    )
    patterns = sub.add_parser(
        "associate-patterns", help="compare visual recall using this life's acquired patterns"
    )
    patterns.add_argument("input", type=Path, help="native-size image, including writing as pixels")
    patterns.add_argument("--mask", type=Path, help="optional same-size black/white visibility PNG")
    patterns.add_argument("--count", type=int, default=3, help="memories per method")
    patterns.add_argument(
        "--min-support", type=int, default=None, help="minimum acquired encounters"
    )
    patterns.add_argument(
        "--sampling-search",
        action="store_true",
        help="also try 64 sampling alignments using acquired pieces; slower, read-only alternative",
    )
    patterns.add_argument(
        "--output", type=Path, help="new directory for selected vector memories and images"
    )


def _scene_arguments(sub):
    scene = sub.add_parser(
        "query-scene",
        help="recall one scene from multiple visible fields in a native-size image",
    )
    scene.add_argument("presented", type=Path)
    scene.add_argument("mask", type=Path, help="same-size black/white visibility PNG")
    scene.add_argument(
        "--max-fields", type=int, default=4, help="select 2..4 nonoverlapping fields"
    )
    scene.add_argument("--render", type=Path, help="render the full accepted remembered scene")
    begin_scene = sub.add_parser(
        "begin-scene", help="begin bounded evidence accumulation for a stationary scene"
    )
    begin_scene.add_argument(
        "--max-fields", type=int, default=8, help="retain at most 1..8 nonoverlapping fields"
    )
    sub.add_parser(
        "end-scene", help="drop pending scene evidence while keeping current working content"
    )
    observe_scene = sub.add_parser(
        "observe-scene", help="add visible fields and revise the current scene hypothesis"
    )
    observe_scene.add_argument("presented", type=Path)
    observe_scene.add_argument("mask", type=Path, help="same-canvas black/white visibility PNG")
    observe_scene.add_argument(
        "--max-fields", type=int, default=4, help="select at most 1..4 fields from this glimpse"
    )
    observe_scene.add_argument(
        "--render", type=Path, help="render newly installed accepted working content"
    )
    continuation = sub.add_parser(
        "continue", help="recall the current visual cue, then follow its retained temporal context"
    )
    continuation.add_argument("presented", type=Path)
    continuation.add_argument("mask", type=Path)
    continuation.add_argument("--direction", choices=("earlier", "later"), default="later")
    continuation.add_argument("--steps", type=int, default=2)
    continuation.add_argument("--cleanup", choices=("none", "acquired"), default="none")
    continuation.add_argument(
        "--acceptance", choices=("baseline", "support_scaled"), default="baseline"
    )
    continuation.add_argument("--horizon-ticks", type=int, default=20_000)
    continuation.add_argument("--max-comparisons", type=int, default=4_000_000)
    continuation.add_argument(
        "--render", type=Path, help="render final selected content or accepted anchor"
    )


def _alignment_progress(progress):
    completed = progress["completed_phases"]
    if completed % 8 == 0 or completed == progress["total_phases"]:
        print(
            f"Visual-pattern sampling search: {completed}/{progress['total_phases']} alignments, "
            f"{progress['elapsed_seconds']:.1f}s elapsed",
            file=sys.stderr,
            flush=True,
        )


def _export(mind, output, result, association=None):
    """Write one complete association export, removing only files created here on failure."""
    if association is None:
        episodes = sorted(
            {
                row["episode"]
                for method, group in result["methods"].items()
                for row in group["scores"]
                if (
                    group["status"] == "matched"
                    if method == "ordinary_direct"
                    else row["score"] > 0
                )
            }
        )
        contents = [mind.perception.history.dense_percept_at(i) for i in episodes]
        metadata = {}
        fields = dict(kind="native-pattern-associations", episodes=episodes)
    else:
        episodes = [m.episode for m in association.matches]
        contents = [m.content for m in association.matches]
        metadata = association.metadata(include_scores=True)
        fields = dict(kind="native-associations", association=metadata)

    output.mkdir(parents=True)
    created = []
    try:
        vectors = output / "candidates.pt"
        created.append(vectors)
        torch.save(
            dict(
                schema=1,
                source_home=result["home"],
                source_snapshot=result["snapshot"],
                contents=[content.state() for content in contents],
                **fields,
            ),
            vectors,
        )
        images = []
        for rank, (episode, content) in enumerate(zip(episodes, contents, strict=True), 1):
            prefix = "" if association is None else f"{rank:03d}-"
            path = output / f"{prefix}episode-{episode:06d}.png"
            created.append(path)
            codec = mind.perception.codec_for_content(content)
            write_image(codec.model.decode(codec.materialize_dense(content)), path)
            entry = {} if association is None else dict(rank=rank)
            images.append(dict(entry, episode=episode, path=str(path)))
        result = dict(result, output=str(output), vectors=str(vectors), images=images)
        report = output / "result.json"
        created.append(report)
        report.write_text(json.dumps(dict(metadata, **result), indent=2, allow_nan=False) + "\n")
        return result
    except BaseException as error:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        try:
            output.rmdir()
        except OSError:
            error.add_note("The export directory contains other files and was preserved.")
        raise


def _visibility(path, shape=None):
    with Image.open(path) as image:
        mask = torch.from_numpy(np.asarray(image.convert("L")).copy())
    if shape is not None and mask.shape != shape:
        raise ValueError("visibility PNG must have the same dimensions as the input")
    if not ((mask == 0) | (mask == 255)).all():
        raise ValueError("visibility PNG must contain only black0 and white255")
    return mask == 255


def _edit(args, life):
    from cliste.codecs.difference_readout import DifferenceReadout

    if args.command == "undo":
        return life.undo_working()
    settings = dict(history_limit=args.history_limit, max_history_bytes=args.max_history_bytes)
    if args.command == "blend":
        return life.blend_working(args.episode, args.weight, **settings)
    mind = life.mind
    readout = None
    if args.readout is not None:
        readout = DifferenceReadout.load(
            args.readout,
            mind.perception.codec,
            mind.perception.bank.vectors[: mind.perception.bank.n],
        )
    if args.command == "transfer-region":
        return life.transfer_region(
            args.source_episode,
            args.source_box,
            args.destination_origin,
            readout=readout,
            **settings,
        )
    return life.exchange_features(
        args.region, args.slots, handles=args.handles, readout=readout, **settings
    )


def _validate_options(args, parser):
    association_output = None
    if args.command in ("associate", "associate-patterns"):
        if args.count < 1:
            parser.error("--count must be a positive integer")
        if args.output is not None:
            association_output = args.output.resolve()
            if association_output.is_relative_to(args.home.resolve()):
                raise ValueError("association output must be outside the native-life home")
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError("association output must be a new directory")
    if (
        args.command == "associate-patterns"
        and args.min_support is not None
        and args.min_support < 1
    ):
        parser.error("--min-support must be a positive integer")
    if args.command == "query":
        if args.blend_alpha is not None and (
            not math.isfinite(args.blend_alpha) or not 0 <= args.blend_alpha <= 1
        ):
            parser.error("--blend-alpha must be finite and between 0 and 1")
        if args.blend_alpha is not None and args.placement_search:
            parser.error("feature blending is not implemented with --placement-search")
        if args.sampling_search and (args.blend_alpha is not None or args.cleanup != "none"):
            parser.error("--sampling-search uses raw features without cleanup or feature blending")
        if args.cooperative_search and (args.blend_alpha is not None or args.cleanup != "none"):
            parser.error(
                "--cooperative-search uses raw features without cleanup or feature blending"
            )
        if args.candidate_features is not None and args.blend_alpha is None:
            parser.error("--candidate-features requires --blend-alpha")
        if args.candidate_kind == "raw" and args.candidate_features is None:
            parser.error("--candidate-kind raw requires --candidate-features")
    return association_output


def _sensors(args, life):
    mind, name = life.mind, life.last_snapshot
    if args.command in ("remember-lidar", "observe-lidar", "query-lidar"):
        if args.scan.stat().st_size > 1024**2:
            raise ValueError("LiDAR scan JSON exceeds 1 MiB")
        scan = json.loads(args.scan.read_text())
        if args.command == "remember-lidar":
            result = mind.perception.remember_lidar(scan, args.episode)
            result["snapshot"] = life._save()
        elif args.command == "observe-lidar":
            result = mind.perception.observe_scan(scan, ticks=args.ticks)
            result["snapshot"] = life._save()
        else:
            result = mind.perception.query_lidar(scan, include_images=args.render is not None)
            result["snapshot"] = name
            if args.render is not None and len(result["image_groups"]) == 1:
                mind.recall_episode(result["image_groups"][0][0])
                write_image(mind.perception.render_working(), _outside(args.home, args.render))
    elif args.command == "lidar-from-image":
        result = mind.perception.lidar_from_image(load_image(args.image))
        result["snapshot"] = name
    elif args.command == "lidar-from-episode":
        result = mind.perception.lidar_from_episode(args.episode)
        result["snapshot"] = name
    elif args.command == "enable-audio":
        result = mind.perception.enable_audio(json.loads(args.configuration.read_text()))
        result["snapshot"] = life._save()
    elif args.command in ("remember-audio", "observe-audio"):
        from cliste.codecs.audio import read_wave

        samples = read_wave(args.wave)
        if args.command == "remember-audio":
            result = mind.perception.remember_audio(samples, args.episode)
        else:
            result = mind.perception.observe_audio(samples, ticks=args.ticks)
        result["snapshot"] = life._save()
    elif args.command == "audio-from-episode":
        from cliste.core.snapshot_io import atomic_save

        sounds = mind.perception.sounds_at(args.episode)
        result = dict(
            status="accepted" if sounds else "unpaired",
            episode=args.episode,
            records=len(sounds),
            snapshot=name,
        )
        if sounds:
            output = _outside(args.home, args.output)
            checksum = atomic_save(
                output,
                dict(
                    schema=1,
                    encoder_identity=mind.perception.audio.codec.identity,
                    episode=args.episode,
                    vectors=torch.stack(sounds),
                ),
                replace=False,
            )
            result.update(output=str(output), sha256=checksum)
    elif args.command in ("query-audio", "query-audio-sequence"):
        if args.command == "query-audio":
            from cliste.codecs.audio import read_wave

            result = mind.perception.recall_audio(read_wave(args.wave))
        else:
            from cliste.life.audio_sequence import read_sequence_wave, SequencePolicy

            policy = SequencePolicy(**json.loads(args.policy.read_text()))
            result = mind.perception.recall_audio_sequence(read_sequence_wave(args.wave), policy)
        result["snapshot"] = name
        if args.render is not None and result["status"] == "accepted":
            reader = mind.perception.history.read_view()
            if reader.is_visual(result["episode"]):
                content = reader.dense_percept_at(result["episode"])
                write_image(
                    mind.perception.codec.model.decode(
                        mind.perception.codec.materialize_dense(content)
                    ),
                    _outside(args.home, args.render),
                )
            else:
                result["render"] = None
    return result


def _associate(args, life, association_output):
    mind, name = life.mind, life.last_snapshot
    if args.command == "associate":
        from cliste.life.visual.association import associate_image

        association = associate_image(
            mind,
            load_image(args.input),
            top_k=args.count,
            aggregation=args.aggregation,
        )
        result = dict(
            association.metadata(),
            home=str(args.home.resolve()),
            snapshot=name,
            input=str(args.input.resolve()),
        )
        if association_output is not None:
            result = _export(mind, association_output, result, association)
    elif args.command == "associate-patterns":
        pixels = load_image(args.input)
        visibility = None if args.mask is None else _visibility(args.mask, pixels.shape[1:])
        ordinary = mind.perception.associate_recurrence(
            pixels, visibility, min_support=args.min_support, limit=args.count
        )
        result = dict(
            kind="native-pattern-associations",
            experimental=True,
            home=str(args.home.resolve()),
            snapshot=name,
            input=str(args.input.resolve()),
            query=ordinary["query"],
            methods={
                "ordinary_" + mode: ordinary[mode] for mode in ("direct", "pieces", "arrangements")
            },
            note="Visual-pattern associations only; no taught bonuses, learning or working-content replacement. Scores are not recognition confidence.",
        )
        if args.sampling_search:
            aligned = mind.perception.associate_recurrence_alignment(
                pixels,
                visibility,
                min_support=args.min_support,
                limit=args.count,
                progress=_alignment_progress,
            )
            result["alignment"] = dict(query=aligned["query"], timing=aligned["timing"])
            result["methods"]["matched_pieces"] = aligned["matched"]["pieces"]
            result["methods"]["search_pieces"] = aligned["search"]["pieces"]
        if association_output is not None:
            result = _export(mind, association_output, result)
    return result


def _query(args, life):
    mind = life.mind
    output = None if args.render is None else _outside(args.home, args.render)
    pixels = load_image(args.presented)
    visibility = _visibility(args.mask)[None].expand(3, -1, -1)
    if args.command == "observe-scene":
        result = life.observe_scene(pixels, visibility, max_fields=args.max_fields, render=output)
    elif args.command == "query-scene":
        result = life.query_scene(pixels, visibility, max_fields=args.max_fields, render=output)
    elif args.command == "continue":
        result = life.continue_from_cue(
            pixels,
            visibility,
            args.steps,
            -1 if args.direction == "earlier" else 1,
            cleanup=args.cleanup,
            acceptance=args.acceptance,
            horizon_ticks=args.horizon_ticks,
            max_comparisons=args.max_comparisons,
            render=output,
        )
    else:
        if args.blend_alpha is not None:
            from cliste.life.visual.blending import CandidateFeatures, query_blended

            bank = None
            if args.candidate_features is not None:
                candidates = CandidateFeatures.from_state(
                    mind.perception.bank,
                    mind.perception._codec_namespace(),
                    torch.load(args.candidate_features, map_location="cpu", weights_only=True),
                )
                bank = candidates.combined_bank(args.candidate_kind)
            result = query_blended(
                mind,
                pixels,
                visibility,
                args.blend_alpha,
                bank=bank,
                acceptance=args.acceptance,
            )
        elif args.cooperative_search:
            result = mind.perception.query_cooperative(
                pixels, visibility, acceptance=args.acceptance
            )
        elif args.sampling_search:
            result = mind.perception.query_sampling(pixels, visibility, acceptance=args.acceptance)
        elif args.placement_search:
            search = mind.perception.query_placements(
                pixels[None],
                visibility[None],
                cleanup=args.cleanup,
                acceptances=(args.acceptance,),
            )[0]
            result = dict(
                search["policies"][args.acceptance],
                placement=search["placement"],
                placement_offsets=search["offsets"],
            )
        else:
            result = mind.perception.query(
                pixels, visibility, cleanup=args.cleanup, acceptance=args.acceptance
            )
        result["snapshot"] = life._save()
        if output is not None and result.get("status") == "accepted":
            write_image(mind.perception.render_working(), output)
    return result


def _status(life):
    mind, name, cursor = life.mind, life.last_snapshot, life.intake
    state = mind.state()
    result = dict(
        snapshot=name,
        episodes=mind.size,
        device=str(mind.device),
        working_origin=mind.working_origin,
        working_held=mind.working_held,
        working_provenance=None if mind.working is None else mind.working.provenance,
        working_history_tensor_bytes=(
            0 if mind.working is None else tensor_bytes(mind.working.history)
        ),
        intake=None if cursor is None else cursor.to_dict(),
        spec=asdict(mind.perception.spec),
        memory=mind.perception.history.storage(),
        patterns=mind.perception.bank.n,
        active_acquisition=mind.perception.active_acquisition,
        codec_trial=mind.perception.codec_trial_manifest,
        cleanup_bank_bytes=tensor_bytes(
            dict(
                vectors=mind.perception.bank.vectors[: mind.perception.bank.n],
                slots=mind.perception.bank.slots[: mind.perception.bank.n],
            )
        ),
        total_state_tensor_bytes=tensor_bytes(state),
        lidar=(
            None
            if mind.perception.lidar is None
            else dict(
                experimental=True,
                records=len(mind.perception.lidar),
                geometry=asdict(mind.perception.lidar.geometry),
            )
        ),
        audio=(
            None
            if mind.perception.audio is None
            else dict(
                experimental=True,
                records=len(mind.perception.audio),
                encoder_identity=mind.perception.audio.codec.identity,
            )
        ),
        scene_recall=(
            None
            if mind.perception._scene_recall is None
            else dict(
                hypothesis=mind.perception._scene_recall["hypothesis"],
                total_field_count=len(mind.perception._scene_recall["fields"]),
                max_fields=mind.perception._scene_recall["max_fields"],
                observations=mind.perception._scene_recall["observations"],
                evidence_tensor_bytes=tensor_bytes(mind.perception._scene_recall),
            )
        ),
    )
    return result


def _run(args, life, association_output):
    mind, name = life.mind, life.last_snapshot
    if args.command in (
        "remember-lidar",
        "observe-lidar",
        "query-lidar",
        "lidar-from-image",
        "lidar-from-episode",
        "enable-audio",
        "remember-audio",
        "observe-audio",
        "audio-from-episode",
        "query-audio",
        "query-audio-sequence",
    ):
        return _sensors(args, life)
    elif args.command == "enable-recurrence":
        acquired = mind.perception.enable_recurrence()
        result = dict(
            recurrence=acquired,
            snapshot=life._save(),
            episodes=mind.size,
            earlier_memories_without_occurrences=mind.size,
            note="Only future observations acquire occurrence history. Existing memories remain available.",
        )
    elif args.command == "switch-acquisition":
        selected = life.select_acquisition(args.active)
        result = dict(
            snapshot=selected,
            active_acquisition=life.mind.perception.active_acquisition,
            episodes=life.mind.size,
        )
    elif args.command == "ingest":
        settings = {
            key: getattr(args, key)
            for key in (
                "resume",
                "start_frame",
                "stop_frame",
                "every",
                "batch_size",
                "ticks",
                "checkpoint_batches",
                "max_batches",
            )
        }
        with _Interrupts() as interrupts:
            result = asdict(
                ingest(life, args.source, stop_requested=lambda: interrupts.asked, **settings)
            )
    elif args.command == "pause":
        result = dict(snapshot=life.pause(args.ticks), episodes=mind.size)
    elif args.command == "bind-readout":
        from cliste.codecs.difference_readout import DifferenceReadout

        output = _outside(args.home, args.output)
        if output.exists():
            raise FileExistsError("refusing to replace an existing readout artifact")
        readout = DifferenceReadout.from_legacy(
            args.source,
            mind.perception.codec,
            mind.perception.bank.vectors[: mind.perception.bank.n],
        )
        result = dict(output=str(output), sha256=readout.save(output), namespace=readout.namespace)
    elif args.command in ("exchange", "blend", "undo", "transfer-region"):
        return _edit(args, life)
    elif args.command in ("hold", "release"):
        result = dict(
            snapshot=getattr(life, args.command)(),
            episodes=mind.size,
            working_held=mind.working_held,
            working_provenance=None if mind.working is None else mind.working.provenance,
            working_history_tensor_bytes=(
                0 if mind.working is None else tensor_bytes(mind.working.history)
            ),
        )
    elif args.command == "begin-scene":
        result = life.begin_scene_recall(max_fields=args.max_fields)
    elif args.command == "end-scene":
        result = life.end_scene_recall()
    elif args.command in ("associate", "associate-patterns"):
        return _associate(args, life, association_output)
    elif args.command in ("query", "query-scene", "observe-scene", "continue"):
        return _query(args, life)
    elif args.command == "recall":
        mind.recall_episode(args.episode)
        result = dict(snapshot=life._save(), episodes=mind.size, episode=args.episode)
    elif args.command in ("step", "replay"):
        output = None if args.render is None else _outside(args.home, args.render)
        direction = -1 if args.direction == "earlier" else 1
        settings = dict(
            reference=args.reference,
            horizon_ticks=args.horizon_ticks,
            max_comparisons=args.max_comparisons,
        )
        if args.command == "step":
            result = life.temporal_neighbor(direction, **settings)
            selected = result["status"] == "accepted"
        else:
            result = life.replay(args.steps, direction, **settings)
            selected = result["steps_completed"] > 0
        if output is not None and selected:
            write_image(mind.perception.render_working(), output)
    elif args.command == "render":
        write_image(mind.perception.render_working(), _outside(args.home, args.output))
        result = dict(output=str(args.output), snapshot=name)
    else:
        return _status(life)
    return result


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    association_output = _validate_options(args, parser)
    configure_perceptual_execution()
    if args.command == "birth":
        args.home.parent.mkdir(parents=True, exist_ok=True)
        with home_lock(args.home.parent):
            mind, _, name = persistence.birth(
                args.home,
                args.checkpoint,
                args.sha256,
                args.device,
                args.keep,
                seed=args.seed,
                max_patterns=args.max_patterns,
                score_threshold=args.score_threshold,
                margin_threshold=args.margin_threshold,
            )
        result = dict(snapshot=name, episodes=mind.size, home=str(args.home))
    elif args.command == "import-state":
        from cliste.life.visual.importing import import_state

        mind, _, name = import_state(
            args.home,
            args.checkpoint,
            args.sha256,
            args.state,
            device=args.device,
            keep=args.keep,
        )
        result = dict(snapshot=name, episodes=mind.size, home=str(args.home), intake=None)
    elif args.command == "fork-codec-trial":
        mind, _, name = persistence.fork_codec_trial(
            args.home,
            args.destination,
            args.checkpoint,
            args.sha256,
            json.loads(args.manifest.read_text()),
            active=args.active,
            device=args.device,
            keep=args.keep,
        )
        result = dict(
            snapshot=name,
            episodes=mind.size,
            home=str(args.destination),
            source=str(args.home),
            active_acquisition=mind.perception.active_acquisition,
            codec_trial=mind.perception.codec_trial_manifest,
        )
    elif args.command == "fork":
        mind, _, name = persistence.fork_home(args.home, args.destination, args.device, args.keep)
        result = dict(
            snapshot=name,
            episodes=mind.size,
            home=str(args.destination),
            source=str(args.home),
            working_held=mind.working_held,
        )
    else:
        readonly = args.command in (
            "status",
            "inspect",
            "render",
            "bind-readout",
            "associate",
            "associate-patterns",
            "query-audio",
            "audio-from-episode",
            "query-lidar",
            "lidar-from-image",
            "lidar-from-episode",
            "query-audio-sequence",
        )
        with home_lock(args.home, read_only=readonly):
            if not readonly:
                persistence.require_writable(args.home)
            mind, cursor, name = persistence.load(args.home, args.device)
            life = NativeLife(mind, args.home, intake=cursor, keep=args.keep)
            life.last_snapshot = name
            result = _run(args, life, association_output)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
