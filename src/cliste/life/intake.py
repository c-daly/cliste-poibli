"""Bounded acquisition control, separate from the mind's acquired vectors.

The caller owns concurrency. CLI commands hold a home lock for this entire action.
Only complete canonical batches can advance the atomic snapshot's intake cursor.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

from cliste.core.intake import IntakeCursor
from cliste.life.media import MediaReadStats, MediaSample, inspect_source
from cliste.observer.log import record_saved

if TYPE_CHECKING:
    from cliste.life.perceptual import PerceptualLife


@dataclass(frozen=True)
class IntakeResult:
    status: str
    episodes: int
    admitted: int
    batches: int
    next_ordinal: int
    snapshot: str
    metrics: dict[str, Any]


def _integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def ingest(
    life: PerceptualLife,
    source: Path | str,
    *,
    resume: bool = False,
    start_frame: int | None = None,
    stop_frame: int | None = None,
    every: int | None = None,
    batch_size: int | None = None,
    ticks: int | None = None,
    checkpoint_batches: int | None = None,
    max_batches: int | None = None,
    stop_requested: Callable[[], bool] | None = None,
    on_batch: Callable[[dict[str, Any]], None] | None = None,
) -> IntakeResult:
    """Acquire one verified source, preserving canonical inference batch boundaries.

    on_batch observes a committed in-memory batch before its possible publication.
    It must not mutate the life. Durable observer receipts are written after save.
    A stopped partial decode is discarded; an encoding batch finishes before stop.
    """
    from cliste.life.fixed_frame import fixed_frame
    from cliste.life.fixed_frame_snapshot import validate_intake_count

    if max_batches is not None:
        _integer("max_batches", max_batches, 1)
    stopping = stop_requested or (lambda: False)
    media = inspect_source(source)
    device = f"cuda:{life.mind.device.index or 0}" if life.mind.device.type == "cuda" else "cpu"
    component = fixed_frame(life.mind)
    effective = component.vision.effective_batch_size
    supplied = {
        "start_frame": start_frame,
        "stop_frame": stop_frame,
        "every": every,
        "batch_size": batch_size,
        "ticks": ticks,
        "checkpoint_batches": checkpoint_batches,
    }
    if resume:
        if life.intake is None:
            raise ValueError("this life has no saved intake to resume")
        cursor = life.intake
        if cursor.source_kind != media.kind or cursor.source_sha256 != media.fingerprint:
            raise ValueError("source identity changed; refusing to resume")
        for key, value in supplied.items():
            if value is not None and value != getattr(cursor, key):
                raise ValueError(f"{key} differs from the saved intake")
        if cursor.device != device or cursor.batch_size > effective:
            raise ValueError("saved intake requires its original device and batch capacity")
        validate_intake_count(cursor, life.mind.size, component.eligible_indices())
    else:
        requested_batch = 4 if batch_size is None else batch_size
        _integer("batch_size", requested_batch, 1)
        start = 0 if start_frame is None else start_frame
        stride = 1 if every is None else every
        if media.kind != "video" and (start != 0 or stop_frame is not None or stride != 1):
            raise ValueError("frame selection applies only to video sources")
        cursor = IntakeCursor(
            source_kind=media.kind,
            source_sha256=media.fingerprint,
            start_frame=start,
            stop_frame=stop_frame,
            every=stride,
            batch_size=min(requested_batch, effective),
            ticks=component.spec.photo_ticks if ticks is None else ticks,
            checkpoint_batches=8 if checkpoint_batches is None else checkpoint_batches,
            next_ordinal=start,
            admitted=0,
            start_episode=life.mind.size,
            status="in-progress",
            device=device,
        )
    if cursor.status == "complete":
        return IntakeResult(
            "complete",
            life.mind.size,
            0,
            0,
            cursor.next_ordinal,
            life.last_snapshot or "",
            {"already_complete": True},
        )
    life.intake = replace(cursor, status="in-progress")
    decode_stats = MediaReadStats()
    iterator = media.iter_samples(
        start_ordinal=cursor.next_ordinal,
        start_frame=cursor.start_frame,
        stop_frame=cursor.stop_frame,
        every=cursor.every,
        stop_requested=stopping,
        stats=decode_stats,
    )
    started = time.perf_counter()
    batches = admitted = peak_buffer = 0
    encode_seconds = checkpoint_seconds = 0.0
    checkpoint_count = 0
    receipts: list[dict[str, Any]] = []
    saving_failed = False

    def publish(status: Literal["in-progress", "paused", "complete"]) -> str:
        nonlocal checkpoint_seconds, checkpoint_count, saving_failed
        assert life.intake is not None
        life.intake = replace(life.intake, status=status)
        before = time.perf_counter()
        try:
            name = life._save()
        except BaseException:
            saving_failed = True
            raise
        checkpoint_seconds += time.perf_counter() - before
        checkpoint_count += 1
        record_saved(life.home, name, "intake", cursor=life.intake.to_dict(), batches=receipts[:])
        receipts.clear()
        return name

    try:
        exhausted = False
        while not stopping() and (max_batches is None or batches < max_batches):
            samples: list[MediaSample] = []
            for _ in range(cursor.batch_size):
                try:
                    samples.append(next(iterator))
                except StopIteration:
                    exhausted = True
                    break
            peak_buffer = max(peak_buffer, len(samples))
            if stopping():
                break
            if not samples:
                break
            assert life.intake is not None
            next_cursor = replace(
                life.intake,
                next_ordinal=samples[-1].ordinal + cursor.every,
                admitted=life.intake.admitted + len(samples),
            )
            images = torch.stack([sample.image for sample in samples]).to(life.mind.device)
            before = time.perf_counter()
            episodes = life.mind.observe_batch(images, ticks=cursor.ticks)
            # Both allocations/validations preceded the mind's logical commit. No fallible
            # preparation may separate its successful return from installing this cursor.
            life.intake = next_cursor
            elapsed = time.perf_counter() - before
            encode_seconds += elapsed
            batches += 1
            admitted += len(samples)
            receipt = {
                "batch_index": batches,
                "ordinals": [s.ordinal for s in samples],
                "episodes": episodes,
                "media_metadata": [s.metadata for s in samples],
                "buffered_images": len(samples),
                "encode_seconds": elapsed,
                "source_kind": media.kind,
                "cursor": life.intake.to_dict(),
            }
            receipts.append(receipt)
            # Drop sensor pixels before the callback or the next decode batch.
            del images, samples
            if on_batch is not None:
                on_batch(receipt)
            if batches % cursor.checkpoint_batches == 0:
                publish("in-progress")
            if exhausted:
                break
        status: Literal["complete", "paused"] = (
            "complete" if exhausted and not stopping() else "paused"
        )
        name = publish(status)
    except Exception:
        if not saving_failed:
            publish("paused")
        raise
    finally:
        iterator.close()
    assert life.intake is not None
    return IntakeResult(
        status,
        life.mind.size,
        admitted,
        batches,
        life.intake.next_ordinal,
        name,
        {
            "seconds": time.perf_counter() - started,
            "encode_seconds": encode_seconds,
            "checkpoint_seconds": checkpoint_seconds,
            "checkpoints": checkpoint_count,
            "max_buffered_images": peak_buffer,
            "decoded_frames": decode_stats.decoded_frames,
            "emitted_samples": decode_stats.emitted_samples,
            "max_preprocessed_in_reader": decode_stats.max_preprocessed_in_reader,
            "effective_batch_size": cursor.batch_size,
        },
    )
