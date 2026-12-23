"""Durable native-resolution intake and recall, with packed visual checkpoints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
import time
from uuid import uuid4

import torch

from cliste.core.intake import IntakeCursor
from cliste.life.intake import IntakeResult
from cliste.life.media import MediaReadStats, inspect_source, write_image
from cliste.life.visual import persistence
from cliste.life.media import decode_native_image
from cliste.observer.log import record_saved


def native_frame(frame):
    """Native RGB, with neither a square crop nor resizing."""
    return torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1).contiguous()


class NativeLife:
    def __init__(self, mind, home, *, intake=None, keep=3):
        if type(keep) is not int or keep < 1:
            raise ValueError("keep must be a positive integer")
        self.mind, self.home = mind, Path(home)
        self.intake, self.keep = intake, keep
        self.last_snapshot = None

    def _save(self):
        name = persistence.save(self.home, self.mind, intake=self.intake, keep=self.keep)
        self.last_snapshot = name
        return name

    def pause(self, ticks):
        self.mind.advance(ticks)
        name = self._save()
        record_saved(self.home, name, "pause", ticks=ticks, episodes=self.mind.size)
        return name

    def hold(self):
        def operation():
            self.mind.hold()
            return {}

        return self._working_operation(operation)["snapshot"]

    def release(self):
        def operation():
            self.mind.release()
            return {}

        return self._working_operation(operation)["snapshot"]

    def _working_operation(self, operation, *args, **settings):
        """Roll back before publication; reconcile if the pointer already advanced."""
        previous, held, owner = (
            self.mind.working,
            self.mind.working_held,
            self.mind.perception._scene_owned_working,
        )
        previous_snapshot = (self.home / "snapshots/LATEST").read_text().strip()
        try:
            result = operation(*args, **settings)
            result["snapshot"] = self._save()
            return result
        except BaseException as error:

            def rollback():
                self.mind.workspace.restore(previous, held)
                self.mind.perception._scene_owned_working = owner

            self._recover_failed_publication(previous_snapshot, rollback, error)
            raise

    def _recover_failed_publication(self, previous_snapshot, rollback, error):
        """A late fsync error cannot honestly be reported as an unpublished save."""
        try:
            selected = (self.home / "snapshots/LATEST").read_text().strip()
        except (OSError, UnicodeError) as recovery_error:
            error.add_note(
                f"Publication state is uncertain; LATEST is unreadable: {recovery_error}"
            )
            return
        if selected == previous_snapshot:
            rollback()
            error.add_note("Snapshot pointer did not advance; in-process change was rolled back.")
            return
        try:
            mind, intake, name = persistence.load(self.home, str(self.mind.device))
            self.mind, self.intake, self.last_snapshot = mind, intake, name
            error.add_note(
                f"Snapshot pointer advanced before the error; reloaded committed snapshot {name}."
            )
        except Exception as recovery_error:
            error.add_note(
                "Snapshot pointer advanced; rollback is not claimed. Reload failed: "
                + str(recovery_error)
            )

    def select_acquisition(self, active):
        """Persist an explicit trial selection with its unchanged matched intake cursor."""
        previous = self.mind.perception.active_acquisition
        previous_snapshot = (self.home / "snapshots/LATEST").read_text().strip()
        try:
            self.mind.perception.select_acquisition(active)
            return self._save()
        except BaseException as error:
            self._recover_failed_publication(
                previous_snapshot, lambda: self.mind.perception.select_acquisition(previous), error
            )
            raise

    def exchange_features(self, region, slots, **settings):
        return self._working_operation(
            self.mind.perception.exchange_features, region, slots, **settings
        )

    def transfer_region(self, source_episode, source_box, destination_origin, **settings):
        return self._working_operation(
            self.mind.perception.transfer_region,
            source_episode,
            source_box,
            destination_origin,
            **settings,
        )

    def blend_working(self, episode, weight, **settings):
        return self._working_operation(
            self.mind.perception.blend_working, episode, weight, **settings
        )

    def undo_working(self):
        return self._working_operation(self.mind.perception.undo_working)

    def temporal_neighbor(self, direction=1, **settings):
        result = self.mind.temporal_neighbor(direction, **settings)
        result["snapshot"] = self._save() if result["status"] == "accepted" else self.last_snapshot
        return result

    def replay(self, steps, direction=1, **settings):
        result = self.mind.replay(steps, direction, **settings)
        result["snapshot"] = self._save() if result["steps_completed"] else self.last_snapshot
        return result

    def query_scene(self, pixels, visibility, *, render=None, **settings):
        """Publish accepted scene recall after readback; refusal leaves the home intact."""
        output = None if render is None else _outside(self.home, render)
        temporary = (
            None if output is None else output.with_name(f".{output.name}.{uuid4().hex}.png")
        )
        previous, held = self.mind.working, self.mind.working_held
        owner, query_vector = (
            self.mind.perception._scene_owned_working,
            self.mind.perception._last_query_vector,
        )
        previous_snapshot = (self.home / "snapshots/LATEST").read_text().strip()
        published = False
        try:
            result = self.mind.perception.query_scene(pixels, visibility, **settings)
            if result["status"] != "accepted":
                result["snapshot"] = self.last_snapshot
                return result
            if temporary is not None:
                write_image(self.mind.perception.render_working(), temporary)
            result["snapshot"] = self._save()
            published = True
            if temporary is not None:
                temporary.replace(output)
                result["render"] = str(output)
            return result
        except BaseException as error:
            if not published:

                def rollback():
                    self.mind.workspace.restore(previous, held)
                    self.mind.perception._scene_owned_working = owner
                    self.mind.perception._last_query_vector = query_vector

                self._recover_failed_publication(previous_snapshot, rollback, error)
            else:
                error.add_note("Accepted scene recall was saved, but image publication failed.")
            raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _scene_operation(self, operation, *args, render=None, **settings):
        """Publish pending evidence as well as decisions, with exact failure rollback."""
        output = None if render is None else _outside(self.home, render)
        temporary = (
            None if output is None else output.with_name(f".{output.name}.{uuid4().hex}.png")
        )
        previous, held = self.mind.working, self.mind.working_held
        evidence = (
            self.mind.perception._last_query_vector,
            self.mind.perception._scene_recall,
            self.mind.perception._scene_owned_working,
        )
        previous_snapshot = (self.home / "snapshots/LATEST").read_text().strip()
        published = False
        try:
            result = operation(*args, **settings)
            renderable = result.get("working_action") == "installed"
            if temporary is not None and renderable:
                write_image(self.mind.perception.render_working(), temporary)
            result["snapshot"] = self._save()
            published = True
            if temporary is not None and renderable:
                temporary.replace(output)
                result["render"] = str(output)
            return result
        except BaseException as error:
            if not published:

                def rollback():
                    self.mind.workspace.restore(previous, held)
                    (
                        self.mind.perception._last_query_vector,
                        self.mind.perception._scene_recall,
                        self.mind.perception._scene_owned_working,
                    ) = evidence

                self._recover_failed_publication(previous_snapshot, rollback, error)
            else:
                error.add_note("Scene evidence was saved, but image publication failed.")
            raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def begin_scene_recall(self, *, max_fields=8):
        return self._scene_operation(self.mind.perception.begin_scene_recall, max_fields=max_fields)

    def observe_scene(self, pixels, visibility, *, max_fields=4, render=None):
        return self._scene_operation(
            self.mind.perception.observe_scene,
            pixels,
            visibility,
            max_fields=max_fields,
            render=render,
        )

    def end_scene_recall(self):
        return self._scene_operation(self.mind.perception.end_scene_recall)

    def continue_from_cue(
        self, local80, visibility, steps=2, direction=1, *, render=None, **settings
    ):
        """Publish a command only after continuation and optional readback succeed."""
        output = None if render is None else _outside(self.home, render)
        temporary = (
            None if output is None else output.with_name(f".{output.name}.{uuid4().hex}.png")
        )
        previous, held, owner = (
            self.mind.working,
            self.mind.working_held,
            self.mind.perception._scene_owned_working,
        )
        committed = False
        try:
            result = self.mind.perception.continue_from_cue(
                local80, visibility, steps, direction, **settings
            )
            accepted = result["recall"]["status"] == "accepted"
            if accepted and temporary is not None:
                # Decode/write failure must precede snapshot publication. The temporary
                # file never replaces an existing public artifact on that failure.
                write_image(self.mind.perception.render_working(), temporary)
            result["snapshot"] = self._save() if accepted else self.last_snapshot
            committed = True
            if accepted and temporary is not None:
                temporary.replace(output)
                result["render"] = str(output)
                result["rendered_phase"] = (
                    "continuation" if result["continuation"]["steps_completed"] else "anchor"
                )
            return result
        except BaseException:
            if not committed:
                self.mind.workspace.restore(previous, held)
                self.mind.perception._scene_owned_working = owner
                self.mind.perception._last_query_vector = None
            raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def ingest(
    life,
    source,
    *,
    resume=False,
    start_frame=None,
    stop_frame=None,
    every=None,
    batch_size=None,
    ticks=None,
    checkpoint_batches=None,
    max_batches=None,
    stop_requested=None,
    on_batch=None,
):
    """Acquire bounded ragged batches; publish cursor only with committed observations.

    The caller holds the home writer lock. Neural region computation is batched by
    the codec; image order and source decoding remain sequential. A successful
    observe_batch is transactional, including its cleanup bank and temporal state.
    """
    if max_batches is not None:
        _integer("max_batches", max_batches)
    media = inspect_source(source)
    device = str(life.mind.device)
    if device == "cuda":
        device = "cuda:0"
    supplied = dict(
        start_frame=start_frame,
        stop_frame=stop_frame,
        every=every,
        batch_size=batch_size,
        ticks=ticks,
        checkpoint_batches=checkpoint_batches,
    )
    if resume:
        cursor = life.intake
        if cursor is None:
            raise ValueError("no saved native intake to resume")
        if cursor.source_kind != media.kind or cursor.source_sha256 != media.fingerprint:
            raise ValueError("source identity changed; refusing native resume")
        if cursor.device != device:
            raise ValueError("resume requires the original device")
        if any(
            value is not None and value != getattr(cursor, key) for key, value in supplied.items()
        ):
            raise ValueError("intake settings differ from saved cursor")
        cursor.validate_episode_count(
            len(life.mind.perception.history.read_view().eligible_indices)
        )
    else:
        first = 0 if start_frame is None else start_frame
        cursor = IntakeCursor(
            source_kind=media.kind,
            source_sha256=media.fingerprint,
            start_frame=first,
            stop_frame=stop_frame,
            every=1 if every is None else every,
            batch_size=1 if batch_size is None else batch_size,
            ticks=200 if ticks is None else ticks,
            checkpoint_batches=8 if checkpoint_batches is None else checkpoint_batches,
            next_ordinal=first,
            start_episode=len(life.mind.perception.history.read_view().eligible_indices),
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
    stopping = stop_requested or (lambda: False)
    life.intake = replace(cursor, status="in-progress")
    stats = MediaReadStats()
    iterator = media.iter_samples(
        start_ordinal=cursor.next_ordinal,
        start_frame=cursor.start_frame,
        stop_frame=cursor.stop_frame,
        every=cursor.every,
        stop_requested=stopping,
        stats=stats,
        image_decoder=decode_native_image,
        frame_decoder=native_frame,
    )
    started = time.perf_counter()
    batches = admitted = peak_buffer = checkpoints = 0
    encode_seconds = checkpoint_seconds = 0.0
    receipts: list[dict[str, Any]] = []
    saving_failed = False

    def publish(status):
        nonlocal checkpoint_seconds, checkpoints, saving_failed
        life.intake = replace(life.intake, status=status)
        before = time.perf_counter()
        try:
            name = life._save()
        except BaseException:
            saving_failed = True
            raise
        checkpoint_seconds += time.perf_counter() - before
        checkpoints += 1
        record_saved(life.home, name, "intake", cursor=life.intake.to_dict(), batches=receipts[:])
        receipts.clear()
        return name

    try:
        exhausted = False
        while not stopping() and (max_batches is None or batches < max_batches):
            samples = []
            for _ in range(cursor.batch_size):
                try:
                    samples.append(next(iterator))
                except StopIteration:
                    exhausted = True
                    break
            peak_buffer = max(peak_buffer, len(samples))
            if stopping() or not samples:
                break
            next_cursor = replace(
                life.intake,
                next_ordinal=samples[-1].ordinal + cursor.every,
                admitted=life.intake.admitted + len(samples),
            )
            before = time.perf_counter()
            episodes = life.mind.observe_batch(
                [sample.image for sample in samples], ticks=cursor.ticks
            )
            life.intake = next_cursor
            elapsed = time.perf_counter() - before
            encode_seconds += elapsed
            batches += 1
            admitted += len(samples)
            receipt = dict(
                batch_index=batches,
                ordinals=[sample.ordinal for sample in samples],
                episodes=episodes,
                media_metadata=[sample.metadata for sample in samples],
                buffered_images=len(samples),
                native_shapes=[list(sample.image.shape) for sample in samples],
                encode_seconds=elapsed,
                source_kind=media.kind,
                cursor=life.intake.to_dict(),
            )
            receipts.append(receipt)
            del samples
            if on_batch is not None:
                on_batch(receipt)
            if batches % cursor.checkpoint_batches == 0:
                publish("in-progress")
            if exhausted:
                break
        status = "complete" if exhausted and not stopping() else "paused"
        name = publish(status)
    except Exception:
        if not saving_failed:
            publish("paused")
        raise
    finally:
        iterator.close()
    return IntakeResult(
        status,
        life.mind.size,
        admitted,
        batches,
        life.intake.next_ordinal,
        name,
        dict(
            seconds=time.perf_counter() - started,
            encode_seconds=encode_seconds,
            checkpoint_seconds=checkpoint_seconds,
            checkpoints=checkpoints,
            max_buffered_images=peak_buffer,
            decoded_frames=stats.decoded_frames,
            emitted_samples=stats.emitted_samples,
            max_preprocessed_in_reader=stats.max_preprocessed_in_reader,
            effective_batch_size=cursor.batch_size,
        ),
    )


def _outside(home, output):
    output = Path(output).resolve()
    if output.is_relative_to(Path(home).resolve()):
        raise ValueError("render output must be outside the native-life home")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output
