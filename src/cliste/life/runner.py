"""Cliste's life: supplying moments in order, scheduling sleep, and keeping the observer's record.
The runner is outside Cliste's mind. Age is the number of episodes Cliste retains."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from cliste.core import snapshot
from cliste.core.mind import Mind
from cliste.core.sleep import SleepReport, sleep
from cliste.core.text import text_of
from cliste.life.media import image_patches
from cliste.observer import history
from cliste.observer.log import ObserverLog

SAMPLE = 256  # patches kept since the last sleep, for the decoding measurement
READ_WINDOW = 4096  # letters read with Cliste's current units at once


def next_sleep_after(age: int, first: int, gap_max: int) -> int:
    """The first scheduled sleep after `age`: first, then min(2 x last, last + gap_max), ..."""
    s = first
    while s <= age:
        s = min(2 * s, s + gap_max)
    return s


class Life:
    def __init__(
        self,
        mind: Mind,
        home: Path | str,
        *,
        keep: int = snapshot.KEEP,
        renders: int = history.TOP_RENDER,
        graph_builder: snapshot.GraphBuilder | None = None,
        replay_mode: str = "signals",
    ) -> None:
        self.mind = mind
        self.home = Path(home)
        self.keep = keep
        self.renders = renders
        self.graph_builder = graph_builder
        self.replay_mode = replay_mode
        self.log = ObserverLog(home)
        self.sleeps = 0
        # the world's clock and the last sleep, as the observer recorded them, at
        # the newest moment Cliste holds: a crashed run may have logged moments Cliste lost
        held = self.log.sources_by_row().get(self.age - 1, {})
        self.ticks = int(held.get("tick", 0))
        slept = [e for e in self.log.events("sleep") if int(e["age"]) <= self.age]
        self._slept_at = int(slept[-1]["age"]) if slept else 0
        self.recent: list[str] = []
        self.last_snapshot: str | None = None  # the newest snapshot this life wrote
        self._sensors: list[int] = []
        self._patches: list[torch.Tensor] = []
        self._gen = torch.Generator().manual_seed(mind.givens.seed + 17)
        self._reset_peak()

    @property
    def age(self) -> int:
        return self.mind.episodes.size

    def _reset_peak(self) -> None:
        if self.mind.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.mind.device)

    def _advance(self, ticks: int) -> None:
        self.mind.tick(ticks)
        self.ticks += ticks

    def photo(self, image: Path, texts: list[str], *, shown_with: Path | None = None) -> None:
        patches = image_patches(image, self.mind.givens)
        before = self.age
        self._advance(self.mind.givens.photo_ticks)
        self.mind.perceive_photo(patches, texts)
        self.recent.extend(texts)
        self._keep_sample(patches)
        self.log.append(
            "moment",
            row=before,
            age=self.age,
            source=str(image),
            descriptions_from=str(shown_with if shown_with is not None else image),
            tick=self.ticks,
        )
        self._maybe_sleep(before)

    def frame(self, frame_patches: torch.Tensor, clip: str, frame: int, ticks: int) -> None:
        """A video frame, `ticks` after the moment before it."""
        before = self.age
        self._advance(ticks)
        self.mind.perceive_frame(frame_patches)
        self._keep_sample(frame_patches)
        self.log.append(
            "moment", row=before, age=self.age, source=clip, frame=frame, tick=self.ticks
        )
        self._maybe_sleep(before)

    def unit(self, unit: int, spelled: str, source: str, offset: int) -> None:
        """One unit read in plain text: one moment, at the reading pace."""
        before = self.age
        space = self.mind.units.space
        ticks = (
            self.mind.givens.space_ticks
            if unit == space
            else self.mind.givens.letter_ticks * len(spelled)
        )
        self._advance(ticks)
        self.mind.perceive_reading(unit)
        self.log.append(
            "moment",
            row=before,
            age=self.age,
            source=source,
            offset=offset,
            unit=spelled,
            tick=self.ticks,
        )
        self._maybe_sleep(before)

    def read(self, text: str, source: str, *, stop: Callable[[], bool] | None = None) -> int:
        """Read text as a life: one moment per unit, read with Cliste's current units; after a
        sleep Cliste reads the rest with the new units. Returns the units read. A mind with a
        space reads word by word; otherwise `text` is letters, read as before."""
        if self.mind.units.space is not None:
            return self._read_words(text_of(text), source, stop)
        letters = text
        pos = done = 0
        while pos < len(letters):
            window = letters[pos : pos + READ_WINDOW]
            ids = self.mind.units.read(window)
            spelled = self.mind.units.spellings(ids)
            if pos + READ_WINDOW < len(letters) and len(ids) > 1:  # the edge may cut a unit
                ids, spelled = ids[:-1], spelled[:-1]
            for u, s in zip(ids, spelled):
                slept = self.sleeps
                self.unit(u, s, source, pos)
                pos += len(s)
                done += 1
                if stop is not None and stop():
                    return done
                if self.sleeps != slept:
                    break
        return done

    def _read_words(self, text: str, source: str, stop: Callable[[], bool] | None) -> int:
        """Word by word, a space between words; after a sleep the rest of a word is read again
        with Cliste's new units, as `read` does."""
        done, offset = 0, 0
        space = self.mind.units.space
        assert space is not None
        for k, word in enumerate(text.split()):
            if k:
                self.unit(space, "", source, offset)
                done += 1
                offset += 1
                if stop is not None and stop():
                    return done
            rest = word
            while rest:
                ids = self.mind.units.read(rest)
                slept = self.sleeps
                for u, s in zip(ids, self.mind.units.spellings(ids)):
                    self.unit(u, s, source, offset)
                    offset += len(s)
                    rest = rest[len(s) :]
                    done += 1
                    if stop is not None and stop():
                        return done
                    if self.sleeps != slept:
                        break
        return done

    def _keep_sample(self, frame_patches: torch.Tensor) -> None:
        for s in torch.randint(0, self.mind.givens.sensors, (4,), generator=self._gen).tolist():
            patch = frame_patches[s].detach().cpu().float()
            if len(self._patches) < SAMPLE:
                self._sensors.append(s)
                self._patches.append(patch)
            else:
                k = int(torch.randint(0, SAMPLE, (1,), generator=self._gen))
                self._sensors[k], self._patches[k] = s, patch

    def _maybe_sleep(self, before: int) -> None:
        g = self.mind.givens
        if self.age >= next_sleep_after(before, g.sleep_first, g.sleep_gap_max):
            self.sleep(scheduled=True)

    def _rework(self, budget: int) -> SleepReport:
        return sleep(
            self.mind,
            budget=budget,
            now_tick=self.ticks,
            mode=self.replay_mode,
        )

    def _replay_provenance(self) -> dict[str, str]:
        return {"scenes": "own"}

    def sleep(self, *, scheduled: bool) -> SleepReport:
        mind = self.mind
        units_before = mind.units.size
        budget = self.age - self._slept_at
        report = self._rework(budget)
        new_units = mind.units.spellings(list(range(units_before, mind.units.size)))
        patches = torch.stack(self._patches) if self._patches else None
        sensors = torch.tensor(self._sensors, dtype=torch.long) if self._sensors else None
        fid = history.fidelity(mind, self.recent, patches, sensors)
        kf, dirs, renders = history.keyframe(
            mind,
            self.age,
            watch=history.ensure_watch(self.home),
            fidelity=fid,
            new_units=new_units,
            top_render=self.renders,
            gains=report.gains,
        )
        # the keyframe below this age: one at this age or above is a life since lost to a crash
        previous = history.latest(self.home, below=self.age)
        change = history.diff(previous[0], previous[1], kf, dirs) if previous else None
        history.write(self.home, kf, dirs, change, renders)
        # a scheduled sleep inside a run is a checkpoint; the graph is built when the run ends.
        # A sleep asked for on its own is the run, so its snapshot carries the graph too.
        builder = None if scheduled else self.graph_builder
        path = snapshot.save(mind, self.home, graph_builder=builder, keep=self.keep)
        self.last_snapshot = path.name
        event: dict = {
            "age": self.age,
            "scheduled": scheduled,
            "joins_added": report.joins_added,
            "joins": [list(pair) for pair in report.joins],
            "merges": report.merges,
            "seconds": round(report.seconds, 2),
            "units": report.units,
            "appearances": mind.appearances.size,
            "fidelity": fid,
            "snapshot": path.name,
        }
        rep = report.replay
        event["replay"] = {
            "mode": self.replay_mode,
            **self._replay_provenance(),
            "budget": budget,
            "recent": len(rep.recent) if rep else 0,
            "stretches": len(rep.stretches) if rep else 0,
            "called": len(rep.called) if rep else 0,
            "random": len(rep.random_ticks) if rep else 0,
            "reading_sequences": len(rep.reading) if rep else 0,
            "seconds": round(rep.seconds, 2) if rep else 0.0,
            **history.replay_fidelity(mind, rep),
        }
        sources = self.log.sources_by_row()

        def named(row: int) -> str:
            e = sources.get(row, {})
            where = e.get("frame", e.get("offset"))
            return f"{e.get('source', '?')}" + (f"#{where}" if where is not None else "")

        event["replay"]["called_records"] = [
            {
                "by": c["by"],
                "row": c["row"],
                "by_source": named(c["by"]),
                "source": named(c["row"]),
                "surprise": round(c["surprise"], 3),
                "uncertainty": round(c["uncertainty"], 3),
            }
            for c in (rep.called[:200] if rep else [])
        ]
        event["second_hand"] = {
            "units": len(report.gains),
            "seen": round(sum(v["seen"] for v in report.gains.values()), 3),
            "read": round(sum(v["read"] for v in report.gains.values()), 3),
        }
        if mind.device.type == "cuda":
            event["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated(mind.device) / 1e6, 1)
        self.log.append("sleep", **event)
        self._slept_at = self.age
        self.sleeps += 1
        self.recent, self._sensors, self._patches = [], [], []
        self._reset_peak()
        return report

    def end(self, outcome: str = "finished") -> Path:
        """Save Cliste, with the derived graph, and close the run in the log."""
        path = snapshot.save(self.mind, self.home, graph_builder=self.graph_builder, keep=self.keep)
        self.last_snapshot = path.name
        size = sum(f.stat().st_size for f in path.iterdir() if f.is_file()) / 1e6
        self.log.append("snapshot", name=path.name, age=self.age, mb=round(size, 1))
        self.finish(outcome)
        return path

    def finish(self, outcome: str, *, age: int | None = None, snapshot: str | None = None) -> None:
        """The run-end event: how the run ended, Cliste's age, and the snapshot it left. A forced stop
        saves nothing, so it names the newest snapshot that remains and its age instead."""
        self.log.append(
            "run_end",
            outcome=outcome,
            age=self.age if age is None else age,
            snapshot=self.last_snapshot if snapshot is None else snapshot,
        )
