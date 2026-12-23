"""Image intake and durable actions outside the perceptual mind.

Source paths and pixels belong to the observer. Only vectors enter acquired state.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from cliste.life import fixed_frame_snapshot as perceptual_snapshot
from cliste.core.intake import IntakeCursor
from cliste.core.mind import Mind
from cliste.life.fixed_frame import fixed_frame
from cliste.life.media import image_tensor, write_image
from cliste.observer.log import record_saved


class _Unspecified:
    pass


_UNSPECIFIED = _Unspecified()


class PerceptualLife:
    def __init__(
        self,
        mind: Mind,
        home: Path | str,
        *,
        keep: int = 3,
        intake: IntakeCursor | None | _Unspecified = _UNSPECIFIED,
    ) -> None:
        if keep < 1:
            raise ValueError("keep must be at least 1")
        fixed_frame(mind)
        self.mind = mind
        self.home = Path(home)
        self.keep = keep
        self._intake_supplied = not isinstance(intake, _Unspecified)
        self.intake: IntakeCursor | None = None if isinstance(intake, _Unspecified) else intake
        self.last_snapshot: str | None = None

    def _save(self) -> str:
        if self._intake_supplied or self.intake is not None:
            path = perceptual_snapshot.save(
                self.mind, self.home, keep=self.keep, intake=self.intake
            )
        else:
            # Older callers that load only a mind cannot silently erase a saved cursor.
            path = perceptual_snapshot.save(self.mind, self.home, keep=self.keep)
        name = path.name
        self.last_snapshot = name
        return name

    def see(self, source: Path | str, *, ticks: int | None = None) -> int:
        source = Path(source)
        data = source.read_bytes()
        image = image_tensor(data).to(self.mind.device)
        elapsed = fixed_frame(self.mind).spec.photo_ticks if ticks is None else ticks
        episode = self.mind.observe(image, ticks=ticks)
        name = self._save()
        record_saved(
            self.home,
            name,
            "see",
            episode=episode,
            source=str(source.resolve()),
            source_sha256=hashlib.sha256(data).hexdigest(),
            ticks=elapsed,
        )
        return episode

    def recall(self, episode: int) -> None:
        self.mind.recall_episode(episode)
        name = self._save()
        record_saved(self.home, name, "recall", episode=episode)

    def pause(self, ticks: int) -> None:
        self.mind.advance(ticks)
        name = self._save()
        record_saved(self.home, name, "pause", ticks=ticks, episodes=self.mind.size)

    def render(self, out: Path | str) -> None:
        # Keep accidental output paths from replacing the model or durable state.
        output = Path(out).resolve()
        if output.is_relative_to(self.home.resolve()):
            raise ValueError("render output must be outside the life home")
        write_image(fixed_frame(self.mind).render_working(), output)
