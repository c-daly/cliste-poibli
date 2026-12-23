"""The givens: Cliste's initial configuration. Nothing here is learned.

Eyes: sensors are the cells of a grid over a centre-square frame, greyscale (channels 1) or
colour (channels 3). Each sensor has a random phasor atom. A patch is encoded by random
Fourier features (similar pixels give similar vectors, and nothing else is assumed) bound
with its sensor's atom. New colour eyes are opponent eyes (`rff-phasor-opponent-v1`): each
pixel is seen as its brightness (R+G+B)/3, at a greyscale eye's sensitivity, and its colour
differences R-G and B-(R+G)/2, scaled down by `colour_weight` (brightness is seen finely,
colour coarsely). Colour minds born before them keep `rff-phasor-v1`, which sees R, G and B
alike.

Recall: a hidden square recalls from the shown squares within `reach` sensors of it (row and
column), at attention sharpness `recall_sharpness`.

Atoms for the text sense and for presence: a random atom per letter a-z, a position base
(letter k of a unit is bound to the base turned k times), a place base (unit k of a stored
description is bound to the place base turned k times), a text-sensor atom and a presence
atom. They come from their own generator, so a seed's vision encoding is unchanged.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import torch

from cliste.core.context import default_bands
from cliste.core.vsa import coordinate_key

BASELINES = ("every_scene", "word_occasions")  # what a unit's meaning is measured against
DISTINCTIVENESS_BY = ("significance", "size")  # how a unit's distance from it is read
REPLAY_SCORES = ("signals", "information_gain")  # what calls up old stretches in replay
# what is taken off a recalled blend before reading units from it: the average moment once, or as
# many times as recall held a moment (the blend sums several recall passes)
BROUGHT_BASES = ("once", "scaled")

RGB = "rff-phasor-v1"
OPPONENT = "rff-phasor-opponent-v1"


@dataclass(frozen=True)
class Givens:
    seed: int = 1
    grid: int = 16
    patch: int = 4
    dim: int = 2048
    channels: int = 1
    length2: float = 2.0
    colour_weight: float | None = None  # opponent eyes only: how much colour differences count
    mu: float = 0.25
    scale: float = 0.4
    join_threshold: float = 0.5
    min_pair: int = 5
    identity: float = 0.99
    letter_floor: float = 0.5
    sleep_first: int = 25
    sleep_gap_max: int = 1000
    reach: int = 2  # a shown square within this many sensors (row and column) is near
    recall_sharpness: float = 30.0  # attention sharpness when a hidden square recalls
    encoder: str = RGB
    crop: str = "centre-square"  # how frames become square (see frames.square)
    resize: str = "area"  # how the square is scaled to the sensor grid
    # time (iteration 3): a tick is tick_ms of wall-clock time; the world sets the paces
    tick_ms: int = 10
    photo_ticks: int = 200  # a photo is a glance of 2 s
    letter_ticks: int = 5  # reading: 50 ms a letter
    time_dim: int = 2048  # Cliste's context size: a block of its own in every trace, beside content
    bands: tuple[tuple[int, int], ...] | None = None  # (tau, dims) over time_dim; None: default
    blend_from: int = 100  # bands with tau >= this take in a little of each moment's content
    blend_scale: float = 0.0  # nonzero only for historical content-blended clocks
    now_from: int = 10_000  # "now" compares contexts on bands with tau >= this
    now_gamma: float = 1.0
    find_sharpness: float = 50.0
    time_sharpness: float = 100.0
    settle_passes: int = 3
    chain_passes: int = 3
    chain_time_weight: float = 1.0  # in chained recall, context's weight beside content's
    replay_stretch: int = 16
    replay_random: float = 0.1
    second_weight: float = 0.25
    second_fade: float = 0.5
    # simplification dials (2026-10-04); the first value of each is today's behaviour
    belief_baseline: str = BASELINES[0]  # every scene Cliste has seen, or word occasions only
    distinctiveness_by: str = DISTINCTIVENESS_BY[0]  # scaled by sqrt(evidence), or size alone
    replay_score: str = REPLAY_SCORES[0]  # surprise + uncertainty, or likely information gain
    brought_base: str = BROUGHT_BASES[0]  # the average moment taken off once, or per moment held
    innate_vision: str | None = None  # the innate visual space's file in the home; None: none
    innate_sha256: str | None = None  # that file's SHA-256, checked whenever it is loaded
    word_space: bool = False  # a space ends a unit (iteration 4); False: letters only
    space_ticks: int = 10  # the pause of a space read in plain text (100 ms)

    def __post_init__(self) -> None:
        if self.reach < 0:
            raise ValueError(f"reach must be at least 0, got {self.reach}")
        if not self.recall_sharpness > 0:
            raise ValueError(f"recall_sharpness must be above 0, got {self.recall_sharpness}")
        if self.encoder == OPPONENT:
            if self.channels != 3:
                raise ValueError(f"the opponent encoder needs colour eyes, got {self.channels}")
            if self.colour_weight is None or not self.colour_weight >= 0:
                raise ValueError(f"colour_weight must be at least 0, got {self.colour_weight}")
        elif self.colour_weight is not None:
            raise ValueError(f"colour_weight applies only to {OPPONENT}, not {self.encoder}")
        if self.bands is None:
            object.__setattr__(self, "bands", default_bands(self.time_dim))
        else:
            if not isinstance(self.bands, (tuple, list)) or any(
                not isinstance(band, (tuple, list)) or len(band) != 2 for band in self.bands
            ):
                raise ValueError("expected temporal bands of (tau, dimensions)")
            # A continuing clock must keep the same settings throughout its life.
            object.__setattr__(self, "bands", tuple(tuple(band) for band in self.bands))
        assert self.bands is not None
        if any(
            not isinstance(t, (int, float))
            or not math.isfinite(t)
            or t < 1
            or type(d) is not int
            or d < 1
            for t, d in self.bands
        ):
            raise ValueError("every band needs tau >= 1 tick and at least one dimension")
        if sum(d for _, d in self.bands) != self.time_dim:
            raise ValueError(f"the bands' dimensions must add up to time_dim {self.time_dim}")
        if not self.blend_from > 1:
            raise ValueError("blend_from must be above 1: the fast band stays pure clock")
        if not isinstance(self.blend_scale, (int, float)) or not math.isfinite(self.blend_scale):
            raise ValueError("blend_scale must be finite")
        if self.innate_vision is not None:
            if self.channels != 3:
                raise ValueError("innate vision needs colour eyes (channels 3)")
            if self.side != 64:
                raise ValueError(f"innate vision sees a 64 x 64 square, not {self.side}")
            if self.dim != 2048:
                raise ValueError(f"innate vision gives 2048 phases; dim is {self.dim}")
            if not (isinstance(self.innate_sha256, str) and len(self.innate_sha256) == 64):
                raise ValueError("innate vision needs its sha256 (64 hex characters)")
        if self.space_ticks < 1:
            raise ValueError(f"space_ticks must be at least 1, got {self.space_ticks}")
        for name, allowed in (
            ("belief_baseline", BASELINES),
            ("distinctiveness_by", DISTINCTIVENESS_BY),
            ("replay_score", REPLAY_SCORES),
            ("brought_base", BROUGHT_BASES),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if not 0 < self.second_fade <= 1:
            raise ValueError(f"second_fade must lie in (0, 1], got {self.second_fade}")

    @classmethod
    def colour(cls, seed: int = 1) -> Givens:
        """A newly born mind's colour eyes: opponent eyes, brightness at a greyscale eye's
        sensitivity (length2 2 per feature) and colour differences at a tenth of it."""
        return cls(seed=seed, channels=3, length2=2.0, encoder=OPPONENT, colour_weight=0.1)

    @property
    def sensors(self) -> int:
        return self.grid * self.grid

    @property
    def side(self) -> int:
        return self.grid * self.patch

    @property
    def features(self) -> int:
        return self.patch * self.patch * self.channels

    @property
    def origin_dim(self) -> int:
        """The life width of the observed/recalled role vectors."""
        return self.dim

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Givens:
        raw = json.loads(text)
        if raw.get("bands") is not None:
            raw["bands"] = tuple(tuple(b) for b in raw["bands"])
        return cls(**raw)


class Atoms:
    """The text sense's atoms and the presence atom, from their own generator."""

    def __init__(self, givens: Givens, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        g = torch.Generator().manual_seed(givens.seed * 1_000_003 + 7)
        d = givens.dim
        two_pi = 2 * math.pi

        def phasors(*shape: int) -> torch.Tensor:
            phase = torch.rand(*shape, generator=g) * two_pi
            return torch.polar(torch.ones_like(phase), phase).to(self.device)

        self.letters = phasors(26, d)
        self.position = (torch.rand(d, generator=g) * two_pi - math.pi).to(self.device)
        self.place = (torch.rand(d, generator=g) * two_pi - math.pi).to(self.device)
        self.text = phasors(d)
        self.presence = phasors(d)
        gs = torch.Generator().manual_seed(givens.seed * 1_000_003 + 13)
        space_phase = torch.rand(d, generator=gs) * two_pi
        self.space = torch.polar(torch.ones_like(space_phase), space_phase).to(self.device)


def turn(base: torch.Tensor, k: int | torch.Tensor) -> torch.Tensor:
    """The base turned k times: a phasor vector (D,), or one per k (len(k), D)."""
    # Earlier word-position records use unwrapped base-precision phases.
    positions = torch.as_tensor(k, device=base.device, dtype=base.dtype)
    dtype = torch.complex128 if base.dtype == torch.float64 else torch.complex64
    return coordinate_key(positions[..., None], base[None], dtype=dtype, phase_wrap=False)


def amount_of(vectors: torch.Tensor, atom: torch.Tensor) -> torch.Tensor:
    """How much of the atom each vector holds (last dimension): the presence readout."""
    return (vectors * atom.conj()).real.sum(-1) / atom.shape[-1]


def project_out(vectors: torch.Tensor, atom: torch.Tensor) -> torch.Tensor:
    """Each vector with the atom's component removed."""
    return vectors - amount_of(vectors, atom)[..., None] * atom
