"""The association game, across senses.

A picture cue (some sensors' patches) is encoded. Each hidden square recalls on its own: every
trace is scored against just the shown squares within `reach` sensors of it (row and column; all
shown squares if none is that near), and attention (softmax at `recall_sharpness`) blends the
traces that fit. The square's blend is cleaned up against its own sensor's appearances, and the
picture is decoded from the chosen appearance (perception run backwards). So a scene Cliste never
saw can be answered from pieces of different memories. With `whole=True` the hidden squares are
answered instead from one whole-scene blend (every shown square, sharpness beta), as before;
that whole-scene blend also gives the moments recalled and the units brought to mind, either
way. A text cue is read with Cliste's current units and taken as its text part; its blend is
whole-scene. No identifiers are involved: memory is a set of vectors, and cleanup returns the
nearest known vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from cliste.core.mind import Mind
from cliste.core.similarity import cos, unit

if TYPE_CHECKING:
    from cliste.codecs.patches import Encoder

_CHUNK = 16
_TARGETS = 64  # hidden squares blended at once by neighbourhood recall
_CHAINED = 0.1  # a moment recalled at least this strongly is not recalled again by a chain


class NothingToRecall(RuntimeError):
    """Cliste has no memories yet."""


@dataclass
class Response:
    sensors: torch.Tensor
    pixels: torch.Tensor  # (len(sensors), features), decoded
    recalled: list[tuple[int, float]] = field(default_factory=list)  # (episode row, weight)
    units: list[tuple[str, float]] = field(default_factory=list)  # brought to mind
    read: list[str] = field(default_factory=list)  # a text cue's units
    looks: torch.Tensor | None = None  # the appearance slot each sensor settled on (-1: none)
    chained: list[dict] = field(default_factory=list)  # passes 2.. of chained recall


def _attention(match: torch.Tensor, beta: float, top: int):
    weight = torch.softmax(beta * match, 0)
    w, i = weight.topk(min(top, len(weight)))
    return weight, [(int(j), float(v)) for v, j in zip(w.tolist(), i.tolist())]


def _attend(
    bank: torch.Tensor, match: torch.Tensor, beta: float, top: int
) -> tuple[torch.Tensor, list[tuple[int, float]]]:
    weight, recalled = _attention(match, beta, top)
    return weight.to(bank.dtype) @ bank, recalled


def rank_cues(mind: Mind, cues: torch.Tensor, *, beta: float, top: int):
    """First-cue attention and scores for all cues, without synthesizing an unused blend.

    Preserve single-query rounding and topk tie behavior for the primary cue.
    The batched diagnostics deliberately keep their original matrix shape.
    """
    bank = mind.episodes._content
    if not len(bank):
        raise NothingToRecall("Cliste has no memories yet")
    keys = unit(bank).conj().T
    match = (unit(cues[:1]) @ keys).real[0]
    _, ranked = _attention(match, beta, top)
    return ranked, (unit(cues) @ keys).real


def decode(
    encoder: Encoder, vectors: torch.Tensor, sensors: torch.Tensor, **options: Any
) -> torch.Tensor:
    """Preserve the association decoder hook without loading image code on import."""
    from cliste.codecs.decode import decode as decode_pixels

    return decode_pixels(encoder, vectors, sensors, **options)


def decoded_vocabulary(mind: Mind) -> torch.Tensor:
    """Every look Cliste has, decoded once, all together: (sensors, slots, features), NaN where a
    sensor has no look in that slot. Recalls that pass it are painted by looking their looks
    up instead of decoding them again."""
    g, app = mind.givens, mind.appearances
    _, valid = app.all_prototypes()
    sensor_slots = torch.nonzero(valid)
    table = torch.full((g.sensors, app.cap, g.features), float("nan"), device=mind.device)
    table[sensor_slots[:, 0], sensor_slots[:, 1]] = decode(
        mind.encoder, app.prototypes_of(sensor_slots), sensor_slots[:, 0]
    )
    return table


def _decoded(
    mind: Mind,
    slots: torch.Tensor,
    chosen: torch.Tensor,
    sensors: torch.Tensor,
    table: torch.Tensor | None = None,
) -> torch.Tensor:
    pixels = torch.full((len(sensors), mind.givens.features), 0.5, device=mind.device)
    seen = slots >= 0  # a sensor Cliste has never seen stays plain grey, undecoded
    if table is not None:
        pixels[seen] = table[sensors[seen], slots[seen]]
    else:
        pixels[seen] = decode(mind.encoder, chosen[seen], sensors[seen])
    return pixels


def _picture(
    mind: Mind, answer: torch.Tensor, sensors: torch.Tensor, table: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    slots, chosen = mind.appearances.recall(answer, sensors)
    return _decoded(mind, slots, chosen, sensors, table), slots


def near_squares(mind: Mind, cue_sensors: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """(targets, cue) bool: the shown squares within reach of each hidden one, in both row and
    column of Cliste's eye. A hidden square with none that near uses every shown square."""
    grid, reach = mind.givens.grid, mind.givens.reach
    dr = (targets[:, None] // grid - cue_sensors[None] // grid).abs()
    dc = (targets[:, None] % grid - cue_sensors[None] % grid).abs()
    near = (dr <= reach) & (dc <= reach)
    return torch.where(near.any(1, keepdim=True), near, torch.ones_like(near))


def neighbourhood_answers(
    bank: torch.Tensor,
    codes: torch.Tensor,
    near: torch.Tensor,
    sharpness: float,
    chunk: int = _TARGETS,
    prior: torch.Tensor | None = None,
) -> torch.Tensor:
    """One blend of Cliste's traces per hidden square. Each trace is scored against just the square's
    near shown squares: the mean over them of Re<trace, code> / D, which is the whole-scene
    match restricted to the neighbourhood. codes (cue, D); near (targets, cue). Returns
    (targets, D)."""
    dim = bank.shape[1]
    contrib = (codes.conj() @ bank.T).real  # (cue, traces): each shown square against each trace
    out = torch.empty(len(near), dim, dtype=bank.dtype, device=bank.device)
    for s in range(0, len(near), chunk):
        n = near[s : s + chunk].to(contrib.dtype)
        match = (n @ contrib) / (dim * n.sum(1, keepdim=True))
        weight = torch.softmax(sharpness * match + (0 if prior is None else prior[None]), 1)
        out[s : s + chunk] = weight.to(bank.dtype) @ bank
    return out


def units_brought_to_mind(
    mind: Mind, answer: torch.Tensor, top: int = 10
) -> list[tuple[str, float]]:
    bank = mind.episodes._content
    bound = mind.units.bound()
    score = (bound.conj() @ answer).real - (bound.conj() @ bank.mean(0)).real
    value, index = score.topk(min(top, len(score)))
    return list(zip(mind.units.spellings(index.tolist()), value.tolist()))


def chain_steps(
    mind: Mind,
    cue: torch.Tensor,
    passes: int,
    *,
    beta: float = 100.0,
    top: int = 5,
    exclude: int | torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, list[tuple[int, float]], float]]:
    """Chained recall: after each pass, what Cliste recalled joins the cue, its content (scaled to
    the cue's norm) and its context, and attention runs again over the moments not yet recalled
    strongly (weight above _CHAINED), so each pass reaches further, by what things were like and
    by when they were. From the second pass, a moment's fit is its content's fit and its
    context's fit (weighted chain_time_weight), averaged. Returns each pass's content blend,
    recalled moments and strength (its best fit)."""
    bank, times = mind.episodes._trace_rows()
    if len(bank) == 0:
        raise NothingToRecall("Cliste has no memories yet")
    lam = mind.givens.chain_time_weight
    cue = cue.to(mind.device)
    norm = cue.norm() if passes > 1 else None
    when: torch.Tensor | None = None
    done = torch.zeros(len(bank), dtype=torch.bool, device=mind.device)
    if exclude is not None:
        done[exclude] = True
    out = []
    for step in range(passes):
        if bool(done.all()):
            break
        match = cos(cue[None], bank)[0]
        if when is not None and lam > 0:
            match = (match + lam * cos(when[None], times)[0]) / (1 + lam)
        match = match.masked_fill(done, -float("inf"))
        weight, recalled = _attention(match, beta, top)
        answer = weight.to(bank.dtype) @ bank
        out.append((answer, recalled, max(float(match.max()), 0.0)))
        if step + 1 == passes:
            break
        assert norm is not None
        done |= weight > _CHAINED
        cue = cue + answer * (norm / answer.norm().clamp_min(1e-9))
        context = weight.to(times.dtype) @ times
        when = context if when is None else when + context
    return out


def vision_bank(mind: Mind, patches_by_trace: torch.Tensor) -> torch.Tensor:
    """The vision part of each moment's trace: its patches encoded and summed."""
    t, s, _ = patches_by_trace.shape
    sensors = torch.arange(s, device=mind.device)
    out = torch.empty(t, mind.givens.dim, dtype=torch.complex64, device=mind.device)
    for start in range(0, t, _CHUNK):
        block = patches_by_trace[start : start + _CHUNK].to(mind.device)
        codes = mind.encoder.encode(block.reshape(-1, block.shape[-1]), sensors.repeat(len(block)))
        out[start : start + len(block)] = codes.reshape(len(block), s, -1).sum(1)
    return out


def associate(
    mind: Mind,
    cue_sensors: torch.Tensor,
    cue_pixels: torch.Tensor,
    *,
    targets: torch.Tensor | None = None,
    beta: float = 100.0,
    top: int = 5,
    bank: torch.Tensor | None = None,
    units: bool = True,
    whole: bool = False,
    chain: int = 1,
    now: bool = True,
    now_gamma: float | None = None,
    now_from: int | None = None,
    decoded: torch.Tensor | None = None,
) -> Response:
    """Answer a picture cue. Pixels come from neighbourhood recall (givens reach and
    recall_sharpness), or from the whole-scene blend if whole. beta is the sharpness of that
    whole-scene blend only, which also gives the moments recalled and the units brought to mind.
    The cue meets Cliste's memories' content blocks; their contexts are kept apart, so time adds no
    noise. A weak "now" term (iteration 3), from the context blocks, favours the stretch of
    life Cliste is in; chain > 1 adds passes of chained recall, reported in Response.chained."""
    from cliste.core.recall import _now_logits

    if len(cue_sensors) == 0:
        raise ValueError("a cue needs at least one patch")
    own = bank is None
    if bank is None:
        bank, times = mind.episodes._trace_rows()
    else:
        bank = bank.to(mind.device)
        times = mind.episodes._contexts
    if len(bank) == 0:
        raise NothingToRecall("Cliste has no memories yet")
    device = mind.device
    cue_sensors = cue_sensors.to(device)
    codes = mind.encoder.encode(cue_pixels, cue_sensors)
    # The now term reads the corresponding context blocks when the content bank
    # contains the same number of moments.
    aligned = len(bank) == len(times)
    prior = _now_logits(mind, times, now_gamma, now_from) if (now and aligned) else None
    match = (bank @ codes.sum(0).conj()).real / (mind.givens.dim * len(cue_sensors))
    if prior is not None:
        match = match + prior / beta
    answer, recalled = _attend(bank, match, beta, top)
    if targets is None:
        everyone = torch.arange(mind.givens.sensors, device=device)
        targets = everyone[~torch.isin(everyone, cue_sensors)]
    targets = targets.to(device)
    if whole:
        pixels, looks = _picture(mind, answer, targets, decoded)
    else:
        near = near_squares(mind, cue_sensors, targets)
        answers = neighbourhood_answers(
            bank, codes, near, mind.givens.recall_sharpness, prior=prior
        )
        looks, chosen = mind.appearances.recall_each(answers, targets)
        pixels = _decoded(mind, looks, chosen, targets, decoded)
    if not own or not units:
        return Response(targets, pixels, recalled if own else [], looks=looks)
    chained: list[dict] = []
    if chain > 1:
        cue = codes.sum(0)
        cue = cue + answer * (cue.norm() / answer.norm().clamp_min(1e-9))
        strong = torch.tensor([r for r, w in recalled if w > _CHAINED], dtype=torch.long)
        chained = [
            {"recalled": rec, "units": units_brought_to_mind(mind, ans)}
            for ans, rec, _ in chain_steps(
                mind, cue, chain - 1, beta=beta, top=top, exclude=strong.to(mind.device)
            )
        ]
    return Response(
        targets,
        pixels,
        recalled,
        units_brought_to_mind(mind, answer),
        looks=looks,
        chained=chained,
    )


def associate_text(
    mind: Mind,
    text: str,
    *,
    beta: float = 100.0,
    top: int = 5,
    targets: torch.Tensor | None = None,
) -> Response:
    ids = [u for u in mind.units.read_text(text) if u != mind.units.space]
    if not ids:
        raise ValueError(f"the cue {text!r} has no letters Cliste can read")
    bank = mind.episodes._content
    if len(bank) == 0:
        raise NothingToRecall("Cliste has no memories yet")
    q = mind.units.bundle(ids)
    match = (bank @ q.conj()).real / (bank.norm(dim=1).clamp_min(1e-9) * q.norm().clamp_min(1e-9))
    answer, recalled = _attend(bank, match, beta, top)
    if targets is None:
        targets = torch.arange(mind.givens.sensors)
    targets = targets.to(mind.device)
    pixels, looks = _picture(mind, answer, targets)
    return Response(targets, pixels, recalled, read=mind.units.spellings(ids), looks=looks)
