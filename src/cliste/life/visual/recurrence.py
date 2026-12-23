"""Optional acquisition of whole relative arrangements in native visual memory.

The 8-pixel sensor lattice and neighborhood sizes are supplied sampling machinery.
Neither text, boundaries, categories nor observer source identities enter matching.
"""

from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass
import math

import torch

from cliste.core.host import to_host
from cliste.core.memory import Memory
from cliste.core.tensors import content_digest
from cliste.core.vector_storage import VectorMember, state_digest
from cliste.codecs.visual_cues import compose_visible, eligible_features
from cliste.core.patterns import PatternBank, VocabularyConfig
from cliste.codecs.representation import FORMAT, decode_dimensions, extract_regions, valid_digest

SHAPES = ((2, 2), (2, 4), (4, 2))
SCHEME = "native-relative-phasor-sum-v1"


@dataclass(frozen=True)
class RecurrenceConfig:
    max_arrangements: int = 512
    max_proposals: int = 96
    threshold: float = 0.90
    seed: int = 1
    sampling: str = "variation"
    min_support: int = 2
    query_batch: int = 32
    bank_chunk: int = 256
    max_direct_regions: int = 256

    def __post_init__(self):
        for key in (
            "max_arrangements",
            "max_proposals",
            "min_support",
            "query_batch",
            "bank_chunk",
            "max_direct_regions",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"invalid recurrence {key}")
        if self.max_proposals > 1024 or self.query_batch > 1024:
            raise ValueError("recurrence proposal and query batches must be <= 1024")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("invalid recurrence seed")
        if (
            type(self.threshold) not in (float, int)
            or not math.isfinite(self.threshold)
            or not -1 <= self.threshold <= 1
            or self.sampling not in ("variation", "uniform")
        ):
            raise ValueError("invalid recurrence matching or sampling policy")


def relative_roles(dim: int, seed: int, device="cpu") -> torch.Tensor:
    """Independent unit phasors for the 4x4 relative-position chart."""
    angles = torch.rand((4, 4, dim), generator=torch.Generator().manual_seed(seed))
    return torch.polar(torch.ones_like(angles), angles * (2 * math.pi)).to(device)


def compose_arrangements(features: torch.Tensor, roles: torch.Tensor) -> torch.Tensor:
    """Bind every constituent to its relative role before bundling the whole."""
    if features.ndim != 3 or roles.shape != features.shape[1:]:
        raise ValueError("expected [proposals, cells, dimension] and matching roles")
    return (features * roles[None]).sum(1)


def _owned(value):
    if isinstance(value, torch.Tensor):
        return to_host(value)
    if isinstance(value, dict):
        return {key: _owned(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_owned(item) for item in value)
    return value


def _bank(dim, config, device):
    return PatternBank(
        dim,
        VocabularyConfig(
            max_entries=config.max_arrangements,
            threshold=config.threshold,
            margin=0.0,
            position_restricted=True,
            query_batch=config.query_batch,
            bank_chunk=config.bank_chunk,
        ),
        device,
    )


class OccurrenceCollector:
    """Stream acquisition-time features, retaining only bounded proposal vectors.

    Proposals must fit within one native region. The overlapping native fields
    provide repeated coverage, which is deduplicated by absolute position/shape.
    This declared sampling does not cover every possible cross-field neighborhood.
    """

    def __init__(self, recurrence, height, width, *, direct=False, arrangements=True):
        self.owner = recurrence
        self.height, self.width = height, width
        self.seen_cells: set[tuple[int, int]] = set()
        self.seen_proposals: set[tuple[int, int, int]] = set()
        self.pieces: list[tuple[int, int, int]] = []
        self.piece_similarities: list[float] = []
        self.proposals: list[tuple[float, int, int, int]] = []
        self.arrangements = torch.empty(
            (0, recurrence.dim), dtype=torch.complex64, device=recurrence.device
        )
        self.constituents = torch.empty((0, 8), dtype=torch.int64)
        self.direct: list[torch.Tensor] = []
        self.direct_support: list[int] = []
        self.total_proposals = 0
        self.eligible_regions = 0
        self.capture_direct = direct
        self.capture_arrangements = arrangements

    @torch.no_grad()
    def add(self, where, features, handles, eligibility=None, similarities=None):
        config, device = self.owner.config, self.owner.device
        if eligibility is None:
            eligibility = torch.ones((len(features), 64), dtype=torch.bool, device=device)
        if similarities is None:
            similarities = torch.ones((len(features), 64))
        for region, local, ids, allowed, local_scores in zip(
            where.tolist(), features, handles, eligibility, similarities.cpu()
        ):
            y0, x0 = region
            grid = torch.arange(8)
            positions = torch.stack(
                torch.meshgrid(grid * 8 + y0, grid * 8 + x0, indexing="ij"), -1
            ).reshape(-1, 2)
            inside = (positions[:, 0] < self.height) & (positions[:, 1] < self.width)
            visible = allowed.detach().cpu() & inside
            unique = visible.clone()
            # Coordinates/handles are small metadata; vector work remains batched.
            for j, (y, x) in enumerate(positions.tolist()):
                if not visible[j] or (y, x) in self.seen_cells:
                    unique[j] = False
                    continue
                self.seen_cells.add((y, x))
                self.pieces.append((int(ids[j]), y, x))
                self.piece_similarities.append(float(local_scores[j]))
            if unique.any():
                self.eligible_regions += 1
            if (
                self.capture_direct
                and unique.any()
                and len(self.direct) < config.max_direct_regions
            ):
                vector = compose_visible(self.owner.codec, local[None], unique[None].to(device))[0]
                self.direct.append(vector.cpu())
                self.direct_support.append(int(unique.sum()))
            if not self.capture_arrangements:
                continue
            for shape_id, (height, width) in enumerate(SHAPES):
                anchors = torch.stack(
                    torch.meshgrid(
                        torch.arange(9 - height), torch.arange(9 - width), indexing="ij"
                    ),
                    -1,
                ).reshape(-1, 2)
                offsets = (torch.arange(height)[:, None] * 8 + torch.arange(width)[None]).flatten()
                indices = (anchors[:, 0] * 8 + anchors[:, 1])[:, None] + offsets[None]
                valid = visible[indices].all(1)
                keep = []
                for index in valid.nonzero().flatten().tolist():
                    y, x = anchors[index].tolist()
                    key = (y0 + 8 * y, x0 + 8 * x, shape_id)
                    if key not in self.seen_proposals:
                        self.seen_proposals.add(key)
                        keep.append(index)
                if not keep:
                    continue
                selected_indices = indices[keep]
                selected = local[selected_indices.to(device)]
                roles = self.owner.roles[:height, :width].reshape(-1, self.owner.dim)
                vectors = compose_arrangements(selected, roles)
                # Variation is content-general local-vector dispersion, not saliency.
                priorities = (1 - selected.mean(1).abs().square().mean(1)).cpu()
                metadata = []
                for index, priority in zip(keep, priorities.tolist()):
                    y, x = anchors[index].tolist()
                    y, x = y0 + 8 * y, x0 + 8 * x
                    key_seed = (
                        config.seed * 1_000_003 + y * 1009 + x * 9176 + shape_id * 65537
                    ) % (2**63 - 1)
                    if config.sampling == "uniform":
                        priority = float(
                            torch.rand((), generator=torch.Generator().manual_seed(key_seed))
                        )
                    metadata.append((priority, y, x, shape_id))
                references = torch.full((len(keep), 8), -1, dtype=torch.int64)
                references[:, : height * width] = ids.cpu()[selected_indices]
                all_metadata = self.proposals + metadata
                order = sorted(
                    range(len(all_metadata)),
                    key=lambda i: (-all_metadata[i][0], all_metadata[i][1:]),
                )[: config.max_proposals]
                chosen = torch.tensor(order, device=device)
                self.arrangements = torch.cat((self.arrangements, vectors))[chosen]
                self.constituents = torch.cat((self.constituents, references))[chosen.cpu()]
                self.proposals = [all_metadata[i] for i in order]
                self.total_proposals += len(keep)

    def metadata(self):
        return dict(
            pieces=torch.tensor(self.pieces, dtype=torch.int64).reshape(-1, 3),
            positions=torch.tensor(
                [(y, x, shape) for _, y, x, shape in self.proposals], dtype=torch.int64
            ).reshape(-1, 3),
            constituents=self.constituents.clone(),
        )


class NativeRecurrence:
    def __init__(self, codec, local_capacity, config=None, *, history: Memory):
        if not isinstance(history, Memory) or history.dim != codec.dim:
            raise ValueError("recurrence requires a compatible learner history")
        self.history = history
        self.codec, self.dim, self.device = codec, codec.dim, codec.device
        self.identity = tuple(codec.identity)
        self.local_capacity = local_capacity
        self.config = config or RecurrenceConfig()
        self.roles = relative_roles(self.dim, self.config.seed, self.device)
        self.arrangements = _bank(self.dim, self.config, self.device)
        self.support = {
            "pieces": torch.zeros(local_capacity, dtype=torch.int64),
            "arrangements": torch.zeros(self.config.max_arrangements, dtype=torch.int64),
        }
        self._occurrences: list[dict] = []
        self.acquired_episodes = 0
        self.acquired_base = 0
        self.support_base = {key: value.clone() for key, value in self.support.items()}
        self.acquisition_sources: list[str | None] = []
        self._posting_cache: dict[str, torch.Tensor] = {}

    def fork(self):
        result = copy(self)
        result.roles = self.roles.clone()
        result.arrangements = self.arrangements.fork()
        result.support = {key: value.clone() for key, value in self.support.items()}
        result._occurrences = list(self._occurrences)
        result.support_base = {key: value.clone() for key, value in self.support_base.items()}
        result.acquisition_sources = list(self.acquisition_sources)
        result._posting_cache = {}
        return result

    def vocabulary_fork(self, history: Memory):
        if not isinstance(history, Memory) or history.dim != self.dim or len(history):
            raise ValueError("recurrence vocabulary requires a fresh compatible history")
        result = self.fork()
        result.history = history
        result._occurrences = []
        result.acquired_base = result.acquired_episodes
        result.support_base = {key: value.clone() for key, value in result.support.items()}
        return result

    @property
    def occurrences(self) -> list[dict]:
        """Return detached learned occurrence assignments for inspection."""
        return _owned(self._occurrences)

    def collector(self, pixels, *, direct=False, arrangements=True):
        return OccurrenceCollector(
            self, *pixels.shape[1:], direct=direct, arrangements=arrangements
        )

    @torch.no_grad()
    def admit(self, collector, episode, *, acquire, source_id=None):
        if collector.owner is not self:
            raise ValueError("recurrence collector belongs to a different learner")
        if source_id is not None and (not isinstance(source_id, str) or len(source_id) > 1024):
            raise ValueError("source identity must be bounded observer text")
        record = collector.metadata()
        slots = record["positions"][:, 2].to(self.device)
        ids, _ = self.arrangements.admit(collector.arrangements, slots, acquire=acquire)
        record["arrangements"] = ids.cpu()
        if acquire:
            self.acquired_episodes += 1
            self.acquisition_sources.append(source_id)
            for mode, ids in (
                ("pieces", record["pieces"][:, 0]),
                ("arrangements", record["arrangements"]),
            ):
                ids = ids[ids >= 0].unique()
                self.support[mode][ids] += 1
        record.update(
            episode=episode,
            source_id=source_id,
            acquired=acquire,
            proposed=collector.total_proposals,
            dimensions=(collector.height, collector.width),
        )
        self._occurrences.append(record)
        self._posting_cache.clear()
        return dict(
            cells=len(record["pieces"]),
            proposals=len(record["positions"]),
            total_proposals=collector.total_proposals,
            unresolved_pieces=int((record["pieces"][:, 0] < 0).sum()),
            unresolved_arrangements=int((record["arrangements"] < 0).sum()),
            acquired=acquire,
        )

    def bind_occurrences(self, start, encounters):
        """Bind staged learned assignments to the exact ordered retained members."""
        if not encounters:
            return
        pending = self._occurrences[-len(encounters) :]
        if len(pending) != len(encounters) or any(
            row["episode"] != start + offset or "member_digest" in row
            for offset, row in enumerate(pending)
        ):
            raise ValueError("recurrence assignments differ from staged visual admissions")
        for record, members in zip(pending, encounters, strict=True):
            if not all(isinstance(member, VectorMember) for member in members):
                raise ValueError("recurrence requires represented visual members")
            record["member_digest"] = content_digest(
                tuple(state_digest(member) for member in members)
            )

    def validate_checkpoint(self, history: dict) -> None:
        """Validate learned assignments against a captured common-memory payload."""
        if not self._occurrences:
            return
        state = history["state"]
        occurrences = state.get("occurrences", ())
        typed = state.get("typed", {})
        digests: dict[int, str] = {}
        geometries: dict[tuple[int, int], tuple[int, int]] = {}
        for record in self._occurrences:
            row = record["episode"]
            if not 0 <= row < len(occurrences):
                raise ValueError("recurrence occurrence has no retained visual encounter")
            slots = state["links"][occurrences[row]]
            if (
                len(slots) < 4
                or any(slot not in typed for slot in slots)
                or typed[slots[0]]["representation"] != f"{FORMAT}:geometry"
            ):
                raise ValueError("recurrence occurrence has no retained visual encounter")
            geometry = (slots[0], slots[1])
            if geometry not in geometries:
                geometries[geometry] = decode_dimensions(
                    torch.stack([typed[slot]["value"] for slot in geometry])
                )
            if geometries[geometry] != tuple(record["dimensions"]):
                raise ValueError("recurrence dimensions differ from retained visual encounter")
            for slot in slots:
                if slot not in digests:
                    digests[slot] = content_digest(typed[slot])
            if record.get("member_digest") != content_digest(
                tuple(digests[slot] for slot in slots)
            ):
                raise ValueError("recurrence evidence differs from retained visual encounter")

    def require_owner(self, mind, history=None) -> None:
        """Refuse detached components and stale or foreign captured prefixes."""
        perception = mind.perception
        if (
            mind.memory is not self.history
            or getattr(perception, "recurrence", None) is not self
            or perception.history.history is not self.history
        ):
            raise ValueError("recurrence belongs to a different or detached learner history")
        if history is not None and not history.view.is_current(self.history):
            raise ValueError("retained memory changed during recurrence search")

    def status(self):
        sources = [source for source in self.acquisition_sources if source is not None]
        bank_bytes = self.arrangements.n * (self.dim * 8 + 8)
        occurrence_bytes = sum(
            value.numel() * value.element_size()
            for record in self._occurrences
            for value in record.values()
            if isinstance(value, torch.Tensor)
        )
        support_bytes = sum(
            value.numel() * value.element_size()
            for value in (*self.support.values(), *self.support_base.values())
        )
        return dict(
            enabled=True,
            config=asdict(self.config),
            patterns=self.arrangements.n,
            occurrence_episodes=len(self._occurrences),
            presentations=self.acquired_episodes,
            distinct_sources=len(set(sources)),
            repeated_presentations=len(sources) - len(set(sources)),
            unspecified_sources=self.acquired_episodes - len(sources),
            saturated=self.arrangements.n == self.config.max_arrangements,
            storage_bytes=dict(
                patterns=bank_bytes,
                occurrences=occurrence_bytes,
                support=support_bytes,
                total=bank_bytes + occurrence_bytes + support_bytes,
            ),
            storage_note="Recurrence tensor payload only. Dense episodes and shared codec are additional.",
        )

    def _state(self):
        """Internal unowned tree, including views into spare-capacity bank storage."""
        return dict(
            schema=3,
            kind="cliste-native-visual-recurrence",
            scheme=SCHEME,
            identity=self.identity,
            dim=self.dim,
            local_capacity=self.local_capacity,
            config=asdict(self.config),
            shapes=SHAPES,
            banks={"arrangements": self.arrangements.state(copy=False)},
            support=self.support,
            occurrences=self._occurrences,
            acquired_episodes=self.acquired_episodes,
            acquired_base=self.acquired_base,
            support_base=self.support_base,
            acquisition_sources=self.acquisition_sources,
        )

    def state(self, *, copy=True):
        """Export an owned CPU snapshot, or borrow state for synchronous saving.

        ``copy=False`` requires exclusive access: neither this recurrence nor the
        returned state may be mutated until synchronous ``torch.save`` finishes.
        It is not a snapshot for concurrent/background saving. Occurrence and
        support tensors are borrowed; active bank prefixes alone become compact,
        owned CPU tensors so serialization cannot retain unused bank capacity.
        """
        if type(copy) is not bool:
            raise ValueError("state copy must be boolean")
        result = self._state()
        if copy:
            return _owned(result)
        result["banks"] = {"arrangements": self.arrangements.state()}
        return result

    @classmethod
    def _from_state(
        cls, codec, local_capacity, state, *, history: Memory, episode_count, local_count
    ):
        """Restore learned metadata before validating the captured history boundary."""
        expected = {
            "schema",
            "kind",
            "scheme",
            "identity",
            "dim",
            "local_capacity",
            "config",
            "shapes",
            "banks",
            "support",
            "occurrences",
            "acquired_episodes",
            "acquired_base",
            "support_base",
            "acquisition_sources",
        }
        if (
            not isinstance(state, dict)
            or state.keys() != expected
            or type(state["schema"]) is not int
            or state["schema"] != 3
            or state["kind"] != "cliste-native-visual-recurrence"
            or state["scheme"] != SCHEME
            or tuple(state["identity"]) != tuple(codec.identity)
            or state["dim"] != codec.dim
            or state["local_capacity"] != local_capacity
            or state["shapes"] != SHAPES
        ):
            raise ValueError("incompatible recurrence namespace or schema")
        try:
            config = RecurrenceConfig(**state["config"])
        except (TypeError, KeyError) as error:
            raise ValueError("invalid recurrence configuration") from error
        result = cls(codec, local_capacity, config, history=history)
        if len(history) != episode_count:
            raise ValueError("recurrence episode count differs from learner history")
        if not isinstance(state["banks"], dict) or state["banks"].keys() != {"arrangements"}:
            raise ValueError("invalid recurrence banks")
        try:
            result.arrangements.restore(
                state["banks"]["arrangements"],
                role_count=len(SHAPES),
            )
        except ValueError as error:
            raise ValueError("invalid recurrence bank values") from error
        if (
            not isinstance(state["support"], dict)
            or state["support"].keys() != result.support.keys()
        ):
            raise ValueError("invalid recurrence supports")
        for mode, expected_tensor in result.support.items():
            actual = state["support"][mode]
            if (
                not isinstance(actual, torch.Tensor)
                or actual.dtype != torch.int64
                or actual.shape != expected_tensor.shape
                or actual.device.type != "cpu"
                or (actual < 0).any()
            ):
                raise ValueError("invalid recurrence support tensor")
        if (
            type(state["acquired_base"]) is not int
            or state["acquired_base"] < 0
            or not isinstance(state["support_base"], dict)
            or state["support_base"].keys() != result.support.keys()
            or not isinstance(state["acquisition_sources"], list)
            or any(
                source is not None and (not isinstance(source, str) or len(source) > 1024)
                for source in state["acquisition_sources"]
            )
        ):
            raise ValueError("invalid historical recurrence support")
        for mode, expected_tensor in result.support.items():
            actual = state["support_base"][mode]
            if (
                not isinstance(actual, torch.Tensor)
                or actual.dtype != torch.int64
                or actual.shape != expected_tensor.shape
                or actual.device.type != "cpu"
                or ((actual < 0) | (actual > state["acquired_base"])).any()
            ):
                raise ValueError("invalid recurrence support base tensor")
        if not isinstance(state["occurrences"], list):
            raise ValueError("invalid recurrence occurrences")
        previous = -1
        rebuilt = {mode: value.clone() for mode, value in state["support_base"].items()}
        acquired = state["acquired_base"]
        for record in state["occurrences"]:
            if not isinstance(record, dict) or record.keys() != {
                "pieces",
                "positions",
                "constituents",
                "arrangements",
                "episode",
                "source_id",
                "acquired",
                "proposed",
                "dimensions",
                "member_digest",
            }:
                raise ValueError("invalid recurrence occurrence fields")
            episode = record["episode"]
            if (
                type(episode) is not int
                or not previous < episode < episode_count
                or type(record["acquired"]) is not bool
                or not valid_digest(record["member_digest"])
            ):
                raise ValueError("invalid recurrence episode order")
            previous = episode
            if record["source_id"] is not None and (
                not isinstance(record["source_id"], str) or len(record["source_id"]) > 1024
            ):
                raise ValueError("invalid occurrence source provenance")
            height, width = record["dimensions"]
            if any(type(x) is not int or x < 1 for x in (height, width)):
                raise ValueError("invalid occurrence image dimensions")
            for key, columns in (("pieces", 3), ("positions", 3), ("constituents", 8)):
                value = record[key]
                if (
                    not isinstance(value, torch.Tensor)
                    or value.dtype != torch.int64
                    or value.device.type != "cpu"
                    or value.ndim != 2
                    or value.shape[1] != columns
                ):
                    raise ValueError("invalid occurrence coordinate/reference tensor")
            pieces, positions = record["pieces"], record["positions"]
            if (
                len(positions) > config.max_proposals
                or record["constituents"].shape != (len(positions), 8)
                or type(record["proposed"]) is not int
                or record["proposed"] < len(positions)
                or ((pieces[:, 0] < -1) | (pieces[:, 0] >= local_count)).any()
                or ((record["constituents"] < -1) | (record["constituents"] >= local_count)).any()
                or ((positions[:, 2] < 0) | (positions[:, 2] >= len(SHAPES))).any()
            ):
                raise ValueError("invalid occurrence handles or sampling counts")
            for coordinates in (pieces[:, 1:], positions[:, :2]):
                if (
                    (coordinates < 0).any()
                    or (coordinates[:, 0] >= height).any()
                    or (coordinates[:, 1] >= width).any()
                    or (coordinates % 8 != 0).any()
                ):
                    raise ValueError("invalid occurrence cell coordinates")
            if len(pieces[:, 1:].unique(dim=0)) != len(pieces) or len(
                positions.unique(dim=0)
            ) != len(positions):
                raise ValueError("duplicate occurrence sensors or arrangements")
            ids = record["arrangements"]
            if (
                not isinstance(ids, torch.Tensor)
                or ids.dtype != torch.int64
                or ids.device.type != "cpu"
                or ids.shape != (len(positions),)
                or ((ids < -1) | (ids >= result.arrangements.n)).any()
            ):
                raise ValueError("invalid arrangement occurrence handles")
            if record["acquired"]:
                acquired += 1
                for mode, ids in (
                    ("pieces", pieces[:, 0]),
                    ("arrangements", record["arrangements"]),
                ):
                    rebuilt[mode][ids[ids >= 0].unique()] += 1
        if (
            type(state["acquired_episodes"]) is not int
            or state["acquired_episodes"] != acquired
            or len(state["acquisition_sources"]) != acquired
            or any(not torch.equal(rebuilt[mode], state["support"][mode]) for mode in rebuilt)
        ):
            raise ValueError("recurrence support differs from acquired occurrences")
        result.support = _owned(state["support"])
        result._occurrences = _owned(state["occurrences"])
        result.acquired_episodes = acquired
        result.acquired_base = state["acquired_base"]
        result.support_base = _owned(state["support_base"])
        result.acquisition_sources = list(state["acquisition_sources"])
        return result

    @torch.no_grad()
    def encode_query(self, mind, pixels, visibility=None, *, history=None):
        self.require_owner(mind, history)
        if history is None:
            history = mind.perception.history.read_view()
        if tuple(mind.perception.acquisition_codec.identity) != self.identity:
            raise ValueError("recurrence query codec namespace mismatch")
        if (
            pixels.dtype != torch.uint8
            or pixels.device.type != "cpu"
            or pixels.ndim != 3
            or pixels.shape[0] != 3
        ):
            raise ValueError("recurrence requires CPU uint8 RGB")
        if visibility is None:
            mask = torch.ones_like(pixels, dtype=torch.bool)
        else:
            mask = visibility
            if mask.ndim == 2:
                mask = mask[None].expand_as(pixels)
            if (
                mask.shape != pixels.shape
                or mask.dtype != torch.bool
                or mask.device.type != "cpu"
                or not torch.equal(mask[:1].expand_as(mask), mask)
            ):
                raise ValueError("visibility must be identical-channel boolean pixels")
        neutral = pixels.masked_fill(~mask, 128)
        collector = self.collector(neutral, direct=True)
        for where, features, _ in self.codec.regions(neutral):
            local_mask, _, _ = extract_regions(mask.to(torch.uint8), where)
            eligible = eligible_features(local_mask.to(self.device))
            handles, values = mind.perception.bank.match(
                features.reshape(-1, self.dim),
                torch.arange(64, device=self.device).repeat(len(features)),
            )
            collector.add(
                where,
                features,
                handles.reshape(-1, 64).cpu(),
                eligible,
                values[:, 0].reshape(-1, 64).cpu(),
            )
        self.require_owner(mind, history)
        return collector

    def _rank(
        self,
        mode,
        handles,
        similarities,
        mind,
        minimum,
        limit,
        *,
        history=None,
        evidence_denominator=None,
    ):
        self.require_owner(mind, history)
        if history is None:
            history = mind.perception.history.read_view()
        support = self.support[mode]
        weights = torch.zeros_like(support, dtype=torch.float32)
        valid = handles >= 0
        ids = handles[valid].cpu()
        if len(ids):
            values = similarities[valid].detach().cpu().clamp_min(0)
            weights.scatter_reduce_(0, ids, values, reduce="amax", include_self=True)
        weights[support < minimum] = 0
        match_values = weights.clone()
        weights *= 1 + torch.log((1 + self.acquired_episodes) / (1 + support.float()))
        total = float(weights.sum())
        if mode not in self._posting_cache:
            pairs = []
            for record in self._occurrences:
                ids = record["pieces"][:, 0] if mode == "pieces" else record[mode]
                ids = ids[ids >= 0].unique()
                if len(ids):
                    pairs.append(torch.stack((torch.full_like(ids, record["episode"]), ids), 1))
            self._posting_cache[mode] = (
                torch.cat(pairs) if pairs else torch.empty((0, 2), dtype=torch.int64)
            )
        pairs = self._posting_cache[mode]
        eligible = history.eligible_indices
        scores = torch.zeros(len(history))
        if len(pairs) and total > 0:
            scores.index_add_(0, pairs[:, 0], weights[pairs[:, 1]] / total)
        ordinals = torch.tensor(eligible, dtype=torch.long)
        ordering = ordinals[torch.argsort(scores[ordinals], descending=True, stable=True)].tolist()[
            :limit
        ]
        records = {record["episode"]: record for record in self._occurrences}
        ranked = []
        for episode in ordering:
            evidence = []
            record = records.get(episode)
            if record is not None:
                ids = record["pieces"][:, 0] if mode == "pieces" else record[mode]
                seen = set()
                for i, handle in enumerate(ids.tolist()):
                    if handle < 0 or handle in seen or weights[handle] <= 0:
                        continue
                    seen.add(handle)
                    if mode == "pieces":
                        y, x = record["pieces"][i, 1:].tolist()
                        height = width = 1
                    else:
                        y, x, shape = record["positions"][i].tolist()
                        height, width = SHAPES[shape]
                    evidence.append(
                        dict(
                            handle=handle,
                            box=[
                                max(0, x - 7),
                                max(0, y - 7),
                                min(record["dimensions"][1], x + 8 * (width - 1) + 15)
                                - max(0, x - 7),
                                min(record["dimensions"][0], y + 8 * (height - 1) + 15)
                                - max(0, y - 7),
                            ],
                            similarity=float(match_values[handle]),
                            weight=float(weights[handle] / total),
                            support=int(support[handle]),
                        )
                    )
                    if len(evidence) == 8:
                        break
            ranked.append(dict(episode=episode, score=float(scores[episode]), evidence=evidence))
        self.require_owner(mind, history)
        group = dict(
            status="matched" if total > 0 else "insufficient_support",
            scores=ranked,
            matched_handles=int((weights > 0).sum()),
        )
        if evidence_denominator is not None:
            # Compare the unnormalized supported-handle mass on common input
            # slots while preserving the ordinary normalized overlap for audit.
            scale = total / evidence_denominator if evidence_denominator else 0.0
            for row in ranked:
                row["native_overlap_score"] = row["score"]
                row["score"] *= scale
            group.update(
                evidence_mass=total,
                denominator=evidence_denominator,
                evidence_per_sample=scale,
                supported_handle_ids=(weights > 0).nonzero().flatten().tolist(),
            )
        return group

    @torch.no_grad()
    def query(self, mind, pixels, visibility=None, *, min_support=None, limit=10):
        self.require_owner(mind)
        minimum = self.config.min_support if min_support is None else min_support
        if type(minimum) is not int or minimum < 1 or type(limit) is not int or limit < 1:
            raise ValueError("invalid recurrence retrieval support/limit")
        history = mind.perception.history.read_view()
        query = self.encode_query(mind, pixels, visibility, history=history)
        metadata = query.metadata()
        handles = metadata["pieces"][:, 0]
        result = {
            "pieces": self._rank(
                "pieces",
                handles,
                torch.tensor(query.piece_similarities),
                mind,
                minimum,
                limit,
                history=history,
            )
        }
        slots = metadata["positions"][:, 2].to(self.device)
        ids, values = self.arrangements.match(query.arrangements, slots)
        result["arrangements"] = self._rank(
            "arrangements", ids, values[:, 0], mind, minimum, limit, history=history
        )
        direct_scores = dict.fromkeys(history.eligible_indices, 0.0)
        if query.direct:
            raw = torch.stack(query.direct).to(self.device)
            raw = raw / raw.norm(dim=1, keepdim=True).clamp_min(1e-20)
            support = torch.tensor(query.direct_support, device=self.device, dtype=torch.float32)
            support /= support.sum()
            for episode in history.eligible_indices:
                maxima = torch.full((len(raw),), -1.0, device=self.device)
                count = history.region_count_at(episode)
                for start in range(0, count, self.config.query_batch):
                    stop = min(start + self.config.query_batch, count)
                    candidates = history.decoded_regions_at(episode, start, stop).to(self.device)
                    candidates /= candidates.norm(dim=1, keepdim=True).clamp_min(1e-20)
                    maxima = torch.maximum(maxima, (raw @ candidates.conj().T).real.max(1).values)
                direct_scores[episode] = float((maxima * support).sum())
        ordering = sorted(direct_scores, key=lambda episode: (-direct_scores[episode], episode))[
            :limit
        ]
        result["direct"] = dict(
            status="matched" if query.direct else "insufficient_support",
            scores=[
                dict(episode=episode, score=direct_scores[episode], evidence=[])
                for episode in ordering
            ],
        )
        result["query"] = dict(
            eligible_cells=len(metadata["pieces"]),
            proposals=len(metadata["positions"]),
            total_proposals=query.total_proposals,
            direct_regions=len(query.direct),
            eligible_regions=query.eligible_regions,
            direct_truncated=len(query.direct) < query.eligible_regions,
            direct_cells=sum(query.direct_support),
            min_support=minimum,
            hidden_pixels=int((~visibility).sum()) if visibility is not None else 0,
        )
        self.require_owner(mind, history)
        return result
