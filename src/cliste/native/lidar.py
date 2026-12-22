"""Experimental planar LiDAR. A saved temporal key binds a reversible scan vector."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch

from cliste.core.host import to_host
from cliste.core.vsa import bind, unbind
from cliste.native.cues import exact_matches
from cliste.core.tensors import content_digest


from cliste.codecs.lidar import ScanGeometry, encode_scan, decode_scan


def answer(indices):
    if len(indices) == 1:
        return dict(status="accepted", episode=int(indices[0]))
    return dict(status="ambiguous" if len(indices) else "unrecognized", episode=None)


class LidarMemory:
    def __init__(self, geometry, contexts, bound):
        self.geometry, self.contexts, self.bound = geometry, contexts, bound

    @staticmethod
    def _pair_context(mind, episode):
        if mind._codec_trial is not None:
            raise ValueError("LiDAR image cues require a single visual codec")
        if type(episode) is not int or not 0 <= episode < mind.size:
            raise ValueError("LiDAR pairing requires an observed episode")
        return mind.contexts[episode : episode + 1].cpu()

    @classmethod
    def remember(cls, mind, scan, episode):
        context = cls._pair_context(mind, episode)
        geometry, vector, _ = encode_scan(scan, mind.spec.time_dim)
        return cls._pair(mind, episode, geometry, context, bind(vector[None], context))

    def replay_pair(self, mind, episode):
        """Reuse the next binding exactly. Pairing order can differ from image order."""
        context = self._pair_context(mind, episode)
        index = 0 if mind.lidar is None else len(mind.lidar.bound)
        if not torch.equal(context, self.contexts[index : index + 1]):
            raise ValueError("recorded LiDAR context differs from replay")
        row = self.bound[index : index + 1].clone()
        return self._pair(mind, episode, self.geometry, context, row)

    @classmethod
    def _pair(cls, mind, episode, geometry, context, row):
        memory = mind.lidar
        if memory is None:
            memory = cls(geometry, context.clone(), row)
        else:
            if memory.geometry != geometry:
                raise ValueError("LiDAR sensor frame or beam geometry changed")
            existing = exact_matches(context[0], memory.contexts)
            if len(existing):
                if len(existing) != 1 or not torch.equal(memory.bound[int(existing[0])], row[0]):
                    raise ValueError("episode already has a different scan")
                return dict(episode=episode, records=len(memory.bound))
            if len(memory.bound) >= 4096:
                raise ValueError("LiDAR record capacity reached")
            memory = cls(
                geometry, torch.cat((memory.contexts, context)), torch.cat((memory.bound, row))
            )
        mind.lidar = memory
        return dict(episode=episode, records=len(memory.bound))

    def _paired_images(self, mind, rows):
        """Group the actual linked episodes by exact retained visual content."""
        if not len(rows):
            return []
        keys = {ctx.contiguous().numpy().tobytes() for ctx in self.contexts[rows]}
        groups: dict[str, list[int]] = {}
        for episode, ctx in enumerate(mind.contexts.cpu()):
            if ctx.contiguous().numpy().tobytes() in keys:
                visual = content_digest(mind.memory.episodes[episode])
                groups.setdefault(visual, []).append(episode)
        return list(groups.values())

    def query(self, mind, scan, *, include_images=False):
        geometry, vector, hits = encode_scan(scan, mind.spec.time_dim)
        if self.geometry != geometry:
            raise ValueError("LiDAR sensor frame or beam geometry changed")
        if not hits:
            result = dict(status="insufficient_returns", episode=None)
            return {**result, "image_groups": []} if include_images else result
        rows = exact_matches(vector, unbind(self.bound, self.contexts))
        if len(rows) == 1:
            result = answer(exact_matches(self.contexts[int(rows[0])], mind.contexts.cpu()))
        else:
            result = answer(rows)
        if include_images:
            episode = result["episode"]
            result["image_groups"] = (
                [[episode]] if episode is not None else self._paired_images(mind, rows)
            )
        return result

    def from_image(self, mind, frame):
        visual = mind.codec.envelope(frame)["overview"].cpu()
        choice = answer(
            exact_matches(visual, torch.stack([r["overview"] for r in mind.memory.episodes]))
        )
        if choice["episode"] is None:
            return choice
        rows = exact_matches(mind.contexts[choice["episode"]].cpu(), self.contexts)
        if not len(rows):
            return dict(status="unpaired", episode=choice["episode"])
        i = int(rows.item())
        return dict(
            **choice, scan=decode_scan(self.geometry, unbind(self.bound[i], self.contexts[i]))
        )

    def state(self):
        return dict(
            schema=1, geometry=asdict(self.geometry), contexts=self.contexts, bound=self.bound
        )

    @classmethod
    def from_state(cls, state: dict[str, Any], mind):
        if (
            not isinstance(state, dict)
            or set(state) != {"schema", "geometry", "contexts", "bound"}
            or type(state["schema"]) is not int
            or state["schema"] != 1
            or not isinstance(state["geometry"], dict)
        ):
            raise ValueError("invalid LiDAR memory schema")
        geometry = ScanGeometry(**state["geometry"])
        ctx, bound = state["contexts"], state["bound"]
        if (
            not isinstance(ctx, torch.Tensor)
            or not isinstance(bound, torch.Tensor)
            or ctx.dtype != torch.complex64
            or bound.dtype != ctx.dtype
            or ctx.ndim != 2
            or bound.shape != ctx.shape
            or not 1 <= len(ctx) <= min(4096, mind.size)
            or ctx.shape[1] != mind.spec.time_dim
            or geometry.beams > ctx.shape[1]
            or not torch.isfinite(bound).all()
            or not torch.isfinite(ctx).all()
        ):
            raise ValueError("invalid LiDAR vectors")
        # Verify each saved key is unique and belongs to an actual native episode.
        life_keys = {row.contiguous().numpy().tobytes() for row in mind.contexts.cpu()}
        keys = {row.contiguous().numpy().tobytes() for row in ctx.cpu()}
        if len(keys) != len(ctx) or not keys.issubset(life_keys):
            raise ValueError("unlinked or duplicate LiDAR context")
        return cls(geometry, to_host(ctx), to_host(bound))
