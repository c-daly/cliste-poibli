"""Recall an experienced displacement from an encounter and an action from that goal."""

import json
from pathlib import Path

import torch

from cliste.codecs.vision import NativeModel
from cliste.codecs.features import FeatureCodec
from cliste.life.visual.snapshot import components, restore as restore_visual_mind
from cliste.life.visual.perception import create_visual_mind
from cliste.core.snapshot_io import atomic_save
from cliste.life.track_motion import TrackMotion


class SensorimotorLoop:
    """Connect sensory recall and measured track interventions in one life."""

    def __init__(self, mind):
        self.mind = mind
        self.track_motion = TrackMotion(mind)
        self.track_motion.validate()

    @property
    def motor(self):
        return self.track_motion.motor

    @property
    def levels(self):
        return self.track_motion.levels

    @classmethod
    def open(cls, assets, saved=None, *, device="cpu"):
        """Open a continuing life with the supplied visual codec and sensory experience."""
        assets = Path(assets)
        config = json.loads((assets / "codecs.json").read_text())
        vision = FeatureCodec(
            NativeModel.load(
                assets / "vision.pt", expected_sha256=config["vision_sha256"], device=device
            )
        )
        if vision.dim != 2048:
            raise ValueError("the sensorimotor life requires a 2048-coordinate vision codec")
        if saved is not None:
            state = torch.load(saved, map_location="cpu", weights_only=True)
            return cls(restore_visual_mind(vision, state))
        loop = cls(create_visual_mind(vision, max_patterns=config["max_patterns"]))
        loop.mind.perception.enable_audio(config["audio"])
        # Each row contains starting motion, track speeds and measured XY endpoints.
        samples = torch.tensor(json.loads((assets / "moves.json").read_text()), dtype=torch.float64)
        if samples.numel():
            if samples.ndim != 2 or samples.shape[1] != 8:
                raise ValueError("expected motion, tracks and XY endpoints for each movement")
            for motion, tracks, before, after in samples.reshape(-1, 4, 2):
                loop.track_motion.remember(motion, tracks, before, after)
        return loop

    def save(self, path):
        state = self.mind.state()
        self.track_motion.validate_checkpoint(components(state)[0]["memory"]["history"])
        return atomic_save(path, state)

    def remember_sound(self, episode, samples):
        """Record the sound and its actual relationship to the earlier encounter."""
        self.mind.perception.remember_audio(samples, episode)

    def sounds_at(self, episode):
        """Read the actual acoustic vectors from common retained membership."""
        return self.mind.perception.sounds_at(episode)

    def image_episodes(self, frame):
        """Return every occurrence with this familiar visual overview, in acquisition order."""
        reader = self.mind.perception.history.read_view()
        if not reader.eligible_indices:
            return []
        cue = self.mind.perception.codec.envelope(frame)["overview"].cpu()
        return reader.match_overview(cue)

    def remember_move(self, episode, motion, tracks, displacement):
        """Record an intervention with optional measured XY in starting body axes."""
        return self.track_motion.remember(motion, tracks, (0.0, 0.0), displacement, episode=episode)

    def movement(self, motion, *, displacement=None, episode=None):
        """Return the recalled track pair and occurrence, or None for an unsupported request."""
        return self.track_motion.movement(motion, displacement=displacement, episode=episode)
