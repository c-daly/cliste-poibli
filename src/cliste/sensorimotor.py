"""Recall an experienced displacement from an encounter and an action from that goal."""

import json
from pathlib import Path

import torch

from cliste.core.vsa import bind, unbind
from cliste.codecs.vision import NativeModel
from cliste.native.cues import exact_matches
from cliste.codecs.features import FeatureCodec
from cliste.native.mind import NativeMind
from cliste.core.snapshot_io import atomic_save
from cliste.codecs.track_pairs import TrackPairs
from cliste.codecs.tracks import TRACK_LEVELS, TRACKS, spatial_frequencies


def _xy(values):
    pair = torch.as_tensor(values, dtype=torch.float64, device="cpu")
    if pair.shape != (2,) or not pair.isfinite().all():
        raise ValueError("expected two finite values")
    return pair


class SensorimotorLoop:
    """One native perceptual life and its measured 0.60 s Skala track interventions."""

    def __init__(self, mind):
        self.mind = mind
        self.motor = TrackPairs(spatial_frequencies())
        self.levels = torch.tensor(TRACK_LEVELS, dtype=torch.float64)

    @classmethod
    def open(cls, assets, saved=None, *, device="cpu"):
        """Open the exported visual checkpoint, sound calibration and learned motor bank."""
        assets = Path(assets)
        config = json.loads((assets / "codecs.json").read_text())
        vision = FeatureCodec(
            NativeModel.load(
                assets / "vision.pt", expected_sha256=config["vision_sha256"], device=device
            )
        )
        if saved is not None:
            state = torch.load(saved, map_location="cpu", weights_only=True)
            return cls(NativeMind.from_state(vision, state))
        loop = cls(NativeMind(vision, max_patterns=config["max_patterns"]))
        loop.mind.enable_audio(config["audio"])
        # Each row contains starting motion, track speeds and measured XY endpoints.
        samples = torch.tensor(json.loads((assets / "moves.json").read_text()), dtype=torch.float64)
        motion, tracks, before, after = samples.split(2, dim=-1)
        loop.mind.actions, _ = loop.motor.transition(
            loop.motor.state(motion), tracks, before, after
        )
        return loop

    def save(self, path):
        return atomic_save(path, self.mind.state())

    def remember_sound(self, episode, samples):
        """Also retain the exact reverse link for reading sound from an image."""
        row = self.mind.remember_audio(samples, episode)["audio_row"]
        self.mind.sound_occurrences.setdefault(episode, []).append(row)

    def sounds_at(self, episode):
        """Read normalized acoustic vectors by removing the known time term from each row."""
        context = self._context(episode)
        rows = self.mind.sound_occurrences.get(episode, [])
        if not rows:
            return []
        audio = self.mind.audio
        sounds = audio.rows[rows] - bind(audio.lift_context(context), audio.roles[1])
        return list(unbind(sounds, audio.roles[0]))

    def image_episodes(self, frame):
        """Return every occurrence with this familiar visual overview, in acquisition order."""
        if not self.mind.size:
            return []
        cue = self.mind.codec.envelope(frame)["overview"].cpu()
        overviews = torch.stack([r["overview"] for r in self.mind.memory.episodes])
        return exact_matches(cue, overviews).tolist()

    def _context(self, episode):
        if type(episode) is not int or not 0 <= episode < self.mind.size:
            raise ValueError("expected an observed episode")
        return self.mind.contexts[episode].cpu()

    def remember_move(self, episode, motion, tracks, displacement):
        """Attach one measured outcome to its ending encounter. XY uses starting body axes."""
        context = self._context(episode)
        if episode in self.mind.outcomes:
            raise ValueError("this encounter already has a movement")
        offered = self.levels.new_tensor(TRACKS)
        match = torch.isclose(offered, _xy(tracks), rtol=0, atol=1e-7).all(dim=1)
        if not match.any():
            raise ValueError("track pair outside the learned command set")
        tracks = offered[match][0]
        xy = _xy(displacement)
        record, effect = self.motor.transition(
            self.motor.state(_xy(motion)), tracks, torch.zeros_like(xy), xy
        )
        bound = bind(effect, context)
        self.mind.actions = torch.cat((self.mind.actions, record[None]))
        self.mind.outcomes[episode] = bound

    def movement(self, motion, *, displacement=None, episode=None):
        """Return the recalled track pair and occurrence, or None for an unsupported request."""
        if (episode is None) == (displacement is None):
            raise ValueError("supply one displacement or one remembered episode")
        if episode is None:
            goal = self.motor.translation(_xy(displacement))
        else:
            context = self._context(episode)
            if episode not in self.mind.outcomes:
                return None
            goal = unbind(self.mind.outcomes[episode], context)
        answer = self.motor.recall_tracks(
            self.mind.actions, state=self.motor.state(_xy(motion)), effect=goal, levels=self.levels
        )
        if answer is None or tuple(answer["tracks"]) not in TRACKS:
            return None
        return answer
