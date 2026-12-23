"""The installed core operates on encoded observations without any specific sensor."""

from pathlib import Path
import importlib.util
import subprocess
import sys

import cliste.core


def test_native_namespace_is_retired():
    assert importlib.util.find_spec("cliste.native") is None


def test_encoded_life_runs_without_codecs_viewer_or_research(tmp_path):
    root = Path(cliste.core.__file__).resolve().parents[2]
    probe = """
from pathlib import Path
import sys
sys.path[:0] = sys.argv[1:]
import torch

class Unavailable:
    def find_spec(self, fullname, path, target=None):
        for name in ("experiments", "spikes", "cliste.native", "cliste.codecs",
                     "cliste.experiments", "cliste.viewer", "cliste.observer", "cliste.life"):
            if fullname == name or fullname.startswith(name + "."):
                raise AssertionError("unexpected dependency " + fullname)

sys.meta_path.insert(0, Unavailable())
from cliste.core import Memory, Mind, snapshot
from cliste.core.replay import replay
from cliste.core.sleep import sleep
from cliste.core.tensors import byte_equal

gen = torch.Generator().manual_seed(912)
a, b, c = torch.randn(3, 2048, dtype=torch.complex64, generator=gen)
memory = Memory()
w = memory.observe(torch.stack((a, b)), ticks=5)
mind = Mind.from_memory(memory)
memory.observe(torch.stack((a, c)), ticks=3)
assert len(memory.lookup([a])[0]) == 2
assert byte_equal(memory.lookup([b])[0], w[None])
assert replay(mind, 1, mind.now_tick()).recent == [1]
assert sleep(mind, budget=1, now_tick=mind.now_tick()).replay.recent == [1]
snapshot.save(mind, Path.cwd())
resumed = snapshot.load(Path.cwd())
assert byte_equal(resumed.memory.parts(w), torch.stack((a,b)))
assert resumed.now_tick() == 8
assert byte_equal(resumed.memory.goal(w, resumed.memory.future(7)), memory.goal(w, memory.future(7)))
"""
    packages = [p for p in sys.path if Path(p).name in {"site-packages", "dist-packages"}]
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, str(root), *packages],
        cwd=tmp_path,
        check=True,
    )
