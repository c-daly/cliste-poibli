"""Codecs can be used with just the core and encoded input libraries."""

from pathlib import Path
import subprocess
import sys

import cliste.codecs
import cliste.core


def test_codecs_are_independent_of_research_viewers_and_recordings(tmp_path):
    roots = {str(Path(m.__file__).resolve().parents[2]) for m in (cliste.codecs, cliste.core)}
    probe = """
import importlib
from pathlib import Path
import pkgutil
import sys
sys.path[:0] = sys.argv[1:]
import torch

class Unavailable:
    def find_spec(self, fullname, path, target=None):
        for name in ("experiments", "spikes", "cliste.native", "cliste.experiments",
                     "cliste.viewer", "cliste.observer", "cliste.life", "av", "fastapi"):
            if fullname == name or fullname.startswith(name + "."):
                raise AssertionError("unexpected dependency " + fullname)

sys.meta_path.insert(0, Unavailable())
from cliste import codecs
modules = {item.name for item in pkgutil.iter_modules(codecs.__path__)}
assert {"audio_pair", "frames", "text", "lidar", "vision", "patches"} <= modules
for module in sorted(modules):
    importlib.import_module("cliste.codecs." + module)
from cliste.core import Memory
from cliste.codecs.text import utf8_vectors, read_utf8
m = Memory()
w = m.observe(utf8_vectors("rain"))
assert read_utf8(m.parts(w)) == "rain"
"""
    packages = [p for p in sys.path if Path(p).name in {"site-packages", "dist-packages"}]
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, *sorted(roots), *packages],
        cwd=tmp_path,
        check=True,
    )
