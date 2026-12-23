"""Check exactly what an embedded process receives from the library build."""

from pathlib import Path
import subprocess
import sys
import tomllib

from libraries.build import REQUIRES, SOURCE, VERSION, stage


def test_wheels_share_sources_and_own_disjoint_modules(tmp_path):
    files = set()
    for name in REQUIRES:
        project = tmp_path / name
        stage(name, project)
        metadata = tomllib.loads((project / "pyproject.toml").read_text())["project"]
        assert metadata["name"] == f"cliste-{name}" and metadata["version"] == VERSION
        for path in (project / "cliste").rglob("*.py"):
            rel = path.relative_to(project / "cliste")
            assert rel not in files
            assert rel.parts[0] in {name, "boundary.py", "regions.py"}
            assert path.read_bytes() == (SOURCE / rel).read_bytes()
            files.add(rel)
    assert {
        Path("core/memory.py"),
        Path("codecs/audio_pair.py"),
        Path("codecs/perception_training.py"),
    } <= files


def test_core_loads_without_application_and_respects_host_allocator(tmp_path):
    stage("core", tmp_path)
    probe = """
import importlib.util, os, sys
sys.path[:0] = sys.argv[1:]
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
from cliste.core import Memory, Mind, sleep
assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
for part in ("cliste.cli", "cliste.codecs", "cliste.life", "cliste.native", "cliste.viewer", "cliste.experiments"):
    assert importlib.util.find_spec(part) is None
m = Memory()
m.observe(m.future(1))
life = Mind.from_memory(m)
assert sleep.sleep(life, budget=1, now_tick=life.now_tick()).replay.recent == [0]
"""
    packages = [p for p in sys.path if Path(p).name in {"site-packages", "dist-packages"}]
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, str(tmp_path), *packages],
        check=True,
        cwd=tmp_path,
    )
