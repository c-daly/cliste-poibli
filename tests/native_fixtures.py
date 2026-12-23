"""Synthetic runtime fixtures with no dependency on experiment repositories."""

import pytest
import torch

from cliste.codecs.perception import configure_perceptual_execution
from cliste.codecs.vision import NativeModel, _NativeNet
from cliste.codecs.features import FeatureCodec
from cliste.core.memory import Memory
from cliste.life.visual.history import NativeHistoryStore, iter_packed_encounters
from cliste.codecs.visual_storage import PackedArchive, PackedPerceptCodec
from perception_reference import checkpoint_state


@pytest.fixture(scope="module", autouse=True)
def execution():
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.get_num_threads(),
    )
    try:
        configure_perceptual_execution()
        torch.set_num_threads(2)
        yield
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        torch.backends.cuda.matmul.allow_tf32 = before[2]
        torch.backends.cudnn.allow_tf32 = before[3]
        torch.backends.cudnn.benchmark = before[4]
        torch.set_num_threads(before[5])


@pytest.fixture
def codec(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(122)
        net = _NativeNet(64).float()
        net.load_state_dict(checkpoint_state(64), strict=False)
        original = NativeModel(net, 2.3, "e" * 64)
    path = tmp_path / "codec.pt"
    checksum = original.save(path)
    return FeatureCodec(NativeModel.load(path, expected_sha256=checksum))


def picture(height=73, width=97, seed=1):
    return torch.randint(
        256, (3, height, width), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)
    )


def assert_state(left, right):
    if isinstance(left, torch.Tensor):
        assert left.shape == right.shape and left.dtype == right.dtype
        assert torch.equal(
            left.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
            right.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        )
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_state(a, b)
    else:
        assert left == right


def install_visual_records(mind, records, *, times=None, clock=None):
    """Construct a fresh controlled history from supplied packed fixture records.

    The live common memory exposes immutable retained content. Numerical
    controls that used to rewrite a mutable legacy record instead enroll the
    intended complete set of actual encoded encounters before a query. This
    also makes an explicit different history owner available to stale-view tests.
    """
    visual = mind.perception
    packer = PackedPerceptCodec(
        visual.codec, 8, allowed_identities=visual.history.allowed_identities
    )
    archive = PackedArchive.from_records(packer, records)
    times = mind.contexts if times is None else times
    clock = mind.context.state()["vector"] if clock is None else clock
    history = Memory.from_history(mind.givens, clock, iter_packed_encounters(archive, times))
    if mind.device.type != "cpu":
        history = Memory.from_state(history.state(), device=mind.device)
    mind.memory = history
    visual.history = NativeHistoryStore(
        visual.codec, history, allowed_identities=packer.allowed_identities
    )


def replace_visual_record(mind, index, record):
    records = mind.perception.history.episodes
    records[index] = record
    install_visual_records(mind, records)
