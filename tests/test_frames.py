import numpy as np
import pytest
import torch

from cliste.codecs.frames import ClipError, load_clip, patches, picture, square


def test_landscape_video_is_centre_cropped_to_64(tmp_path, make_video):
    frames = np.zeros((6, 64, 96), dtype=np.uint8)
    frames[:, :, 16:80] = 255  # only the centre square is white
    clip = load_clip(make_video(tmp_path / "wide.mp4", frames), side=64)
    assert clip.frames.shape == (6, 64, 64)
    assert clip.frames.dtype == torch.float32
    assert float(clip.frames.mean()) > 0.9  # the black sides were cropped away
    assert clip.fps == pytest.approx(10.0)
    assert clip.name == str((tmp_path / "wide.mp4").resolve()) and len(clip) == 6


def test_portrait_video_is_centre_cropped(tmp_path, make_video):
    frames = np.zeros((6, 96, 64), dtype=np.uint8)
    frames[:, 16:80, :] = 255
    clip = load_clip(make_video(tmp_path / "tall.mp4", frames), side=64)
    assert clip.frames.shape == (6, 64, 64)
    assert float(clip.frames.mean()) > 0.9


def test_missing_and_unreadable_videos_raise_clip_error(tmp_path):
    with pytest.raises(ClipError, match="no such video"):
        load_clip(tmp_path / "absent.mp4", side=64)
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"this is not a video")
    with pytest.raises(ClipError):
        load_clip(junk, side=64)


def test_square_scales_grayscale_to_unit_range():
    out = square(np.full((10, 20), 255, dtype=np.uint8), side=4)
    assert out.shape == (4, 4) and torch.allclose(out, torch.ones(4, 4))


def test_patch_order_is_row_major_and_picture_inverts_it():
    frames = torch.rand(3, 64, 64)
    p = patches(frames, grid=16, patch=4)
    assert p.shape == (3, 256, 16)
    row, col = 5, 11
    assert torch.equal(
        p[1, row * 16 + col], frames[1, row * 4 : row * 4 + 4, col * 4 : col * 4 + 4].flatten()
    )
    assert torch.equal(picture(p[2], grid=16, patch=4), frames[2])


def test_colour_video_frames_have_three_channels(tmp_path, make_video):
    frames = np.zeros((4, 64, 96), dtype=np.uint8)
    frames[:, :, 16:80] = 200
    clip = load_clip(make_video(tmp_path / "c.mp4", frames), side=32, channels=3)
    assert clip.frames.shape == (4, 32, 32, 3)
    means = clip.frames.mean((0, 1, 2))
    assert float((means - means.mean()).abs().max()) < 0.05  # a grey video: R, G and B agree


def test_square_handles_colour_images():
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    img[..., 0] = 255
    out = square(img, side=4)
    assert out.shape == (4, 4, 3)
    assert torch.allclose(out[..., 0], torch.ones(4, 4)) and float(out[..., 1:].abs().max()) == 0.0


def test_square_takes_a_read_only_image_without_a_warning(recwarn):
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img.flags.writeable = False  # square and contiguous: the crop used to be this very array
    out = square(img, side=4)
    assert out.shape == (4, 4, 3)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_colour_patches_and_picture_invert_each_other():
    frames = torch.rand(2, 64, 64, 3)
    p = patches(frames, 16, 4)
    assert p.shape == (2, 256, 48)
    assert torch.equal(picture(p[1], 16, 4, channels=3), frames[1])
    assert torch.equal(
        p[0, 0].reshape(4, 4, 3), frames[0, :4, :4]
    )  # pixels row-major, channels last
