"""Public URL intake remains bounded and contributes pixels, not textual sidecars."""

from dataclasses import replace
import hashlib
import io
from pathlib import Path
import socket
import time
from types import SimpleNamespace
import zipfile

import av
import numpy as np
from PIL import Image
import pytest

from cliste.native import media_sources as media


def png(width=43, height=29, color="red"):
    output = io.BytesIO()
    Image.new("RGB", (width, height), color).save(output, format="PNG")
    return output.getvalue()


class Response:
    def __init__(self, encoded=b"", *, status=200, headers=None):
        self.body = io.BytesIO(encoded)
        self.status = status
        self.headers = headers or {}
        self.closed = False
        self.timeouts = []

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, count):
        return self.body.read(count)

    def read1(self, count):
        return self.body.read(count)

    def set_read_timeout(self, timeout):
        self.timeouts.append(timeout)

    def close(self):
        self.closed = True


def downloaded(monkeypatch, encoded, content_type="image/png", *, headers=None):
    response = Response(encoded, headers={"Content-Type": content_type, **(headers or {})})
    connection = SimpleNamespace(closed=False)
    connection.close = lambda: setattr(connection, "closed", True)
    monkeypatch.setattr(media, "_request", lambda url, options, **kw: (connection, response, url))
    return response, connection


def test_direct_image_preserves_bytes_native_resolution_and_observer_provenance(monkeypatch):
    encoded = png()
    response, connection = downloaded(monkeypatch, encoded)
    updates = []
    result = list(media.iter_url_images("https://example.com/picture.png", progress=updates.append))
    assert len(result) == 1
    assert result[0].image_bytes == encoded
    assert result[0].filename == "picture.png"
    assert result[0].provenance == {
        "requested_url": "https://example.com/picture.png",
        "resolved_url": "https://example.com/picture.png",
        "source_sha256": hashlib.sha256(encoded).hexdigest(),
        "image_sha256": hashlib.sha256(encoded).hexdigest(),
        "source_kind": "image",
        "download_bytes": len(encoded),
        "width": 43,
        "height": 29,
        "ordinal": 0,
    }
    assert updates[-1] == {"phase": "complete", "items": 1}
    assert response.closed and connection.closed


def test_observer_dimensions_follow_native_exif_orientation_without_reencoding(monkeypatch):
    output = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (43, 29), "red").save(output, format="JPEG", exif=exif)
    encoded = output.getvalue()
    downloaded(monkeypatch, encoded, "image/jpeg")
    item = list(media.iter_url_images("https://example.com/photo.jpg"))[0]
    assert item.image_bytes == encoded
    assert (item.provenance["width"], item.provenance["height"]) == (29, 43)


def test_zip_is_deterministic_ignores_sidecars_and_never_extracts_paths(monkeypatch, tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("z-last.png", png(color="blue"))
        archive.writestr("../../never-extract.png", png(color="green"))
        archive.writestr("caption.txt", "a helpful semantic answer that must not be consumed")
        archive.writestr("metadata.json", '{"answer": "cat"}')
    downloaded(monkeypatch, buffer.getvalue(), "application/zip")
    monkeypatch.setattr(media.tempfile, "tempdir", str(tmp_path))
    result = list(media.iter_url_images("https://example.com/images.zip"))
    assert [item.filename for item in result] == ["never-extract.png", "z-last.png"]
    assert [item.provenance["ordinal"] for item in result] == [0, 1]
    assert result[0].provenance["archive_member"] == "../../never-extract.png"
    assert "caption" not in repr([item.provenance for item in result])
    assert list(tmp_path.iterdir()) == []


def test_zip_item_limit_is_a_prefix_and_early_close_cleans_download(monkeypatch, tmp_path):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for index in range(3):
            archive.writestr(f"{index}.png", png())
    downloaded(monkeypatch, output.getvalue(), "application/zip")
    monkeypatch.setattr(media.tempfile, "tempdir", str(tmp_path))
    iterator = media.iter_url_images(
        "https://example.com/images.zip", options=media.SourceOptions(max_items=1)
    )
    assert next(iterator).filename == "0.png"
    assert len(list(tmp_path.iterdir())) == 1
    iterator.close()
    assert not list(tmp_path.iterdir())
    downloaded(monkeypatch, output.getvalue(), "application/zip")
    assert (
        len(
            list(
                media.iter_url_images(
                    "https://example.com/images.zip", options=media.SourceOptions(max_items=1)
                )
            )
        )
        == 1
    )


def test_zip_expanded_byte_limit_includes_skipped_sidecars(monkeypatch):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("image.png", png())
        archive.writestr("captions.txt", "a" * 10_000)
    downloaded(monkeypatch, output.getvalue(), "application/zip")
    with pytest.raises(media.MediaSourceError, match="expanded byte limit"):
        list(
            media.iter_url_images(
                "https://example.com/images.zip",
                options=media.SourceOptions(max_expanded_bytes=1000),
            )
        )


@pytest.mark.parametrize("headers", [{}, {"Content-Length": "100000"}])
def test_download_limit_catches_advertised_and_streamed_excess(monkeypatch, tmp_path, headers):
    response, connection = downloaded(monkeypatch, b"x" * 1000, headers=headers)
    monkeypatch.setattr(media.tempfile, "tempdir", str(tmp_path))
    with pytest.raises(media.MediaSourceError, match="download byte limit"):
        list(
            media.iter_url_images(
                "https://example.com/image.png", options=media.SourceOptions(max_download_bytes=100)
            )
        )
    assert response.closed and connection.closed
    assert not list(tmp_path.iterdir())


def test_cancel_during_download_closes_resources_and_cleans_temporary_data(monkeypatch, tmp_path):
    response, connection = downloaded(monkeypatch, b"x" * 150_000)
    monkeypatch.setattr(media.tempfile, "tempdir", str(tmp_path))
    stop = False

    def progress(update):
        nonlocal stop
        stop = update["phase"] == "downloading"

    with pytest.raises(media.ImportCancelled):
        list(
            media.iter_url_images(
                "https://example.com/a.png", cancelled=lambda: stop, progress=progress
            )
        )
    assert response.body.tell() == 64 * 1024
    assert response.closed and connection.closed
    assert not list(tmp_path.iterdir())


def test_trickling_download_checks_cancel_between_fragments(monkeypatch):
    response, connection = downloaded(monkeypatch, b"x" * 100_000)
    monkeypatch.setattr(response, "read", lambda count: pytest.fail("unbounded buffered read"))
    monkeypatch.setattr(response, "read1", lambda count: response.body.read(1))
    updates = []
    with pytest.raises(media.ImportCancelled):
        list(
            media.iter_url_images(
                "https://example.com/a.png",
                cancelled=lambda: bool(updates),
                progress=updates.append,
            )
        )
    assert response.body.tell() == 1
    assert response.closed and connection.closed


def test_trickling_download_read_timeout_tracks_remaining_deadline(monkeypatch):
    response, connection = downloaded(monkeypatch, b"x" * 100_000)
    clock = [0.0]
    monkeypatch.setattr(media.time, "monotonic", lambda: clock[0])

    def fragment(count):
        clock[0] += 0.6
        return response.body.read(1)

    monkeypatch.setattr(response, "read1", fragment)
    with pytest.raises(media.MediaSourceError, match="time limit"):
        list(
            media.iter_url_images(
                "https://example.com/a.png", options=media.SourceOptions(max_seconds=1)
            )
        )
    assert response.timeouts == pytest.approx([1.0, 0.4])
    assert response.closed and connection.closed


def test_large_image_is_rejected_without_resizing(monkeypatch):
    downloaded(monkeypatch, png())
    with pytest.raises(media.MediaSourceError, match="does not silently resize"):
        list(
            media.iter_url_images(
                "https://example.com/a.png", options=media.SourceOptions(max_pixels=100)
            )
        )


@pytest.mark.parametrize("format", ["GIF", "TIFF"])
def test_other_still_formats_convert_to_workspace_png_without_resize(monkeypatch, format):
    output = io.BytesIO()
    Image.new("RGB", (43, 29), "red").save(output, format=format)
    downloaded(monkeypatch, output.getvalue(), f"image/{format.lower()}")
    item = list(media.iter_url_images(f"https://example.com/picture.{format.lower()}"))[0]
    with Image.open(io.BytesIO(item.image_bytes)) as image:
        assert image.format == "PNG" and image.size == (43, 29)
    assert item.filename == "picture.png"
    assert item.provenance["source_image_format"] == format
    assert item.provenance["source_image_sha256"] == hashlib.sha256(output.getvalue()).hexdigest()
    assert item.provenance["image_sha256"] == hashlib.sha256(item.image_bytes).hexdigest()


def test_animated_gif_is_not_silently_reduced_to_one_still(monkeypatch):
    output = io.BytesIO()
    Image.new("RGB", (43, 29), "red").save(
        output, format="GIF", save_all=True, append_images=[Image.new("RGB", (43, 29), "blue")]
    )
    downloaded(monkeypatch, output.getvalue(), "image/gif")
    with pytest.raises(media.MediaSourceError, match="Animated or multipage"):
        list(media.iter_url_images("https://example.com/moving.gif"))


def test_invalid_content_reports_direct_media_requirement(monkeypatch):
    downloaded(monkeypatch, b"<html>A dataset landing page</html>", "text/html")
    with pytest.raises(media.MediaSourceError, match="direct image, ZIP or video"):
        list(media.iter_url_images("https://example.com/dataset"))


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "https://user:secret@example.com/a.png",
        "http://example.com/\nheader",
        "http://[fe80::1%25eth0]/image",
        "http://example.com\\@127.0.0.1/",
    ],
)
def test_invalid_urls_are_rejected_before_network(url):
    with pytest.raises(media.MediaSourceError):
        media._url_parts(url)


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.1.2.3",
        "172.16.0.1",
        "192.168.2.1",
        "169.254.169.254",
        "::1",
        "fc00::1",
        "224.0.0.1",
        "0.0.0.0",
    ],
)
def test_private_linklocal_loopback_and_multicast_destinations_rejected(monkeypatch, address):
    monkeypatch.setattr(
        media.socket,
        "getaddrinfo",
        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))],
    )
    with pytest.raises(media.MediaSourceError, match="public Internet"):
        media._public_addresses("source.example", 443)


def test_mixed_public_private_dns_is_rejected(monkeypatch):
    monkeypatch.setattr(
        media.socket,
        "getaddrinfo",
        lambda *a, **k: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))
            for address in ("8.8.8.8", "127.0.0.1")
        ],
    )
    with pytest.raises(media.MediaSourceError, match="public Internet"):
        media._public_addresses("source.example", 443)


def test_connection_uses_validated_numeric_address_without_dns_rebinding(monkeypatch):
    calls = []

    class Socket:
        def settimeout(self, value):
            pass

        def connect(self, address):
            calls.append(address)

        def close(self):
            pass

    monkeypatch.setattr(media.socket, "socket", lambda *args: Socket())
    monkeypatch.setattr(
        media.socket, "getaddrinfo", lambda *args, **kw: pytest.fail("second DNS lookup")
    )
    connection = media._PublicConnection(
        "http", "example.com", 80, 2, [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 80))]
    )
    connection.connect()
    assert calls == [("8.8.8.8", 80)]


def test_response_read_timeout_survives_connection_close_detachment():
    reader, writer = socket.socketpair()
    response = media._PublicResponse(reader)
    try:
        writer.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 4\r\n\r\ntest")
        response.begin()
        assert response.will_close
        # HTTPConnection closes its socket reference after returning this response;
        # the response's buffered file still owns the open descriptor.
        reader.close()
        response.set_read_timeout(0.5)
        assert response.read1(4) == b"test"
    finally:
        response.close()
        reader.close()
        writer.close()


def test_redirect_to_private_destination_is_rejected(monkeypatch):
    response = Response(status=302, headers={"Location": "http://127.0.0.1/private"})
    connections = []

    def resolve(host, port, **kwargs):
        address = "8.8.8.8" if host == "example.com" else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    class Connection:
        def __init__(self, *args):
            self.closed = False
            connections.append(self)

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return response

        def close(self):
            self.closed = True

    monkeypatch.setattr(media.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(media, "_PublicConnection", Connection)
    with pytest.raises(media.MediaSourceError, match="public Internet"):
        media._request("https://example.com/a.png", media.SourceOptions())
    assert len(connections) == 1 and connections[0].closed and response.closed


def tiny_video(path: Path):
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width, stream.height = 48, 32
        stream.pix_fmt = "yuv420p"
        for index in range(12):
            pixels = np.full((32, 48, 3), index * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_video_sampling_keeps_source_order_timestamps_and_native_dimensions(monkeypatch, tmp_path):
    source = tmp_path / "video.mp4"
    tiny_video(source)
    downloaded(monkeypatch, source.read_bytes(), "video/mp4")
    items = list(
        media.iter_url_images(
            "https://example.com/video.mp4",
            options=media.SourceOptions(start_seconds=0.5, end_seconds=2.5, sample_seconds=0.75),
        )
    )
    assert [item.provenance["frame_index"] for item in items] == [2, 5, 8]
    assert [item.provenance["media_time_seconds"] for item in items] == [0.5, 1.25, 2.0]
    assert [item.provenance["ordinal"] for item in items] == [0, 1, 2]
    assert items[0].provenance["start_seconds"] == 0.5
    assert items[0].provenance["end_seconds"] == 2.5
    assert items[0].provenance["sample_seconds"] == 0.75
    assert all(item.provenance["width"] == 48 and item.provenance["height"] == 32 for item in items)
    assert [
        np.asarray(Image.open(io.BytesIO(item.image_bytes))).mean() for item in items
    ] == sorted(np.asarray(Image.open(io.BytesIO(item.image_bytes))).mean() for item in items)


def test_video_no_selected_frames_is_visible_error(monkeypatch, tmp_path):
    source = tmp_path / "video.mp4"
    tiny_video(source)
    downloaded(monkeypatch, source.read_bytes(), "video/mp4")
    with pytest.raises(media.MediaSourceError, match="No video frames"):
        list(
            media.iter_url_images(
                "https://example.com/video.mp4",
                options=media.SourceOptions(start_seconds=5, end_seconds=6),
            )
        )


def test_video_decoder_rejects_downloaded_playlists(monkeypatch):
    playlist = (
        b"#EXTM3U\n#EXT-X-VERSION:3\n#EXTINF:10,\nhttp://127.0.0.1/private.ts\n#EXT-X-ENDLIST\n"
    )
    downloaded(monkeypatch, playlist, "video/mp4")
    with pytest.raises(media.MediaSourceError, match="Could not import media"):
        list(media.iter_url_images("https://example.com/fake.mp4"))


def test_youtube_missing_optional_tool_and_playlist_are_explicit(monkeypatch):
    monkeypatch.setattr(media, "_youtube_command", lambda: None)
    assert media.capabilities()["youtube"] is False
    with pytest.raises(media.MediaSourceError, match="optional yt-dlp"):
        list(media.iter_url_images("https://youtu.be/abcdefghijk"))
    with pytest.raises(media.MediaSourceError, match="without a playlist"):
        list(media.iter_url_images("https://www.youtube.com/watch?v=abcdefghijk&list=abc"))


def test_youtube_source_and_direct_media_provenance_are_both_retained(monkeypatch, tmp_path):
    source = tmp_path / "video.mp4"
    tiny_video(source)
    downloaded(monkeypatch, source.read_bytes(), "video/mp4")
    monkeypatch.setattr(
        media, "_resolve_youtube", lambda *a: "https://media.example.com/download.mp4"
    )
    result = list(
        media.iter_url_images(
            "https://youtu.be/abcdefghijk", options=media.SourceOptions(max_items=1)
        )
    )
    assert result[0].provenance["requested_url"] == "https://youtu.be/abcdefghijk"
    assert result[0].provenance["resolved_url"] == "https://media.example.com/download.mp4"
    assert result[0].provenance["source_kind"] == "youtube"
    policy = result[0].provenance["youtube_rendition"]
    assert (policy["max_long_side"], policy["max_short_side"]) == (1920, 1080)
    assert policy["resized"] is False
    assert policy["max_download_bytes"] == media.SourceOptions().max_download_bytes


def test_youtube_resolver_uses_canonical_single_video_and_no_sidecars(monkeypatch, tmp_path):
    commands = []

    class Process:
        returncode = 0

        def __init__(self, arguments, **kwargs):
            commands.append(arguments)
            kwargs["stdout"].write(b"https://media.example.com/video.mp4\n")
            kwargs["stdout"].flush()

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

    monkeypatch.setattr(media, "_youtube_command", lambda: ["yt-dlp"])
    monkeypatch.setattr(
        media.shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None
    )
    monkeypatch.setattr(media.subprocess, "Popen", Process)
    url = media._resolve_youtube(
        "https://youtu.be/abcdefghijk?t=200",
        tmp_path,
        media.SourceOptions(),
        None,
        None,
        time.monotonic() + 10,
    )
    assert url == "https://media.example.com/video.mp4"
    assert commands[0][-1] == "https://www.youtube.com/watch?v=abcdefghijk"
    for flag in (
        "--ignore-config",
        "--no-playlist",
        "--no-cache-dir",
        "--no-write-subs",
        "--no-write-auto-subs",
        "--no-write-info-json",
        "--get-url",
        "--js-runtimes",
    ):
        assert flag in commands[0]
    assert "node" in commands[0]
    assert media._youtube_selection(media.SourceOptions())["format_selector"] in commands[0]
    assert not any("cookies" in argument for argument in commands[0])


@pytest.mark.parametrize(
    ("portrait", "pixels", "large_size", "expected"),
    [
        (False, 4 * 1024**2, 1_000_000, "1080"),
        (True, 4 * 1024**2, 1_000_000, "1080"),
        (False, 1280 * 720, 1_000_000, "720"),
        (True, 1280 * 720, 1_000_000, "720"),
        (False, 4 * 1024**2, 300 * 1024**2, "720"),
        (False, 4 * 1024**2, None, "1080"),
    ],
)
def test_youtube_selects_existing_rendition_within_pixel_and_byte_bounds(
    portrait, pixels, large_size, expected
):
    yt_dlp = pytest.importorskip("yt_dlp")
    options = media.SourceOptions(max_pixels=pixels)
    policy = media._youtube_selection(options)
    formats = []
    for short, long in ((360, 640), (720, 1280), (1080, 1920), (2160, 3840)):
        width, height = (short, long) if portrait else (long, short)
        formats.append(
            {
                "format_id": str(short),
                "url": f"https://example.com/{short}.mp4",
                "width": width,
                "height": height,
                "filesize": large_size if short == 1080 else 1_000_000,
                "vcodec": "h264",
                "acodec": "none",
                "ext": "mp4",
                "protocol": "https",
            }
        )
    # Exercise yt-dlp's real selector and metadata normalization without network
    # access, so filtering grammar and portrait handling cannot silently drift.
    with yt_dlp.YoutubeDL(
        {"quiet": True, "no_warnings": True, "format": policy["format_selector"]}
    ) as downloader:
        selected = downloader.process_ie_result(
            {"id": "renditions", "title": "Rendition selection fixture", "formats": formats},
            download=False,
        )
    assert selected["format_id"] == expected
    assert selected["width"] * selected["height"] <= pixels
    assert selected["url"] == f"https://example.com/{expected}.mp4"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_items": 129},
        {"max_items": True},
        {"max_download_bytes": 0},
        {"start_seconds": -1},
        {"end_seconds": 301},
        {"sample_seconds": 0},
        {"sample_seconds": float("nan")},
        {"end_seconds": float("inf")},
        {"max_seconds": 601},
    ],
)
def test_options_reject_unbounded_or_invalid_values(kwargs):
    with pytest.raises(media.MediaSourceError):
        replace(media.SourceOptions(), **kwargs)
