"""Local interactive teaching UI; the legacy viewer remains read-only."""

from __future__ import annotations

import argparse
import base64
import binascii
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
import torch

from cliste.codecs.perception import configure_perceptual_execution
from cliste.life.lock import home_lock
from cliste.codecs.vision import NativeModel
from cliste.codecs.features import FeatureCodec
from cliste.life.teaching_workspace import MAX_IMAGE_BYTES, TeachingWorkspace

STATIC = Path(__file__).parent / "static"
MAX_REQUEST_BYTES = 12 * 1024**2


def create_app(workspace, *, allowed_hosts=None):
    from cliste.life.teaching_imports import TeachingImports

    imports = TeachingImports(workspace)
    app = FastAPI(
        title="Cliste teaching workspace",
        docs_url=None,
        redoc_url=None,
        telemetry={"auto_configure": False},
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=allowed_hosts or ["localhost", "127.0.0.1", "[::1]", "testserver"],
    )

    @app.middleware("http")
    async def mutations(request: Request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and (
                urlsplit(origin).scheme not in {"http", "https"}
                or urlsplit(origin).netloc != request.headers.get("host")
            ):
                return JSONResponse(
                    {"detail": "cross-origin writes are not allowed"}, status_code=403
                )
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse(
                    {"detail": "cross-site writes are not allowed"}, status_code=403
                )
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                return JSONResponse({"detail": "send application/json"}, status_code=415)
            chunks, size = [], 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_REQUEST_BYTES:
                    return JSONResponse({"detail": "request exceeds 12 MiB"}, status_code=413)
                chunks.append(chunk)
            request._body = b"".join(chunks)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(ValueError)
    async def bad_value(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc).strip("'")}, status_code=404)

    @app.get("/")
    def page():
        return FileResponse(STATIC / "teaching.html", media_type="text/html")

    @app.get("/api/state")
    def state():
        return workspace.state()

    @app.post("/api/utf8")
    def digital(body: dict):
        from cliste.codecs.text import read_utf8, utf8_vectors

        text = body.get("text")
        if not isinstance(text, str) or len(text) > 4096:
            raise ValueError("enter at most 4096 Unicode characters")
        signals = utf8_vectors(text)
        return dict(text=read_utf8(signals), rows=len(signals), width=signals.shape[1])

    @app.post("/api/intact")
    def intact(body: dict):
        """Replay this tab's short lesson in isolation. Only the vectors enter memory."""
        from cliste.core.memory import Memory
        from cliste.codecs.text import read_utf8, utf8_vectors

        history = body.get("history")
        if not isinstance(history, list) or len(history) > 16:
            raise ValueError("expected up to 16 experiences")
        if set(body) not in ({"history", "teach"}, {"history", "cues"}):
            raise ValueError("choose teaching or recall")
        if "teach" in body and len(history) == 16:
            raise ValueError("lesson full at 16 experiences. Clear to start again")
        memory = Memory()

        def encode(parts):
            if not isinstance(parts, list) or not 1 <= len(parts) <= 4:
                raise ValueError("enter one to four parts, one per line")
            vectors = []
            for part in parts:
                if not isinstance(part, str) or not part.strip() or len(part.encode()) > 31:
                    raise ValueError("each part needs text of at most 31 UTF-8 bytes")
                (vector,) = utf8_vectors(part, dim=memory.dim)
                vectors.append(vector)
            return torch.stack(vectors)

        def decode(whole):
            return [read_utf8(part[None]) for part in memory.parts(whole)]

        for example in history:
            memory.observe(encode(example))
        if "teach" in body:
            return dict(taught=decode(memory.observe(encode(body["teach"]))), width=memory.dim)
        matches = memory.recall(encode(body["cues"]), experiences=True, minimum=1 - 1e-6)
        return dict(matches=[decode(whole) for whole in matches], width=memory.dim)

    @app.get("/api/imports")
    def import_jobs():
        return imports.list()

    @app.post("/api/imports")
    def import_start(body: dict):
        return imports.start(body)

    @app.get("/api/imports/{identifier}")
    def import_status(identifier: str):
        return imports.get(identifier)

    @app.post("/api/imports/{identifier}/cancel")
    def import_cancel(identifier: str):
        return imports.cancel(identifier)

    @app.post("/api/imports/{identifier}/remember")
    def import_remember(identifier: str, body: dict):
        return imports.remember(identifier, body.get("learner_id"))

    @app.post("/api/learners")
    def create(body: dict):
        return workspace.create_learner(body.get("name"), body.get("variant", "selective"))

    @app.get("/api/learners/{identifier}")
    def learner(identifier: str):
        return workspace.learner(identifier)

    @app.post("/api/cards")
    def card(body: dict):
        value = body.get("image")
        if not isinstance(value, str) or len(value) > MAX_IMAGE_BYTES * 4 // 3 + 100:
            raise ValueError("image must be a base64 upload of at most 8 MiB")
        if value.startswith("data:"):
            header, separator, value = value.partition(",")
            if (
                not separator
                or not header.startswith("data:image/")
                or not header.endswith(";base64")
            ):
                raise ValueError("invalid image data URL")
        try:
            data = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("invalid base64 image") from exc
        try:
            return workspace.add_card(data, body.get("label", "Image"), body.get("annotation"))
        except OSError as exc:
            raise ValueError("image could not be decoded") from exc

    @app.get("/api/cards/{identifier}/image")
    def card_image(identifier: str):
        data, mime = workspace.preview_image(identifier)
        return Response(data, media_type=mime)

    @app.get("/api/cards/{identifier}/regions")
    def card_regions(identifier: str):
        return workspace.card_regions(identifier)

    @app.post("/api/learners/{identifier}/remember")
    def remember(identifier: str, body: dict):
        return workspace.remember(identifier, body.get("card_id"))

    @app.post("/api/learners/{identifier}/associate")
    def associate(identifier: str, body: dict):
        return workspace.associate(
            identifier,
            body.get("card_id"),
            top_k=body.get("top_k", 6),
            teaching=body.get("teaching", True),
        )

    @app.post("/api/learners/{identifier}/lidar/pair")
    def pair_lidar(identifier: str, body: dict):
        return workspace.pair_lidar(identifier, body.get("card_id"), body.get("scan"))

    @app.post("/api/learners/{identifier}/lidar/query")
    def query_lidar(identifier: str, body: dict):
        return workspace.query_lidar(
            identifier, body.get("scan"), include_images=body.get("include_images") is True
        )

    @app.post("/api/learners/{identifier}/lidar/from-image")
    def lidar_from_image(identifier: str, body: dict):
        return workspace.lidar_from_card(identifier, body.get("card_id"))

    @app.post("/api/learners/{identifier}/recurrence/enable")
    def enable_recurrence(identifier: str, body: dict):
        if body:
            raise ValueError("this workspace uses the default experimental recurrence settings")
        return workspace.enable_recurrence(identifier)

    @app.post("/api/learners/{identifier}/recurrence/query")
    def recurrence_query(identifier: str, body: dict):
        return workspace.recurrence_query(
            identifier,
            body.get("card_id"),
            top_k=body.get("top_k", 3),
            min_support=body.get("min_support", 2),
        )

    @app.post("/api/learners/{identifier}/recurrence/alignment")
    def recurrence_alignment_query(identifier: str, body: dict):
        if body.keys() - {"card_id", "top_k", "min_support"}:
            raise ValueError("alignment query accepts card_id, top_k and min_support only")
        return workspace.recurrence_alignment_query(
            identifier,
            body.get("card_id"),
            top_k=body.get("top_k", 3),
            min_support=body.get("min_support", 2),
        )

    @app.post("/api/learners/{identifier}/compare")
    def compare(identifier: str, body: dict):
        return workspace.compare(identifier, body.get("left"), body.get("right"))

    @app.post("/api/learners/{identifier}/read")
    def read(identifier: str, body: dict):
        return workspace.read(identifier, body.get("card_id"))

    @app.post("/api/learners/{identifier}/ground")
    def ground(identifier: str, body: dict):
        return workspace.ground(
            identifier,
            body.get("source"),
            body.get("target"),
            body.get("regions"),
            positive=body.get("positive"),
            reading_token=body.get("reading_token"),
        )

    @app.post("/api/learners/{identifier}/ground-query")
    def ground_query(identifier: str, body: dict):
        return workspace.ground_query(identifier, body.get("source"), body.get("target"))

    @app.post("/api/learners/{identifier}/ground-revoke")
    def ground_revoke(identifier: str, body: dict):
        return workspace.ground_revoke(identifier, body.get("lesson_id"))

    @app.post("/api/learners/{identifier}/teach")
    def teach(identifier: str, body: dict):
        return workspace.teach(
            identifier,
            body.get("source"),
            body.get("target"),
            both=body.get("both", False),
            strength=body.get("strength", 1.0),
        )

    @app.post("/api/learners/{identifier}/revoke")
    def revoke(identifier: str, body: dict):
        return workspace.revoke(identifier, body.get("lesson_id"))

    @app.post("/api/learners/{identifier}/fork")
    def fork(identifier: str, body: dict):
        return workspace.fork(
            identifier,
            body.get("name"),
            checkpoint_id=body.get("checkpoint_id"),
            variant=body.get("variant"),
        )

    @app.post("/api/learners/{identifier}/checkpoint")
    def checkpoint(identifier: str, body: dict):
        return workspace.checkpoint(identifier, body.get("name"))

    @app.post("/api/learners/{identifier}/replay")
    def replay(identifier: str, body: dict):
        return workspace.replay(identifier, body.get("name"), variant=body.get("variant"))

    @app.get("/api/learners/{identifier}/memory/{episode}/image")
    def memory_image(identifier: str, episode: int):
        return Response(workspace.memory_image(identifier, episode), media_type="image/png")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument(
        "--reader", type=Path, help="Optional experimental visual reader checkpoint"
    )
    parser.add_argument(
        "--reader-sha256", help="Verified SHA-256 of the optional reader checkpoint"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8789)
    args = parser.parse_args(argv)
    if bool(args.reader) != bool(args.reader_sha256):
        parser.error("provide --reader and --reader-sha256 together")
    record = None
    if args.checkpoint is None:
        record = TeachingWorkspace.saved_model_record(args.workspace)
    elif args.sha256:
        record = dict(path=str(args.checkpoint.absolute()), sha256=args.sha256)
    if record is None or "path" not in record or "sha256" not in record:
        parser.error("first launch needs --checkpoint and its verified --sha256")
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    configure_perceptual_execution()
    torch.set_num_threads(2)
    codec = FeatureCodec(
        NativeModel.load(
            Path(record["path"]), expected_sha256=record["sha256"], device=device, max_batch=4
        )
    )
    record["bytes"] = Path(record["path"]).stat().st_size
    reader = None
    if args.reader:
        from cliste.codecs.visual_reading import LineReader

        reader = LineReader.load(
            args.reader,
            codec_identity=codec.identity,
            expected_sha256=args.reader_sha256,
            device=device,
        )
    args.workspace.mkdir(parents=True, exist_ok=True)
    with home_lock(args.workspace):
        workspace = TeachingWorkspace(args.workspace, codec, model_record=record, reader=reader)
        if not workspace.state()["learners"]:
            workspace.create_learner("Cliste — selective associations", "selective")
            workspace.create_learner("Cliste — broad associations", "broad")
        import uvicorn

        hosts = ["localhost", "127.0.0.1", "[::1]", args.host]
        uvicorn.run(create_app(workspace, allowed_hosts=hosts), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
