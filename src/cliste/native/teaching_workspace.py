"""Transactional teaching sessions over native minds, with shared immutable tensors.

Observer labels and annotations never enter the codec or teaching calculations.
The database owns independent learners; original research lives remain untouched.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import NamedTuple
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps
import torch

from cliste.core.tensors import content_digest
from cliste.life.media import png_bytes
from cliste.native.association import associate_vectors
from cliste.native.mind import NativeMind
from cliste.native.references import content_reference, validate_reference
from cliste.codecs.representation import CORE, decode_dimensions, region_origins
from cliste.native.teaching import TeachingMemory, compare_percepts

VARIANTS = {"broad": 1, "selective": 4}
MAX_IMAGE_BYTES = 8 * 1024**2
MAX_PIXELS = 4 * 1024**2
MAX_SIDE = 4096

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS blobs
    (id TEXT PRIMARY KEY, kind TEXT NOT NULL, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS cards
    (id TEXT PRIMARY KEY, blob TEXT NOT NULL, label TEXT NOT NULL,
     width INTEGER NOT NULL, height INTEGER NOT NULL, annotation TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS learners
    (id TEXT PRIMARY KEY, name TEXT NOT NULL, variant TEXT NOT NULL,
     head TEXT, parent TEXT, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS revisions
    (id TEXT PRIMARY KEY, learner TEXT NOT NULL, sequence INTEGER NOT NULL,
     data TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoints
    (id TEXT PRIMARY KEY, learner TEXT NOT NULL, revision TEXT NOT NULL,
     name TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events
    (sequence INTEGER PRIMARY KEY AUTOINCREMENT, learner TEXT NOT NULL,
     kind TEXT NOT NULL, payload TEXT NOT NULL, revision TEXT, created TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_learner ON events(learner, sequence);
"""

_REVISIONS = """
SELECT learners.*, revisions.id AS revision_id, revisions.sequence, revisions.data
FROM learners LEFT JOIN revisions
ON revisions.learner=learners.id AND revisions.id=COALESCE(?, learners.head)
"""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _name(value, limit=160):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"provide a name of 1–{limit} characters")
    return value.strip()


def _identifier(value):
    if not isinstance(value, str) or not value or len(value) > 128:
        raise ValueError("identifier must be a nonempty string of at most 128 characters")
    return value


def _database(root):
    return Path(root).absolute() / "teaching.sqlite3"


@contextmanager
def _read_only(root):
    path = _database(root)
    if not path.is_file():
        raise FileNotFoundError("existing teaching workspace is required")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        yield db


def _pixels(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in {"PNG", "JPEG", "WEBP", "BMP"}:
            raise ValueError("use a PNG, JPEG, WebP, or BMP image")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("animated images are not supported; provide a single frame")
        width, height = image.size
        if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
            raise ValueError("image exceeds 4096 pixels per side or 4 megapixels")
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGBA", rgba.size, "white")
            image.alpha_composite(rgba)
        image = image.convert("RGB")
        return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous()


def _region_box(origin, geometry):
    if origin is None:
        return None
    y, x = origin
    return [y, x, min(CORE, geometry[0] - y), min(CORE, geometry[1] - x)]


class _Learner(NamedTuple):
    """A learner and its ordered card provenance from one revision."""

    mind: NativeMind
    teaching: TeachingMemory
    cards: list[str]

    def retained(self, episode):
        if type(episode) is not int or not 0 <= episode < self.mind.size:
            raise KeyError("unknown remembered episode")
        memory = self.mind.memory
        return memory.dense_percept(memory.episodes[episode])


class TeachingWorkspace:
    """One verified codec, independent mutable minds, and a compact lesson history."""

    @staticmethod
    def saved_model_record(root):
        """Look up launch metadata without creating a workspace on first launch."""
        try:
            with _read_only(root) as db:
                row = db.execute("SELECT value FROM meta WHERE key='model'").fetchone()
                return json.loads(row["value"]) if row else None
        except FileNotFoundError:
            return None

    @classmethod
    def require_learner(cls, root, identifier):
        """Check the saved head before loading a codec or opening for writes."""
        with _read_only(root) as db:
            cls._revision(db, identifier)

    def __init__(self, root, codec, *, model_record=None, reader=None):
        if reader is not None and (
            tuple(reader.codec_identity) != tuple(codec.identity) or reader.dim != codec.dim
        ):
            raise ValueError("reader was trained for a different visual codec")
        self.reader = reader
        self.path = _database(root)
        self.root = self.path.parent
        self.root.mkdir(parents=True, exist_ok=True)
        self.codec = codec
        self.lock = threading.RLock()
        with self._transaction(initialize=True) as db:
            settings = dict(schema=1, identity=list(codec.identity), dimension=codec.dim)
            meta = dict(db.execute("SELECT key,value FROM meta"))
            if "settings" in meta and json.loads(meta["settings"]) != settings:
                raise ValueError("workspace codec or format differs; use a separate workspace")
            self.model_record = (
                dict(model_record)
                if model_record is not None
                else json.loads(meta.get("model", "{}"))
            )
            self.model_record.update(identity=list(codec.identity), dimension=codec.dim)
            db.execute("INSERT OR IGNORE INTO meta VALUES ('settings', ?)", (_json(settings),))
            db.execute(
                "INSERT OR REPLACE INTO meta VALUES ('model', ?)", (_json(self.model_record),)
            )

    @contextmanager
    def _transaction(self, *, initialize=False):
        with self.lock, closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript("BEGIN IMMEDIATE;" + (_SCHEMA if initialize else ""))
            yield db

    @staticmethod
    def _blob(db, data, kind):
        identifier = hashlib.sha256(kind.encode() + b"\0" + data).hexdigest()
        db.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?, ?)", (identifier, kind, data))
        return identifier

    def _pack(self, db, value):
        if isinstance(value, torch.Tensor):
            output = io.BytesIO()
            torch.save(value.detach().cpu().contiguous().clone(), output)
            return {"$tensor": self._blob(db, output.getvalue(), "tensor")}
        if isinstance(value, tuple):
            return {"$tuple": [self._pack(db, item) for item in value]}
        if isinstance(value, list):
            return [self._pack(db, item) for item in value]
        if isinstance(value, dict):
            return {key: self._pack(db, item) for key, item in value.items()}
        return value

    def _unpack(self, db, value):
        if isinstance(value, dict):
            if set(value) == {"$tensor"}:
                row = db.execute(
                    "SELECT kind,data FROM blobs WHERE id=?", (value["$tensor"],)
                ).fetchone()
                if row is None or row["kind"] != "tensor":
                    raise ValueError("saved learner tensor is missing")
                actual = hashlib.sha256(b"tensor\0" + row["data"]).hexdigest()
                if actual != value["$tensor"]:
                    raise ValueError("saved learner tensor checksum mismatch")
                return torch.load(io.BytesIO(row["data"]), weights_only=True, map_location="cpu")
            if set(value) == {"$tuple"}:
                return tuple(self._unpack(db, item) for item in value["$tuple"])
            return {key: self._unpack(db, item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._unpack(db, item) for item in value]
        return value

    @staticmethod
    def _learner(db, identifier):
        _identifier(identifier)
        row = db.execute("SELECT * FROM learners WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise KeyError("unknown learner")
        return row

    @staticmethod
    def _revision_data(row):
        if row["data"] is None:
            raise ValueError("saved learner state is missing")
        raw = json.loads(row["data"])
        if raw.get("schema") != 1:
            raise ValueError("unsupported teaching workspace state")
        return raw

    @classmethod
    def _revision(cls, db, identifier, revision=None):
        _identifier(identifier)
        row = db.execute(_REVISIONS + " WHERE learners.id=?", (revision, identifier)).fetchone()
        if row is None:
            raise KeyError("unknown learner")
        return row, cls._revision_data(row)

    def _load(self, db, identifier, revision=None):
        _, raw = self._revision(db, identifier, revision)
        return self._restore(self._unpack(db, raw))

    def _restore(self, state):
        mind = NativeMind.from_state(self.codec, state["mind"])
        teaching = TeachingMemory.from_state(
            state["teaching"], dim=self.codec.dim, identity=self.codec.identity
        )
        cards = state["episode_cards"]
        if len(cards) != mind.size or len(set(cards)) != len(cards):
            raise ValueError("saved episode provenance does not match native memory")
        return _Learner(mind, teaching, list(cards))

    def _save(self, db, identifier, mind, teaching, cards, *, grounding=None, event=None):
        sequence = db.execute(
            "SELECT COALESCE(MAX(sequence),0)+1 FROM revisions WHERE learner=?", (identifier,)
        ).fetchone()[0]
        revision = uuid4().hex
        state = dict(
            schema=1,
            mind=mind.state(),
            teaching=teaching.state(),
            episode_cards=cards,
        )
        if mind.recurrence is not None:
            state["recurrence_summary"] = self._recurrence_summary(mind)
        # Grounding is optional and separate from the established association rule.
        # Ordinary association writes preserve its exact existing tensor references.
        if grounding is None:
            previous = db.execute(
                "SELECT data FROM revisions JOIN learners ON learners.head=revisions.id WHERE learners.id=?",
                (identifier,),
            ).fetchone()
            if previous:
                grounding = json.loads(previous[0]).get("grounding")
        if grounding is not None:
            state["grounding"] = grounding
        db.execute(
            "INSERT INTO revisions VALUES (?, ?, ?, ?, ?)",
            (revision, identifier, sequence, _json(self._pack(db, state)), _now()),
        )
        db.execute("UPDATE learners SET head=? WHERE id=?", (revision, identifier))
        # Retain the current and previous automatic state, plus explicitly named points.
        removed = db.execute(
            """DELETE FROM revisions WHERE learner=? AND id NOT IN
            (SELECT id FROM revisions WHERE learner=? ORDER BY sequence DESC LIMIT 2)
            AND id NOT IN (SELECT revision FROM checkpoints)""",
            (identifier, identifier),
        )
        if removed.rowcount:
            self._collect(db)
        if event is not None:
            self._event(db, identifier, *event)
        return revision

    @staticmethod
    def _collect(db):
        referenced = set()

        def visit(value):
            if "$tensor" in value:
                referenced.add(value["$tensor"])
            return value

        for row in db.execute("SELECT data FROM revisions"):
            json.loads(row[0], object_hook=visit)
        stale = [
            (row[0],)
            for row in db.execute("SELECT id FROM blobs WHERE kind='tensor'")
            if row[0] not in referenced
        ]
        db.executemany("DELETE FROM blobs WHERE id=?", stale)

    @staticmethod
    def _event(db, identifier, kind, payload):
        db.execute(
            """INSERT INTO events(learner,kind,payload,revision,created)
            VALUES (?, ?, ?, (SELECT head FROM learners WHERE id=?), ?)""",
            (identifier, kind, _json(payload), identifier, _now()),
        )

    def _summary(self, db, identifier):
        return self._describe(*self._revision(db, identifier))

    @staticmethod
    def _describe(learner, raw):
        # Summary counts use structural metadata, without loading any tensors/model state.
        teaching = raw["teaching"]
        return dict(
            id=learner["id"],
            name=learner["name"],
            variant=learner["variant"],
            score_space=teaching.get("score_space", "raw"),
            episodes=len(raw["episode_cards"]),
            lessons=sum(item["active"] for item in teaching["lessons"]),
            grounding_lessons=sum(
                item.get("active", True) for item in raw.get("grounding", {}).get("lessons", [])
            ),
            recurrence=raw.get("recurrence_summary", dict(enabled=False, experimental=True)),
            revision=learner["sequence"],
            revision_id=learner["revision_id"],
            parent=learner["parent"],
            created=learner["created"],
        )

    def state(self):
        with self._transaction() as db:
            learners = [
                self._describe(row, self._revision_data(row))
                for row in db.execute(_REVISIONS + " ORDER BY learners.created", (None,))
            ]
            cards = [
                self._card_metadata(row)
                for row in db.execute("SELECT * FROM cards ORDER BY created")
            ]
            blob_bytes = db.execute("SELECT COALESCE(SUM(length(data)),0) FROM blobs").fetchone()[0]
            pages = db.execute("PRAGMA page_count").fetchone()[0]
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            free_pages = db.execute("PRAGMA freelist_count").fetchone()[0]
            disk_bytes = sum(
                path.stat().st_size
                for path in (
                    self.path,
                    Path(str(self.path) + "-wal"),
                    Path(str(self.path) + "-shm"),
                )
                if path.exists()
            )
            codec_bytes = self.model_record.get("bytes", 0)
            return dict(
                learners=learners,
                cards=cards,
                storage_bytes=disk_bytes,
                database_logical_bytes=pages * page_size,
                reusable_free_page_bytes=free_pages * page_size,
                codec_bytes=codec_bytes,
                total_bytes_with_codec=disk_bytes + codec_bytes,
                unique_blob_bytes=blob_bytes,
                model=self.model_record,
                reader=self.reader_status(),
                implementation="native-teaching-workspace-v1",
            )

    def reader_status(self):
        """The optional specialist is shared; loading it never changes learner state."""
        reader = self.reader
        return dict(
            available=reader is not None,
            experimental=True,
            qualified=bool(reader and reader.metadata.get("qualified", False)),
            scope="One horizontal line, 64 pixels high, 64–1024 pixels wide; printed ASCII.",
            checkpoint_sha256=reader.checkpoint_sha256 if reader else None,
            codec_identity=list(reader.codec_identity) if reader else None,
            qualification=reader.metadata.get("qualification") if reader else None,
        )

    def learner(self, identifier):
        with self._transaction() as db:
            learner, data = self._revision(db, identifier)
            result = self._describe(learner, data)
            state = self._restore(self._unpack(db, data))
            result["lessons"] = state.teaching.describe()["lessons"]
            raw = data.get("grounding")
            result["grounding"] = dict(
                experimental=True,
                lessons=raw.get("lessons", []) if raw else [],
                reader_sha256=raw.get("reader_sha256") if raw else None,
                compatible=not raw
                or bool(self.reader and raw["reader_sha256"] == self.reader.checkpoint_sha256),
            )
            result["events"] = [
                dict(
                    sequence=row["sequence"],
                    kind=row["kind"],
                    payload=json.loads(row["payload"]),
                    created=row["created"],
                )
                for row in db.execute(
                    "SELECT * FROM events WHERE learner=? ORDER BY sequence", (identifier,)
                )
            ]
            result["checkpoints"] = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM checkpoints WHERE learner=? ORDER BY created", (identifier,)
                )
            ]
            return result

    def _new(self, db, name, variant, parent=None):
        name = _name(name)
        if not isinstance(variant, str) or variant not in VARIANTS:
            raise ValueError("unknown learning rule")
        identifier = uuid4().hex
        db.execute(
            "INSERT INTO learners VALUES (?, ?, ?, NULL, ?, ?)",
            (identifier, name, variant, parent, _now()),
        )
        return identifier

    def create_learner(self, name, variant="selective"):
        with self._transaction() as db:
            identifier = self._new(db, name, variant)
            mind = NativeMind(self.codec, max_patterns=128)
            teaching = TeachingMemory(
                self.codec.dim, self.codec.identity, exponent=VARIANTS[variant]
            )
            payload = dict(variant=variant, codec_identity=list(self.codec.identity))
            self._save(db, identifier, mind, teaching, [], event=("created", payload))
            return self._summary(db, identifier)

    @staticmethod
    def _card_metadata(row):
        return dict(
            id=row["id"],
            label=row["label"],
            width=row["width"],
            height=row["height"],
            url=f'/api/cards/{row["id"]}/image',
        )

    def add_card(self, data, label, annotation=None):
        if not isinstance(data, bytes) or not data or len(data) > MAX_IMAGE_BYTES:
            raise ValueError("image upload must be nonempty and at most 8 MiB")
        label = _name(label)
        if annotation is not None:
            if not isinstance(annotation, (str, dict)):
                raise ValueError("observer annotation must be text or an object")
            annotation = _json(annotation)
            if len(annotation) > 20000:
                raise ValueError("observer annotation exceeds 20000 characters")
        pixels = _pixels(data)
        # Store the submitted bytes, including the exact text canvas PNG, once.
        identifier = hashlib.sha256(data).hexdigest()
        with self._transaction() as db:
            blob = self._blob(db, data, "image")
            db.execute(
                "INSERT OR IGNORE INTO cards VALUES (?, ?, ?, ?, ?, ?, ?)",
                (identifier, blob, label, pixels.shape[2], pixels.shape[1], annotation, _now()),
            )
            return self._card_metadata(
                db.execute("SELECT * FROM cards WHERE id=?", (identifier,)).fetchone()
            )

    @staticmethod
    def _card_data(db, identifier):
        _identifier(identifier)
        row = db.execute(
            "SELECT blobs.data FROM cards JOIN blobs ON cards.blob=blobs.id WHERE cards.id=?",
            (identifier,),
        ).fetchone()
        if row is None:
            raise KeyError("unknown image card")
        if hashlib.sha256(row[0]).hexdigest() != identifier:
            raise ValueError("image card checksum mismatch")
        return row[0]

    def card_image(self, identifier):
        with self._transaction() as db:
            return self._card_data(db, identifier)

    def preview_image(self, identifier):
        """Opaque uploads stay exact; transparency is shown as the admitted white composite."""
        data = self.card_image(identifier)
        with Image.open(io.BytesIO(data)) as image:
            if "A" in image.getbands() or "transparency" in image.info:
                return png_bytes(_pixels(data)), "image/png"
            return data, Image.MIME.get(image.format, "application/octet-stream")

    def _encoded(self, db, card):
        return self.codec.encode_dense(_pixels(self._card_data(db, card)))

    def percept_content(self, card_id):
        """Encode incoming source pixels explicitly; do not admit an episode."""
        with self._transaction() as db:
            return self._encoded(db, card_id)

    def _resolve_reference(self, db, identifier, learner, reference):
        validate_reference(reference, codec_identity=self.codec.identity, learner_id=identifier)
        if reference["kind"] == "percept":
            card_id = reference["card_id"]
            content = self._encoded(db, card_id)
        else:
            episode = reference["episode"]
            content = learner.retained(episode)
            card_id = learner.cards[episode]
        if content_digest(content.state()) != reference["content_digest"]:
            raise ValueError("content reference digest mismatch")
        return content, card_id

    def resolve_content(self, identifier, reference):
        """Resolve and verify typed content in one matched learner snapshot."""
        with self._transaction() as db:
            return self._resolve_reference(db, identifier, self._load(db, identifier), reference)[0]

    def remember_reference(self, identifier, reference):
        with self._transaction() as db:
            learner = self._load(db, identifier)
            content, card = self._resolve_reference(db, identifier, learner, reference)
            if reference["kind"] == "memory":
                episode = reference["episode"]
            else:
                episode = self._admit_card(db, identifier, learner, card)
                content = learner.retained(episode)
            return dict(
                schema=1,
                status="remembered",
                reference=content_reference(content, learner_id=identifier, episode=episode),
                learner=self._summary(db, identifier),
            )

    def _admit_card(self, db, identifier, learner, card):
        episode = self._remember(db, learner.mind, learner.cards, card)
        self._save(
            db, identifier, *learner, event=("remember", dict(card_id=card, episode=episode))
        )
        return episode

    def _remember(self, db, mind, cards, card):
        if card not in cards:
            pixels = _pixels(self._card_data(db, card))
            if mind.recurrence is None:
                mind.observe(pixels)
            else:
                # Encoding metadata and labels do not manufacture new visual sources.
                source_id = hashlib.sha256(
                    _json(list(pixels.shape)).encode() + b"\0" + pixels.numpy().tobytes()
                ).hexdigest()
                mind.observe(pixels, source_id=source_id)
            cards.append(card)
        return cards.index(card)

    def remember(self, identifier, card_id):
        with self._transaction() as db:
            self._admit_card(db, identifier, self._load(db, identifier), card_id)
            return self._summary(db, identifier)

    def pair_lidar(self, identifier, card_id, scan):
        with self._transaction() as db:
            learner = self._load(db, identifier)
            episode = self._remember(db, learner.mind, learner.cards, card_id)
            previous = learner.mind.lidar
            result = learner.mind.remember_lidar(scan, episode)
            if learner.mind.lidar is not previous:
                payload = dict(card_id=card_id, episode=episode)
                self._save(db, identifier, *learner, event=("pair-lidar", payload))
            return result

    def query_lidar(self, identifier, scan, *, include_images=False):
        with self._transaction() as db:
            mind, _, _ = self._load(db, identifier)
            return mind.query_lidar(scan, include_images=include_images)

    def lidar_from_card(self, identifier, card_id):
        with self._transaction() as db:
            mind, _, _ = self._load(db, identifier)
            return mind.lidar_from_image(_pixels(self._card_data(db, card_id)))

    @staticmethod
    def _recurrence_summary(mind):
        recurrence = mind.recurrence
        if recurrence is None:
            return dict(enabled=False, experimental=True)
        details = recurrence.status()
        return dict(
            details,
            enabled=True,
            experimental=True,
            local_patterns=mind.bank.n,
            local_capacity=mind.bank.config.max_entries,
            arrangement_capacity=recurrence.config.max_arrangements,
            older_memories=mind.size - details["occurrence_episodes"],
            local_bank_bytes=mind.bank.n * (mind.codec.dim * 8 + 8),
            added_storage_bytes=details["storage_bytes"]["total"],
        )

    def enable_recurrence(self, identifier):
        """Opt into future acquisition; never infer lost histories for older memories."""
        from cliste.native.recurrence import RecurrenceConfig

        with self._transaction() as db:
            learner = self._load(db, identifier)
            config = RecurrenceConfig()
            learner.mind.enable_recurrence(config)
            payload = dict(config=asdict(config), first_episode=learner.mind.size)
            self._save(db, identifier, *learner, event=("recurrence_enable", payload))
            return self._summary(db, identifier)

    def recurrence_query(self, identifier, card_id, *, top_k=3, min_support=2):
        """Compare maintained ordinary recall with acquired occurrence-based retrieval."""
        return self._recurrence_query(identifier, card_id, top_k=top_k, min_support=min_support)

    def recurrence_alignment_query(self, identifier, card_id, *, top_k=3, min_support=2):
        """Explicit slow alternative alongside ordinary recall, without acquiring input."""
        return self._recurrence_query(
            identifier, card_id, top_k=top_k, min_support=min_support, alignment=True
        )

    def _recurrence_query(self, identifier, card_id, *, top_k, min_support, alignment=False):
        if type(top_k) is not int or not 1 <= top_k <= 6:
            raise ValueError("recurrence top_k must be an integer from 1 to 6")
        if type(min_support) is not int or not 1 <= min_support <= 10000:
            raise ValueError("minimum support must be an integer from 1 to 10000")
        started = time.perf_counter()
        # Score all methods using one snapshot. Both observer events commit together.
        with self._transaction() as db:
            learner = self._load(db, identifier)
            mind = learner.mind
            if mind.recurrence is None:
                raise ValueError("enable recurring visual acquisition for this learner first")
            pixels = _pixels(self._card_data(db, card_id))
            acquired = mind.associate_recurrence(pixels, min_support=min_support, limit=top_k)
            aligned = (
                mind.associate_recurrence_alignment(pixels, min_support=min_support, limit=top_k)
                if alignment
                else None
            )
            geometry = {
                row["id"]: (row["width"], row["height"])
                for row in db.execute("SELECT id,width,height FROM cards")
            }

            def decorate(row):
                episode = row["episode"]
                if type(episode) is not int or not 0 <= episode < len(learner.cards):
                    raise ValueError("recurrence returned an unavailable remembered episode")
                card = learner.cards[episode]
                width, height = geometry[card]
                result = dict(
                    row,
                    card_id=card,
                    width=width,
                    height=height,
                    image_url=f"/api/learners/{identifier}/memory/{episode}/image",
                )
                if "evidence" in result:
                    result["evidence_total"] = len(result["evidence"])
                    result["evidence"] = result["evidence"][:8]
                return result

            ordinary = self._associate_content(
                db,
                identifier,
                learner,
                self.codec.encode_dense(pixels),
                card_id,
                top_k,
                False,
                time.perf_counter(),
            )
            result = dict(
                experimental=True,
                query_card=card_id,
                min_support=min_support,
                ordinary=dict(
                    status=ordinary["status"],
                    matches=[decorate(row) for row in ordinary["matches"]],
                ),
                query=acquired["query"],
                recurrence=self._recurrence_summary(mind),
            )
            methods = {"pieces": acquired["pieces"], "arrangements": acquired["arrangements"]}
            if aligned is not None:
                methods["aligned_pieces"] = aligned["search"]["pieces"]
                result["alignment"] = dict(
                    query=aligned["query"],
                    timing=aligned["timing"],
                    teaching_contributions=False,
                    automatic_selection=False,
                )
            for key, method in methods.items():
                result[key] = dict(
                    status=method["status"],
                    matches=[
                        decorate(row)
                        for row in method["scores"][:top_k]
                        if row["score"] > 0 and row["evidence"]
                    ],
                )
            result["elapsed_ms"] = (time.perf_counter() - started) * 1000
            kind = "recurrence_alignment_query" if alignment else "recurrence_query"
            self._event(db, identifier, kind, result)
            return result

    def read(self, identifier, card_id):
        """Recognize pixels through the native VSA percept; annotations are never read."""
        if self.reader is None:
            raise ValueError("no experimental reader is loaded for this workspace")
        from cliste.native.reading import read_percept

        started = time.perf_counter()
        with self._transaction() as db:
            self._learner(db, identifier)
            result = read_percept(self.codec, self._encoded(db, card_id), self.reader)
            result.update(
                card_id=card_id,
                reader=self.reader_status(),
                elapsed_ms=1000 * (time.perf_counter() - started),
            )
            result["reading_token"] = self._reading_token(card_id, result)
            self._event(db, identifier, "read", result)
            return result

    def _reading_token(self, card_id, diagnostics):
        return hashlib.sha256(
            _json([card_id, self.reader.checkpoint_sha256, diagnostics.get("text")]).encode()
        ).hexdigest()

    def card_regions(self, card_id):
        """Native region geometry, including clipped edge regions; no browser grid guesses."""
        with self._transaction() as db:
            self._card_data(db, card_id)
            row = db.execute("SELECT width,height FROM cards WHERE id=?", (card_id,)).fetchone()
            return dict(
                card_id=card_id,
                width=row["width"],
                height=row["height"],
                regions=[
                    dict(index=index, box=_region_box(origin, (row["height"], row["width"])))
                    for index, origin in enumerate(
                        region_origins(row["height"], row["width"]).tolist()
                    )
                ],
            )

    def _grounding_state(self, db, identifier, revision=None):
        _, data = self._revision(db, identifier, revision)
        return self._unpack(db, data.get("grounding"))

    def _grounding(self, db, identifier):
        from cliste.native.grounding import GroundingMemory, RegionDescriptor

        if self.reader is None:
            raise ValueError("no experimental reader is loaded for this workspace")
        saved = self._grounding_state(db, identifier)
        if saved and saved["reader_sha256"] != self.reader.checkpoint_sha256:
            raise ValueError("grounding lessons belong to a different reader; load that reader")
        descriptor = RegionDescriptor(self.codec)
        memory = (
            GroundingMemory.from_state(
                saved["memory"], dim=self.codec.dim, identity=self.codec.identity
            )
            if saved
            else GroundingMemory(self.codec.dim, self.codec.identity)
        )
        return (
            descriptor,
            memory,
            saved or dict(reader_sha256=self.reader.checkpoint_sha256, lessons=[]),
        )

    def ground(self, identifier, source, target, regions, *, positive, reading_token):
        """Teach from the reader's vector and user-selected visual regions, never labels."""
        from cliste.native.reading import read_vector

        if type(positive) is not bool:
            raise ValueError("positive must be a boolean")
        if (
            not isinstance(regions, list)
            or not regions
            or len(regions) > 64
            or any(type(index) is not int for index in regions)
            or len(set(regions)) != len(regions)
        ):
            raise ValueError("select 1–64 distinct native region indices")
        started = time.perf_counter()
        with self._transaction() as db:
            descriptor, memory, saved = self._grounding(db, identifier)
            reading = read_vector(self.codec, self._encoded(db, source), self.reader)
            if reading_token != self._reading_token(source, reading.diagnostics):
                raise ValueError("Read A and check its displayed reading before teaching")
            if not reading.diagnostics.get("text", "").strip() or not reading.diagnostics.get(
                "sequence_matches"
            ):
                raise ValueError(
                    "reading is empty or its sequence did not recover; use another word image"
                )
            percept = self._encoded(db, target)
            geometry = decode_dimensions(percept.dimensions)
            origins = region_origins(*geometry)
            if any(index < 0 or index >= len(origins) for index in regions):
                raise ValueError("selected region is outside the image")
            refs = [
                _json(
                    dict(
                        card_id=target,
                        region=index,
                        box=_region_box(origins[index].tolist(), geometry),
                    )
                )
                for index in regions
            ]
            lesson_id = uuid4().hex
            memory.teach(
                reading.sequence,
                descriptor.encode(percept)[regions],
                torch.full((len(regions),), 1 if positive else -1, dtype=torch.float32),
                lesson_id=lesson_id,
                source_refs=refs,
            )
            lesson = dict(
                lesson_id=lesson_id,
                source=source,
                target=target,
                regions=regions,
                positive=positive,
                reading_text=reading.diagnostics["text"],
                active=True,
            )
            saved["lessons"].append(lesson)
            saved["memory"] = memory.state()
            self._save(
                db,
                identifier,
                *self._load(db, identifier),
                grounding=saved,
                event=("ground", lesson),
            )
            return dict(
                lesson=lesson,
                reading=reading.diagnostics,
                experimental=True,
                elapsed_ms=1000 * (time.perf_counter() - started),
            )

    def ground_query(self, identifier, source, target):
        from cliste.native.reading import read_vector

        started = time.perf_counter()
        with self._transaction() as db:
            descriptor, memory, _ = self._grounding(db, identifier)
            reading = read_vector(self.codec, self._encoded(db, source), self.reader)
            result = memory.query(reading.sequence, descriptor.encode(self._encoded(db, target)))
            result.update(
                source=source,
                target=target,
                reading=reading.diagnostics,
                experimental=True,
                elapsed_ms=1000 * (time.perf_counter() - started),
            )
            self._event(db, identifier, "ground_query", result)
            return result

    def ground_revoke(self, identifier, lesson_id):
        with self._transaction() as db:
            _, memory, saved = self._grounding(db, identifier)
            memory.revoke(lesson_id)
            for lesson in saved["lessons"]:
                if lesson["lesson_id"] == lesson_id:
                    lesson["active"] = False
            saved["memory"] = memory.state()
            self._save(
                db,
                identifier,
                *self._load(db, identifier),
                grounding=saved,
                event=("ground_revoke", dict(lesson_id=lesson_id)),
            )
            return self._summary(db, identifier)

    def teach(self, identifier, source, target, *, both=False, strength=1.0):
        return self._teach(identifier, source, target, both, strength, references=False)

    def revoke(self, identifier, lesson_id):
        with self._transaction() as db:
            learner = self._load(db, identifier)
            learner.teaching.revoke(lesson_id)
            self._save(db, identifier, *learner, event=("revoke", dict(lesson_id=lesson_id)))
            return self._summary(db, identifier)

    def teach_references(self, identifier, source, target, *, both=False, strength=1.0):
        """Teach explicit incoming or retained source content through the same rule."""
        return self._teach(identifier, source, target, both, strength, references=True)

    def _apply_lesson(self, db, learner, lesson, content=None):
        """Apply the recorded source encoding and the retained target in both teaching and replay."""
        encoding = lesson.get("source_encoding")
        if encoding not in (None, "incoming_pixels", "retained_memory"):
            raise ValueError("unknown recorded teaching source encoding")
        source, target = lesson["source"], lesson["target"]
        left = self._remember(db, learner.mind, learner.cards, source)
        right = self._remember(db, learner.mind, learner.cards, target)
        if content is None:
            content = (
                self._encoded(db, source)
                if encoding == "incoming_pixels"
                else learner.retained(left)
            )
        learner.teaching.teach(
            content,
            learner.retained(right),
            lesson_id=lesson["lesson_id"],
            source_ref=source,
            target_ref=target,
            strength=lesson["strength"],
        )

    def _teach(self, identifier, source, target, both, strength, *, references):
        if type(both) is not bool:
            raise ValueError("both must be a boolean")
        with self._transaction() as db:
            learner = self._load(db, identifier)

            def resolve(item):
                if not references:
                    return None, item, "incoming_pixels"
                content, card = self._resolve_reference(db, identifier, learner, item)
                return (
                    content,
                    card,
                    "incoming_pixels" if item["kind"] == "percept" else "retained_memory",
                )

            left, right = resolve(source), resolve(target)
            pairs = [(left, right)] + ([(right, left)] if both else [])
            lessons = []
            for (content, source_card, encoding), (_, target_card, _) in pairs:
                lesson = dict(
                    lesson_id=uuid4().hex,
                    source=source_card,
                    target=target_card,
                    strength=strength,
                    source_encoding=encoding,
                )
                self._apply_lesson(db, learner, lesson, content)
                lessons.append(lesson)
            payload = dict(lessons=lessons, taught_by="user")
            self._save(db, identifier, *learner, event=("teach", payload))
            if not references:
                return self._summary(db, identifier)
            return dict(
                schema=1,
                status="taught",
                learner=self._summary(db, identifier),
                lessons=lessons,
                source_reference=deepcopy(source),
                target_reference=deepcopy(target),
            )

    def associate(self, identifier, card_id, *, top_k=6, teaching=True):
        return self._associate(identifier, card_id, top_k, teaching, reference=False)

    def associate_reference(self, identifier, reference, *, top_k=6, teaching=True):
        return self._associate(identifier, reference, top_k, teaching, reference=True)

    def _associate(self, identifier, item, top_k, teaching, *, reference):
        if type(top_k) is not int or not 1 <= top_k <= 24 or type(teaching) is not bool:
            raise ValueError("top_k must be 1–24 and teaching must be a boolean")
        started = time.perf_counter()
        with self._transaction() as db:
            learner = self._load(db, identifier)
            if reference:
                query, card_id = self._resolve_reference(db, identifier, learner, item)
            else:
                query, card_id = self._encoded(db, item), item
            return self._associate_content(
                db,
                identifier,
                learner,
                query,
                card_id,
                top_k,
                teaching,
                started,
                reference=item if reference else None,
            )

    def _associate_content(
        self, db, identifier, learner, query, card_id, top_k, teaching, started, *, reference=None
    ):
        mind, learned, cards = learner
        h, w = decode_dimensions(query.dimensions)
        base = associate_vectors(
            mind,
            query.raw,
            codec_identity=self.codec.identity,
            aggregation="mean",
            region_origins=region_origins(h, w),
            top_k=1,
        )
        finite_indices = [
            i for i, row in enumerate(base.episode_scores) if row["score"] is not None
        ]
        baseline = torch.tensor(
            [base.episode_scores[i]["score"] for i in finite_indices], dtype=torch.float32
        )
        candidates = [learner.retained(i) for i in finite_indices]
        scored = learned.score(query, candidates, baseline)
        ranking = scored["ranking"] if teaching else scored["baseline_ranking"]
        baseline_ranks = {index: rank + 1 for rank, index in enumerate(scored["baseline_ranking"])}
        matches = []
        for rank, index in enumerate(ranking[:top_k]):
            episode = finite_indices[index]
            contribution = (
                scored["gain"] * scored["teaching_contributions"][index] if teaching else 0.0
            )
            row = dict(
                episode=episode,
                card_id=cards[episode],
                visual_score=scored["baseline_scores"][index],
                teaching_score=contribution,
                score=scored["baseline_scores"][index] + contribution,
                baseline_rank=baseline_ranks[index],
                rank=rank + 1,
            )
            if reference is None:
                row["image_url"] = f"/api/learners/{identifier}/memory/{episode}/image"
            else:
                row["reference"] = content_reference(
                    candidates[index], learner_id=identifier, episode=episode
                )
            matches.append(row)
        result = dict(
            matches=matches,
            activated_lessons=scored["activated_lessons"] if teaching else [],
            query_card=card_id,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            teaching=teaching,
            gain=scored["gain"],
            exponent=scored["exponent"],
            score_space=scored.get("score_space", "raw"),
            status=base.status,
        )
        if reference is not None:
            result.update(schema=1, query_reference=deepcopy(reference))
        self._event(db, identifier, "associate", result)
        return result

    def compare(self, identifier, left, right):
        return self._compare(identifier, left, right, references=False)

    def compare_references(self, identifier, left, right):
        return self._compare(identifier, left, right, references=True)

    def _compare(self, identifier, left, right, *, references):
        started = time.perf_counter()
        with self._transaction() as db:
            if references:
                learner = self._load(db, identifier)
                a, b = [
                    self._resolve_reference(db, identifier, learner, ref)[0]
                    for ref in (left, right)
                ]
                inputs = dict(
                    schema=1,
                    left_reference=deepcopy(left),
                    right_reference=deepcopy(right),
                )
            else:
                self._learner(db, identifier)
                a, b = self._encoded(db, left), self._encoded(db, right)
                inputs = dict(left_card=left, right_card=right)
            result = self._compare_content(a, b)
            result.update(inputs, elapsed_ms=(time.perf_counter() - started) * 1000)
            self._event(db, identifier, "compare", result)
            return result

    @staticmethod
    def _compare_content(left, right):
        result = compare_percepts(left, right)

        def pair(row):
            return dict(
                left=_region_box(row["left_origin"], result["left_geometry"]),
                right=_region_box(row["right_origin"], result["right_geometry"]),
                score=row["score"],
            )

        result["matches"] = [pair(row) for row in result["strongest_matches"]]
        # Include distinctions from both images; no-signal scores stay unknown.
        weak = result["least_matched_left"] + result["least_matched_right"]
        weak.sort(key=lambda row: (row["score"] is not None, row["score"] or 0))
        seen = set()
        result["differences"] = []
        for row in weak:
            key = (row["left_region"], row["right_region"])
            if key not in seen:
                result["differences"].append(pair(row))
                seen.add(key)
            if len(result["differences"]) == 6:
                break
        return result

    def memory_image(self, identifier, episode):
        with self._transaction() as db:
            content = self._load(db, identifier).retained(episode)
            return png_bytes(self.codec.model.decode(self.codec.materialize_dense(content)))

    def checkpoint(self, identifier, name):
        with self._transaction() as db:
            row = self._learner(db, identifier)
            checkpoint_id = uuid4().hex
            db.execute(
                "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?)",
                (checkpoint_id, identifier, row["head"], _name(name), _now()),
            )
            self._event(db, identifier, "checkpoint", dict(id=checkpoint_id, name=name))
            return dict(id=checkpoint_id, name=name, revision=row["head"])

    def fork(self, identifier, name, *, checkpoint_id=None, variant=None):
        with self._transaction() as db:
            revision = None
            if checkpoint_id is not None:
                _identifier(checkpoint_id)
                checkpoint = db.execute(
                    "SELECT revision FROM checkpoints WHERE id=? AND learner=?",
                    (checkpoint_id, identifier),
                ).fetchone()
                if checkpoint is None:
                    raise KeyError("unknown checkpoint")
                revision = checkpoint[0]
            source, raw = self._revision(db, identifier, revision)
            revision = source["revision_id"]
            state = self._unpack(db, raw)
            learner = self._restore(state)
            variant = source["variant"] if variant is None else variant
            new_id = self._new(db, name, variant, identifier)
            learner.teaching.exponent = VARIANTS[variant]
            self._save(db, new_id, *learner, grounding=state.get("grounding"))
            # Copy only teaching history up to the chosen state's publication.
            db.execute(
                """INSERT INTO events(learner,kind,payload,revision,created)
                SELECT ?,kind,payload,revision,created FROM events
                WHERE learner=? AND sequence<=(
                    SELECT MAX(sequence) FROM events WHERE learner=? AND revision=?
                ) ORDER BY sequence""",
                (new_id, identifier, identifier, revision),
            )
            self._event(
                db,
                new_id,
                "fork",
                dict(parent=identifier, parent_revision=revision, variant=variant),
            )
            return self._summary(db, new_id)

    def replay(self, identifier, name, *, variant=None):
        with self._transaction() as db:
            source, source_state = self._revision(db, identifier)
            # Pairing events carry only image provenance. The source owns the bound scans.
            lidar = None
            if "lidar" in source_state["mind"]:
                lidar = self._restore(self._unpack(db, source_state)).mind.lidar
            variant = source["variant"] if variant is None else variant
            rows = db.execute(
                "SELECT sequence,kind,payload FROM events WHERE learner=? ORDER BY sequence",
                (identifier,),
            )
            new_id = self._new(db, name, variant, identifier)
            mind = NativeMind(self.codec, max_patterns=128)
            teaching = TeachingMemory(
                self.codec.dim,
                self.codec.identity,
                exponent=VARIANTS[variant],
                score_space=source_state["teaching"].get("score_space", "raw"),
            )
            learner = _Learner(mind, teaching, [])
            self._save(db, new_id, *learner)
            replayed = []
            for row in rows:
                kind, payload = row["kind"], json.loads(row["payload"])
                if kind == "recurrence_enable":
                    from cliste.native.recurrence import RecurrenceConfig

                    if payload["first_episode"] != mind.size:
                        raise ValueError("recorded recurrence enable boundary differs from replay")
                    mind.enable_recurrence(RecurrenceConfig(**payload["config"]))
                elif kind == "remember":
                    self._remember(db, mind, learner.cards, payload["card_id"])
                elif kind == "pair-lidar":
                    card, episode = payload.get("card_id"), payload.get("episode")
                    recorded_cards = source_state["episode_cards"]
                    if (
                        lidar is None
                        or type(episode) is not int
                        or not 0 <= episode < len(recorded_cards)
                        or recorded_cards[episode] != card
                    ):
                        raise ValueError("invalid recorded LiDAR episode")
                    if self._remember(db, mind, learner.cards, card) != episode:
                        raise ValueError("recorded LiDAR episode differs from replay")
                    lidar.replay_pair(mind, episode)
                elif kind == "teach":
                    for lesson in payload["lessons"]:
                        self._apply_lesson(db, learner, lesson)
                elif kind == "revoke":
                    teaching.revoke(payload["lesson_id"])
                else:
                    continue
                replayed.append(
                    (
                        kind,
                        dict(
                            payload,
                            replayed_from=dict(learner=identifier, sequence=row["sequence"]),
                        ),
                    )
                )
            if lidar is not None and (
                mind.lidar is None or len(mind.lidar.bound) != len(lidar.bound)
            ):
                raise ValueError("incomplete LiDAR pairing history")
            # Preserve the signed examples independently of the current reader.
            grounding = self._unpack(db, source_state.get("grounding"))
            self._save(db, new_id, *learner, grounding=grounding)
            for kind, payload in replayed:
                self._event(db, new_id, kind, payload)
            self._event(
                db,
                new_id,
                "replay",
                dict(
                    source=identifier,
                    variant=variant,
                    replayed_events=len(replayed),
                    grounding="copied recorded signed examples" if grounding else "none",
                ),
            )
            return self._summary(db, new_id)
