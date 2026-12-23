"""Transactional teaching sessions over native minds, with shared immutable tensors.

Observer labels and annotations never enter the codec or teaching calculations.
The database owns independent learners; original research lives remain untouched.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps
import torch

from cliste.core.tensors import content_digest
from cliste.life.media import png_bytes
from cliste.life.visual.association import associate_vectors
from cliste.core.mind import Mind
from cliste.life.visual.snapshot import restore as restore_visual_mind
from cliste.life.visual.perception import create_visual_mind
from cliste.codecs.visual_references import content_reference, validate_reference
from cliste.codecs.representation import CORE, decode_dimensions, region_origins, valid_digest
from cliste.life.teaching import TeachingMemory, compare_percepts

if TYPE_CHECKING:
    from cliste.life.grounding import GroundingMemory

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


@dataclass
class _Learner:
    """One continuing learner, its learning operations and card provenance."""

    mind: Mind
    teaching: TeachingMemory
    cards: list[str | None]
    teaching_sources: dict[str, str | None] = field(default_factory=dict)
    grounding: GroundingMemory | None = None
    grounding_details: dict | None = None

    def retained(self, episode):
        if (
            type(episode) is not int
            or not 0 <= episode < len(self.cards)
            or self.cards[episode] is None
        ):
            raise KeyError("unknown remembered episode")
        memory = self.mind.perception.history
        return memory.dense_percept_at(episode)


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
            if any(type(key) is not str for key in value):
                if any(type(key) is not int for key in value):
                    raise ValueError("saved learner mapping requires string or integer keys")
                # JSON object keys are strings. Preserve common history's
                # integer state slots, including their order and digest.
                return {"$int_map": [[key, self._pack(db, item)] for key, item in value.items()]}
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
            if set(value) == {"$int_map"}:
                entries = value["$int_map"]
                if not isinstance(entries, list):
                    raise ValueError("invalid saved learner integer mapping")
                result = {}
                for pair in entries:
                    if (
                        not isinstance(pair, list)
                        or len(pair) != 2
                        or type(pair[0]) is not int
                        or pair[0] in result
                    ):
                        raise ValueError("invalid saved learner integer mapping")
                    result[pair[0]] = self._unpack(db, pair[1])
                return result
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
        if raw.get("schema") != 2:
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
        mind = restore_visual_mind(self.codec, state["mind"])
        teaching = TeachingMemory.from_state(
            state["teaching"], mind=mind, identity=self.codec.identity
        )
        cards = state["episode_cards"]
        self._validate_cards(mind, cards)
        sources = state.get("teaching_sources")
        self._validate_teaching_cards(state["teaching"], cards, sources)
        learner = _Learner(mind, teaching, list(cards), dict(sources))
        saved = state.get("grounding")
        if saved is not None:
            from cliste.life.grounding import GroundingMemory

            if not isinstance(saved, dict) or set(saved) != {"reader_sha256", "lessons", "memory"}:
                raise ValueError("invalid saved grounding metadata")
            learner.grounding = GroundingMemory.from_state(
                saved["memory"], mind=mind, identity=self.codec.identity
            )
            learner.grounding_details = dict(
                reader_sha256=saved["reader_sha256"], lessons=deepcopy(saved["lessons"])
            )
            self._validate_grounding_details(
                learner.grounding, learner.grounding_details, saved["memory"]
            )
        return learner

    @staticmethod
    def _validate_cards(mind, cards):
        if not isinstance(cards, list) or len(cards) != mind.size:
            raise ValueError("saved episode provenance does not match retained history")
        rows = tuple(index for index, card in enumerate(cards) if card is not None)
        identifiers = [cards[row] for row in rows]
        if (
            rows != mind.perception.history.read_view().eligible_indices
            or any(not isinstance(card, str) for card in identifiers)
            or len(set(identifiers)) != len(identifiers)
        ):
            raise ValueError("saved card provenance does not match visual encounters")

    @staticmethod
    def _validate_teaching_cards(teaching, cards, sources):
        if (
            not isinstance(sources, dict)
            or set(sources) != {lesson["lesson_id"] for lesson in teaching["lessons"]}
            or any(
                encoding not in (None, "incoming_pixels", "retained_memory")
                for encoding in sources.values()
            )
        ):
            raise ValueError("saved teaching source encoding differs from retained lessons")
        for lesson in teaching["lessons"]:
            related = lesson["related"]
            if (
                len(related) != 2
                or any(type(row) is not int or not 0 <= row < len(cards) for row in related)
                or [cards[row] for row in related] != [lesson["source_ref"], lesson["target_ref"]]
            ):
                raise ValueError("saved teaching provenance does not match visual encounters")

    @staticmethod
    def _validate_grounding_details(grounding, details, learning_state):
        if (
            not isinstance(details, dict)
            or set(details) != {"reader_sha256", "lessons"}
            or not valid_digest(details["reader_sha256"])
            or not isinstance(details["lessons"], list)
            or len(details["lessons"]) != len(learning_state["lessons"])
        ):
            raise ValueError("invalid saved grounding metadata")
        for displayed, actual in zip(details["lessons"], learning_state["lessons"], strict=True):
            if (
                not isinstance(displayed, dict)
                or set(displayed)
                != {
                    "lesson_id",
                    "source",
                    "target",
                    "regions",
                    "positive",
                    "reading_text",
                    "active",
                }
                or displayed["lesson_id"] != actual["lesson_id"]
                or type(displayed["active"]) is not bool
                or displayed["active"] != actual["active"]
                or type(displayed["positive"]) is not bool
                or not isinstance(displayed["source"], str)
                or not isinstance(displayed["target"], str)
                or not isinstance(displayed["reading_text"], str)
                or not isinstance(displayed["regions"], list)
                or any(type(index) is not int for index in displayed["regions"])
            ):
                raise ValueError("saved grounding metadata differs from retained lessons")
            references = [json.loads(ref) for ref in actual["source_refs"]]
            if any(
                not isinstance(ref, dict) or ref.get("card_id") != displayed["target"]
                for ref in references
            ) or displayed["regions"] != [ref.get("region") for ref in references]:
                raise ValueError("saved grounding region provenance differs from retained examples")
            _, _, signs = grounding.lesson_evidence(actual["lesson_id"])
            if not bool((signs == (1 if displayed["positive"] else -1)).all()):
                raise ValueError("saved grounding polarity differs from retained examples")

    def _save(self, db, identifier, learner, *, event=None):
        mind, teaching, cards = learner.mind, learner.teaching, learner.cards
        if teaching.mind is not mind or (
            learner.grounding is not None and learner.grounding.mind is not mind
        ):
            raise ValueError("learning components must belong to the saved learner")
        if (learner.grounding is None) != (learner.grounding_details is None):
            raise ValueError("grounding metadata must accompany the learning component")
        cards.extend([None] * (mind.size - len(cards)))
        self._validate_cards(mind, cards)
        teaching_state = teaching.state()
        self._validate_teaching_cards(teaching_state, cards, learner.teaching_sources)
        sequence = db.execute(
            "SELECT COALESCE(MAX(sequence),0)+1 FROM revisions WHERE learner=?", (identifier,)
        ).fetchone()[0]
        revision = uuid4().hex
        state = dict(
            schema=2,
            mind=mind.state(),
            teaching=teaching_state,
            teaching_sources=dict(learner.teaching_sources),
            episode_cards=cards,
        )
        if mind.perception.recurrence is not None:
            state["recurrence_summary"] = self._recurrence_summary(mind)
        if learner.grounding is not None:
            learning_state = learner.grounding.state()
            self._validate_grounding_details(
                learner.grounding, learner.grounding_details, learning_state
            )
            state["grounding"] = dict(learner.grounding_details, memory=learning_state)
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
            episodes=sum(card is not None for card in raw["episode_cards"]),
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
            mind = create_visual_mind(self.codec, max_patterns=128)
            teaching = TeachingMemory(mind, self.codec.identity, exponent=VARIANTS[variant])
            payload = dict(variant=variant, codec_identity=list(self.codec.identity))
            self._save(db, identifier, _Learner(mind, teaching, []), event=("created", payload))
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
        self._save(db, identifier, learner, event=("remember", dict(card_id=card, episode=episode)))
        return episode

    def _remember(self, db, mind, cards, card):
        if card not in cards:
            pixels = _pixels(self._card_data(db, card))
            if mind.perception.recurrence is None:
                episode = mind.observe(pixels)
            else:
                # Encoding metadata and labels do not manufacture new visual sources.
                source_id = hashlib.sha256(
                    _json(list(pixels.shape)).encode() + b"\0" + pixels.numpy().tobytes()
                ).hexdigest()
                episode = mind.observe(pixels, source_id=source_id)
            cards.extend([None] * (episode - len(cards)))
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
            previous = learner.mind.size
            result = learner.mind.perception.remember_lidar(scan, episode)
            if learner.mind.size != previous:
                payload = dict(card_id=card_id, episode=episode)
                self._save(db, identifier, learner, event=("pair-lidar", payload))
            return result

    def query_lidar(self, identifier, scan, *, include_images=False):
        with self._transaction() as db:
            mind = self._load(db, identifier).mind
            return mind.perception.query_lidar(scan, include_images=include_images)

    def lidar_from_card(self, identifier, card_id):
        with self._transaction() as db:
            mind = self._load(db, identifier).mind
            return mind.perception.lidar_from_image(_pixels(self._card_data(db, card_id)))

    @staticmethod
    def _recurrence_summary(mind):
        recurrence = mind.perception.recurrence
        if recurrence is None:
            return dict(enabled=False, experimental=True)
        details = recurrence.status()
        return dict(
            details,
            enabled=True,
            experimental=True,
            local_patterns=mind.perception.bank.n,
            local_capacity=mind.perception.bank.config.max_entries,
            arrangement_capacity=recurrence.config.max_arrangements,
            older_memories=len(mind.perception.history.read_view().eligible_indices)
            - details["occurrence_episodes"],
            local_bank_bytes=mind.perception.bank.n * (mind.perception.codec.dim * 8 + 8),
            added_storage_bytes=details["storage_bytes"]["total"],
        )

    def enable_recurrence(self, identifier):
        """Opt into future acquisition; never infer lost histories for older memories."""
        from cliste.life.visual.recurrence import RecurrenceConfig

        with self._transaction() as db:
            learner = self._load(db, identifier)
            config = RecurrenceConfig()
            learner.mind.perception.enable_recurrence(config)
            payload = dict(config=asdict(config), first_episode=learner.mind.size)
            self._save(db, identifier, learner, event=("recurrence_enable", payload))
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
            if mind.perception.recurrence is None:
                raise ValueError("enable recurring visual acquisition for this learner first")
            pixels = _pixels(self._card_data(db, card_id))
            acquired = mind.perception.associate_recurrence(
                pixels, min_support=min_support, limit=top_k
            )
            aligned = (
                mind.perception.associate_recurrence_alignment(
                    pixels, min_support=min_support, limit=top_k
                )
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
        from cliste.codecs.visual_reading import read_percept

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

    def _grounding(self, learner):
        from cliste.life.grounding import GroundingMemory, RegionDescriptor

        if self.reader is None:
            raise ValueError("no experimental reader is loaded for this workspace")
        details = learner.grounding_details
        if details and details["reader_sha256"] != self.reader.checkpoint_sha256:
            raise ValueError("grounding lessons belong to a different reader; load that reader")
        if learner.grounding is None:
            learner.grounding = GroundingMemory(learner.mind, self.codec.identity)
            learner.grounding_details = dict(
                reader_sha256=self.reader.checkpoint_sha256, lessons=[]
            )
        return RegionDescriptor(self.codec), learner.grounding, learner.grounding_details

    def ground(self, identifier, source, target, regions, *, positive, reading_token):
        """Teach from the reader's vector and user-selected visual regions, never labels."""
        from cliste.codecs.visual_reading import read_vector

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
            learner = self._load(db, identifier)
            descriptor, memory, details = self._grounding(learner)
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
            details["lessons"].append(lesson)
            self._save(
                db,
                identifier,
                learner,
                event=("ground", lesson),
            )
            return dict(
                lesson=lesson,
                reading=reading.diagnostics,
                experimental=True,
                elapsed_ms=1000 * (time.perf_counter() - started),
            )

    def ground_query(self, identifier, source, target):
        from cliste.codecs.visual_reading import read_vector

        started = time.perf_counter()
        with self._transaction() as db:
            descriptor, memory, _ = self._grounding(self._load(db, identifier))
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
            learner = self._load(db, identifier)
            if learner.grounding is None or learner.grounding_details is None:
                raise ValueError("unknown grounding lesson_id")
            learner.grounding.revoke(lesson_id)
            for lesson in learner.grounding_details["lessons"]:
                if lesson["lesson_id"] == lesson_id:
                    lesson["active"] = False
            self._save(
                db,
                identifier,
                learner,
                event=("ground_revoke", dict(lesson_id=lesson_id)),
            )
            return self._summary(db, identifier)

    def teach(self, identifier, source, target, *, both=False, strength=1.0):
        return self._teach(identifier, source, target, both, strength, references=False)

    def revoke(self, identifier, lesson_id):
        with self._transaction() as db:
            learner = self._load(db, identifier)
            learner.teaching.revoke(lesson_id)
            self._save(db, identifier, learner, event=("revoke", dict(lesson_id=lesson_id)))
            return self._summary(db, identifier)

    def teach_references(self, identifier, source, target, *, both=False, strength=1.0):
        """Teach explicit incoming or retained source content through the same rule."""
        return self._teach(identifier, source, target, both, strength, references=True)

    def _apply_lesson(self, db, learner, lesson, content=None, *, replay_source=None):
        """Apply a new example or replay its actual previously retained cue evidence."""
        encoding = lesson.get("source_encoding")
        if encoding not in (None, "incoming_pixels", "retained_memory"):
            raise ValueError("unknown recorded teaching source encoding")
        source, target = lesson["source"], lesson["target"]
        left = self._remember(db, learner.mind, learner.cards, source)
        right = self._remember(db, learner.mind, learner.cards, target)
        if replay_source is not None:
            if lesson["lesson_id"] not in replay_source.teaching_sources or (
                replay_source.teaching_sources[lesson["lesson_id"]] != encoding
            ):
                raise ValueError(
                    "recorded teaching source encoding differs from retained provenance"
                )
            saved = learner.teaching.replay_lesson(
                replay_source.teaching,
                lesson["lesson_id"],
                source_episode=left,
                target_episode=right,
            )
            if (saved["source_ref"], saved["target_ref"], saved["strength"]) != (
                source,
                target,
                lesson["strength"],
            ):
                raise ValueError("recorded teaching event differs from retained evidence")
            learner.teaching_sources[lesson["lesson_id"]] = encoding
            return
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
            source_episode=left,
            target_episode=right,
        )
        learner.teaching_sources[lesson["lesson_id"]] = encoding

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
            self._save(db, identifier, learner, event=("teach", payload))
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
        mind, learned, cards = learner.mind, learner.teaching, learner.cards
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
            self._save(db, new_id, learner)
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
            source_full = self._unpack(db, source_state)
            source_learner = self._restore(source_full)
            # Pairing events carry only image provenance. The source owns the bound scans.
            lidar = source_learner.mind.perception.lidar
            variant = source["variant"] if variant is None else variant
            rows = db.execute(
                "SELECT sequence,kind,payload FROM events WHERE learner=? ORDER BY sequence",
                (identifier,),
            )
            new_id = self._new(db, name, variant, identifier)
            mind = create_visual_mind(self.codec, max_patterns=128)
            teaching = TeachingMemory(
                mind,
                self.codec.identity,
                exponent=VARIANTS[variant],
                score_space=source_state["teaching"].get("score_space", "raw"),
            )
            learner = _Learner(mind, teaching, [])
            source_grounding = source_full.get("grounding")
            original_grounding = source_learner.grounding
            replay_grounding = grounding = None
            ground_lessons = {}
            if original_grounding is not None:
                from cliste.life.grounding import GroundingMemory

                replay_grounding = GroundingMemory(
                    mind,
                    self.codec.identity,
                    ridge=original_grounding.ridge,
                    lexical_threshold=original_grounding.lexical_threshold,
                    descriptor=original_grounding.descriptor,
                    codebook=original_grounding.codebook,
                )
                ground_lessons = {item["lesson_id"]: item for item in source_grounding["lessons"]}
                grounding = dict(reader_sha256=source_grounding["reader_sha256"], lessons=[])
                learner.grounding = replay_grounding
                learner.grounding_details = grounding
            self._save(db, new_id, learner)
            replayed = []
            for row in rows:
                kind, payload = row["kind"], json.loads(row["payload"])
                if kind == "recurrence_enable":
                    from cliste.life.visual.recurrence import RecurrenceConfig

                    if payload["first_episode"] != mind.size:
                        raise ValueError("recorded recurrence enable boundary differs from replay")
                    mind.perception.enable_recurrence(RecurrenceConfig(**payload["config"]))
                elif kind == "remember":
                    episode = self._remember(db, mind, learner.cards, payload["card_id"])
                    if type(payload.get("episode")) is not int or payload["episode"] != episode:
                        raise ValueError("recorded visual episode differs from replay")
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
                        self._apply_lesson(db, learner, lesson, replay_source=source_learner)
                elif kind == "revoke":
                    teaching.revoke(payload["lesson_id"])
                elif kind == "ground":
                    lesson_id = payload["lesson_id"]
                    original = ground_lessons.get(lesson_id)
                    if (
                        original is None
                        or original_grounding is None
                        or replay_grounding is None
                        or grounding is None
                        or any(
                            payload.get(key) != original[key]
                            for key in ("source", "target", "regions", "positive", "reading_text")
                        )
                    ):
                        raise ValueError("recorded grounding event differs from retained evidence")
                    replay_grounding.replay_lesson(original_grounding, lesson_id)
                    grounding["lessons"].append(dict(original, active=True))
                elif kind == "ground_revoke":
                    if replay_grounding is None or grounding is None:
                        raise ValueError("grounding revocation has no recorded evidence")
                    replay_grounding.revoke(payload["lesson_id"])
                    for lesson in grounding["lessons"]:
                        if lesson["lesson_id"] == payload["lesson_id"]:
                            lesson["active"] = False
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
                mind.perception.lidar is None or len(mind.perception.lidar) != len(lidar)
            ):
                raise ValueError("incomplete LiDAR pairing history")
            if teaching.state()["lessons"] != source_learner.teaching.state()["lessons"]:
                raise ValueError("incomplete or inconsistent teaching history")
            learner.cards.extend([None] * (mind.size - len(learner.cards)))
            if mind.size != source_learner.mind.size or learner.cards != source_learner.cards:
                raise ValueError("incomplete or inconsistent visual replay history")
            if replay_grounding is not None and grounding is not None:
                # Re-admitted actual signed bytes and chronology must match the source.
                if dict(grounding, memory=replay_grounding.state()) != source_grounding:
                    raise ValueError("incomplete or inconsistent grounding history")
            self._save(db, new_id, learner)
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
                    grounding="replayed retained signed examples" if grounding else "none",
                ),
            )
            return self._summary(db, new_id)
