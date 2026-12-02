"""Embed train chunks and store them in a local Qdrant folder."""

import json
import logging
import math
import os
import sys
import types
import uuid
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


def _allow_local_qdrant() -> None:
    """Local mode does not call grpc. Some PCs block grpc's native module."""
    try:
        import grpc  # noqa: F401
    except ImportError:
        for name in list(sys.modules):
            if name == "grpc" or name.startswith("grpc."):
                del sys.modules[name]

        class _Grpc(types.ModuleType):
            def __init__(self, name: str) -> None:
                super().__init__(name)
                self.__file__ = name + ".py"
                self.__version__ = "0"

            def __getattr__(self, name: str):
                if name.startswith("__"):
                    raise AttributeError(name)
                if name in ("aio", "experimental", "_cython"):
                    sub = _Grpc(name)
                    setattr(self, name, sub)
                    return sub
                cls = type(name, (), {})
                setattr(self, name, cls)
                return cls

        sys.modules["grpc"] = _Grpc("grpc")


_allow_local_qdrant()

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

ROOT = Path(__file__).resolve().parent
PINS = ROOT / "stack_pins.json"
CHUNKS = ROOT / "out" / "chunks.jsonl"
STORE = ROOT / "qdrant_local"
COLLECTION = "shop_chunks"
QUERY = "South dock is open for inbound crates."
FILTER_QUERY = "packing gland on hand"
BOILER_QUERY = "do not post this note off site"
BOILER_LINE = "Internal shop copy. Do not post this note off site."
NOTES_ID = "4110ff880e413b3526ae0edebd3fcc98b10cdf1fee36a389832e2075e69f51aa"
HELD_OUT = {"validation", "test"}
ABSENT_FILES = ("empty.txt", "sketch.bin")


def load_pins() -> dict:
    return json.loads(PINS.read_text(encoding="utf-8"))


def load_chunks() -> list[dict]:
    rows = []
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def file_type(sources: list[str]) -> str:
    suffixes = []
    for name in sources:
        suffix = Path(name).suffix.lower().lstrip(".")
        if suffix and suffix not in suffixes:
            suffixes.append(suffix)
    return suffixes[0] if suffixes else ""


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, chunk_id))


def encode_texts(model, tokenizer, texts: list[str]) -> list[list[float]]:
    import torch

    vectors: list[list[float]] = []
    for start in range(0, len(texts), 4):
        batch = texts[start : start + 4]
        tokens = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            hidden = model(**tokens).last_hidden_state[:, 0]
            hidden = torch.nn.functional.normalize(hidden, p=2, dim=1)
        vectors.extend(hidden.tolist())
    return vectors


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def open_store() -> QdrantClient:
    STORE.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(STORE))


def recreate(client: QdrantClient, dimension: int) -> None:
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )


def count_document(client: QdrantClient, document_id: str) -> int:
    counted = client.count(
        collection_name=COLLECTION,
        count_filter=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        ),
        exact=True,
    )
    return int(counted.count)


def source_names(client: QdrantClient) -> set[str]:
    names: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=64,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            for name in point.payload.get("sources", []):
                names.add(name)
        if offset is None:
            return names


def search(client: QdrantClient, vector: list[float], language: str | None, limit: int):
    query_filter = None
    if language is not None:
        query_filter = Filter(
            must=[FieldCondition(key="language", match=MatchValue(value=language))]
        )
    found = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    return found.points


def format_hit(rank: int, hit) -> str:
    payload = hit.payload
    sources = ", ".join(payload.get("sources", []))
    return (
        f"  {rank}  {hit.score:.6f}  {payload.get('chunk_id')}  "
        f"{sources}  {payload.get('language')}  {payload.get('file_type')}"
    )


def probe_dimension(client: QdrantClient, dimension: int) -> str:
    name = "dim_probe"
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )
    try:
        client.upsert(
            collection_name=name,
            points=[PointStruct(id=str(uuid.uuid4()), vector=[0.0, 0.0, 0.0], payload={})],
        )
    except Exception as exc:
        message = " ".join(str(exc).split())
        return f"{type(exc).__name__}: {message}"
    finally:
        if client.collection_exists(name):
            client.delete_collection(name)
    return "upsert accepted a short vector"


def main() -> int:
    import torch
    from transformers import AutoModel, AutoTokenizer

    pins = load_pins()
    model_name = pins["embedding_model"]
    revision = pins["embedding_revision"]
    dimension = int(pins["embedding_dimension"])
    chunks = load_chunks()
    train = [row for row in chunks if row.get("split") == "train"]
    held = [row for row in chunks if row.get("split") in HELD_OUT]
    if not train:
        print("no train chunks in out/chunks.jsonl")
        return 1

    print(f"model {model_name}")
    print(f"revision {revision}")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision)
    model.eval()
    model.to("cpu")

    vectors = encode_texts(model, tokenizer, [row["text"] for row in train])
    if any(len(vector) != dimension for vector in vectors):
        print(f"vector width {len(vectors[0])} expected {dimension}")
        return 1

    client = open_store()
    try:
        recreate(client, dimension)
        points = []
        for row, vector in zip(train, vectors):
            points.append(
                PointStruct(
                    id=point_id(row["chunk_id"]),
                    vector=vector,
                    payload={
                        "document_id": row["document_id"],
                        "chunk_id": row["chunk_id"],
                        "split": row["split"],
                        "file_type": file_type(row["sources"]),
                        "language": row["language"],
                        "sources": row["sources"],
                        "start": row["start"],
                        "end": row["end"],
                    },
                )
            )
        client.upsert(collection_name=COLLECTION, points=points)
        info = client.get_collection(COLLECTION)
        params = info.config.params.vectors
        print(f"dimension {params.size}")
        print(f"distance {params.distance}")
        print(f"qdrant-client {version('qdrant-client')}")
        print(f"transformers {version('transformers')}")
        print(f"torch {torch.__version__}")
        print(f"indexed train chunks {len(train)}")
        print(f"skipped held-out chunks {len(held)}")
        print(f"collection {COLLECTION}")
        print(f"points {client.count(COLLECTION, exact=True).count}")

        query_vector = encode_texts(model, tokenizer, [QUERY])[0]
        print("query")
        print(f"  {QUERY}")
        hits = search(client, query_vector, None, 3)
        for rank, hit in enumerate(hits, start=1):
            print(format_hit(rank, hit))

        names = source_names(client)
        empty_points = 0 if "empty.txt" not in names else 1
        sketch_points = 0 if "sketch.bin" not in names else 1
        notes_points = count_document(client, NOTES_ID)
        held_ids = {row["document_id"] for row in held}
        held_points = sum(count_document(client, doc_id) for doc_id in held_ids)

        top_sources = hits[0].payload.get("sources", []) if hits else []
        known_ok = "dock-note.txt" in top_sources
        notes_ok = notes_points == 1
        held_ok = held_points == 0
        absent_ok = empty_points == 0 and sketch_points == 0

        filter_vector = encode_texts(model, tokenizer, [FILTER_QUERY])[0]
        filtered = search(client, filter_vector, "und", 3)
        print("filter language und")
        print(f"  {FILTER_QUERY}")
        for rank, hit in enumerate(filtered, start=1):
            print(format_hit(rank, hit))
        filter_sources = filtered[0].payload.get("sources", []) if filtered else []
        filter_ok = filter_sources == ["inventory.csv"] and len(filtered) == 1

        print("checks")
        print(
            "check known query hits dock-note.txt: "
            + ("PASS" if known_ok else "FAIL")
        )
        print(f"check empty.txt points: {'PASS' if empty_points == 0 else 'FAIL'} {empty_points}")
        print(f"check sketch.bin points: {'PASS' if sketch_points == 0 else 'FAIL'} {sketch_points}")
        print(
            "check notes.txt and notes-copy.txt one point: "
            + ("PASS" if notes_ok else "FAIL")
            + f" {notes_points}"
        )
        notes_rows, _ = client.scroll(
            collection_name=COLLECTION,
            scroll_filter=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=NOTES_ID))]
            ),
            limit=5,
            with_payload=True,
        )
        if notes_rows:
            print("  sources " + ", ".join(notes_rows[0].payload.get("sources", [])))
        print(
            "check held-out document ids absent: "
            + ("PASS" if held_ok else "FAIL")
            + f" {held_points}"
        )
        print(
            "check filter language und: "
            + ("PASS" if filter_ok else "FAIL")
            + " inventory.csv"
        )

        empty_vector = encode_texts(model, tokenizer, [""])[0]
        empty_norm = math.sqrt(sum(value * value for value in empty_vector))
        print(
            f"empty text vector dim {len(empty_vector)} norm {empty_norm:.3f} indexed no"
        )
        mismatch = probe_dimension(client, dimension)
        print(f"dimension mismatch {mismatch}")

        cleaned = next(
            row["text"] for row in train if "hyphen.txt" in row["sources"]
        )
        boiler_vectors = encode_texts(
            model, tokenizer, [BOILER_QUERY, BOILER_LINE, cleaned]
        )
        print("boilerplate")
        print(f"  {BOILER_QUERY}")
        print(f"  raw line {dot(boiler_vectors[0], boiler_vectors[1]):.6f}")
        print(f"  cleaned hyphen.txt {dot(boiler_vectors[0], boiler_vectors[2]):.6f}")

        for name in ABSENT_FILES:
            if name in names:
                absent_ok = False
        if not all([known_ok, notes_ok, held_ok, absent_ok, filter_ok]):
            return 1
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
