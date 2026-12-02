"""Build a Milvus index of all 627 chunks. Does not update EmbeddingGemma."""

import importlib.metadata
import json
import sys
from pathlib import Path

import torch
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent


def find_clean() -> Path:
    candidates = [
        HERE.parents[1] / "phase1" / "pdf_check" / "dumps" / "02_clean.jsonl",
        HERE.parents[1] / "pdf_check" / "dumps" / "02_clean.jsonl",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit("Place the Phase 1 file pdf_check/dumps/02_clean.jsonl next to the phase2 folder.")


CLEAN = find_clean()
ROWS = HERE.parent / "train" / "rows.jsonl"
CHUNKS = HERE / "chunks.jsonl"
STORE = HERE / "milvus_all.db"
LOG = HERE / "index_log.txt"
COLLECTION = "mcux_all_chunks"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
REQUIRED_PAGES = {10, 15, 18, 20}


def chunks_for(text: str) -> list[tuple[int, int, str]]:
    if not text:
        return []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    spans = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        piece = text[start:end].strip()
        if piece:
            spans.append((start, end, piece))
        if end == len(text):
            break
        start += step
    return spans


def main() -> None:
    pages = [json.loads(line) for line in CLEAN.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in ROWS.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_ids = {row["chunk_id"] for row in rows}
    chunks = []
    for page in pages:
        for start, end, piece in chunks_for(page["text"]):
            chunks.append(
                {
                    "chunk_id": f"p{page['page']:03d}-{start}-{end}",
                    "document_id": page["document_id"],
                    "page": page["page"],
                    "text": piece,
                }
            )
    found_pages = {row["page"] for row in chunks}
    if len(chunks) != 627 or len(found_pages) != 148:
        raise SystemExit(f"count {len(chunks)} pages {len(found_pages)}")
    if {row["chunk_id"] for row in chunks} != expected_ids:
        raise SystemExit("chunk ids do not match the training rows")
    if not REQUIRED_PAGES <= found_pages:
        raise SystemExit("required pages missing")
    model = SentenceTransformer("google/embeddinggemma-2", model_kwargs={"dtype": torch.float32})
    vectors = model.encode([row["text"] for row in chunks], convert_to_numpy=True)
    if vectors.shape != (627, 768):
        raise SystemExit(f"vector shape {vectors.shape}")
    if STORE.exists():
        import shutil

        shutil.rmtree(STORE) if STORE.is_dir() else STORE.unlink()
    client = MilvusClient(str(STORE))
    client.create_collection(
        collection_name=COLLECTION,
        dimension=768,
        primary_field_name="chunk_id",
        id_type="string",
        max_length=64,
        metric_type="COSINE",
        auto_id=False,
    )
    payload = []
    for row, vector in zip(chunks, vectors):
        payload.append(
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "page": row["page"],
                "vector": vector.tolist(),
            }
        )
    for start in range(0, len(payload), 64):
        client.insert(collection_name=COLLECTION, data=payload[start : start + 64])
    stored = client.get_collection_stats(COLLECTION)["row_count"]
    if stored != 627:
        raise SystemExit(f"milvus rows {stored}")
    stored_pages = set()
    for row in chunks:
        got = client.get(collection_name=COLLECTION, ids=[row["chunk_id"]], output_fields=["page"])
        if got:
            stored_pages.add(got[0]["page"])
    lines = [
        "model google/embeddinggemma-2",
        "embedding weights updated False",
        f"sentence-transformers {importlib.metadata.version('sentence-transformers')}",
        f"pymilvus {importlib.metadata.version('pymilvus')}",
        f"milvus-lite {importlib.metadata.version('milvus-lite')}",
        f"transformers {importlib.metadata.version('transformers')}",
        f"torch {torch.__version__}",
        f"python {sys.version.split()[0]}",
        "collection mcux_all_chunks",
        "metric COSINE",
        "dim 768",
        f"rows {stored}",
        f"pages {len(stored_pages)}",
        f"required pages present {sorted(REQUIRED_PAGES)}",
        "chunk ids match the training rows",
    ]
    client.close()
    text = "\n".join(lines) + "\n"
    LOG.write_text(text, encoding="utf-8")
    with CHUNKS.open("w", encoding="utf-8", newline="\n") as handle:
        for row in chunks:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")
    print(text, end="")


if __name__ == "__main__":
    sys.exit(main())
