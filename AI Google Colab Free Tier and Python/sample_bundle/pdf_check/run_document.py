"""Ingest one PDF, hold out four pages, embed the rest with EmbeddingGemma 2."""

import hashlib
import importlib.metadata
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[2] / "info" / "MCUXIDECTUG.pdf"
DUMPS = HERE / "dumps"
VALIDATION_PAGES = {10, 15, 18, 20}
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
COLLECTION = "mcux_chunks"

HEADER_LINES = {
    "nxp semiconductors mcuxidectug",
    "mcuxpresso config tools user's guide (ide)",
}
FOOTER_RE = re.compile(r"user guide\s+rev\.\s+\d+", re.I)
PAGE_NO_RE = re.compile(r"^\d+\s*/\s*148$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")


def clean_page(raw: str) -> tuple[str, list[str]]:
    removed = []
    kept = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = " ".join(line.split())
        if not stripped:
            continue
        key = stripped.lower()
        if key in HEADER_LINES or FOOTER_RE.search(stripped) or PAGE_NO_RE.match(stripped):
            removed.append(stripped)
            continue
        kept.append(stripped)
    text = "\n".join(kept).strip()
    return text, removed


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
    import torch
    from pypdf import PdfReader
    from pymilvus import MilvusClient
    from sentence_transformers import SentenceTransformer

    if not PDF.exists():
        raise SystemExit(f"missing {PDF}")
    DUMPS.mkdir(parents=True, exist_ok=True)
    pdf_bytes = PDF.read_bytes()
    document_id = sha256_bytes(pdf_bytes)
    reader = PdfReader(str(PDF))
    print("pdf", PDF.name)
    print("bytes", len(pdf_bytes))
    print("sha256", document_id)
    print("pages", len(reader.pages))
    print("pypdf", importlib.metadata.version("pypdf"))
    print("sentence-transformers", importlib.metadata.version("sentence-transformers"))
    print("pymilvus", importlib.metadata.version("pymilvus"))
    print("milvus-lite", importlib.metadata.version("milvus-lite"))
    print("torch", torch.__version__)
    print("python", sys.version.split()[0])

    page_rows = []
    clean_rows = []
    for number, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        page_rows.append(
            {
                "document_id": document_id,
                "page": number,
                "raw_chars": len(raw),
                "raw_sha256": sha256_text(raw),
                "text": raw,
            }
        )
        cleaned, removed = clean_page(raw)
        clean_rows.append(
            {
                "document_id": document_id,
                "page": number,
                "clean_chars": len(cleaned),
                "clean_sha256": sha256_text(cleaned),
                "removed_lines": removed,
                "text": cleaned,
            }
        )
    write_jsonl(DUMPS / "01_pages.jsonl", page_rows)
    write_jsonl(DUMPS / "02_clean.jsonl", clean_rows)

    train_pages = []
    validation_pages = []
    for row in clean_rows:
        target = validation_pages if row["page"] in VALIDATION_PAGES else train_pages
        target.append(row)
    split_summary = {
        "document_id": document_id,
        "validation_pages": sorted(VALIDATION_PAGES),
        "train_pages": [row["page"] for row in train_pages if row["clean_chars"]],
        "train_pages_empty": [row["page"] for row in train_pages if not row["clean_chars"]],
        "validation_chars": {row["page"]: row["clean_chars"] for row in validation_pages},
    }
    (DUMPS / "03_split.json").write_text(
        json.dumps(split_summary, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_jsonl(
        DUMPS / "05_validation_pages.jsonl",
        [
            {
                "document_id": document_id,
                "page": row["page"],
                "clean_chars": row["clean_chars"],
                "clean_sha256": row["clean_sha256"],
                "split": "validation",
                "text": row["text"],
            }
            for row in validation_pages
        ],
    )

    chunk_rows = []
    for row in train_pages:
        if not row["text"]:
            continue
        for start, end, piece in chunks_for(row["text"]):
            chunk_id = f"p{row['page']:03d}-{start}-{end}"
            chunk_rows.append(
                {
                    "chunk_id": chunk_id,
                    "clean_sha256": row["clean_sha256"],
                    "document_id": document_id,
                    "end": end,
                    "page": row["page"],
                    "split": "train",
                    "start": start,
                    "text": piece,
                    "text_sha256": sha256_text(piece),
                }
            )
    write_jsonl(DUMPS / "04_train_chunks.jsonl", chunk_rows)
    print("train pages with text", len(split_summary["train_pages"]))
    print("validation pages", sorted(VALIDATION_PAGES))
    print("chunks", len(chunk_rows))

    model = SentenceTransformer(
        "google/embeddinggemma-2",
        model_kwargs={"dtype": torch.float32},
    )
    texts = [row["text"] for row in chunk_rows]
    vectors = model.encode(texts, convert_to_numpy=True)
    if len(vectors) != len(chunk_rows) or vectors.shape[1] != 768:
        raise SystemExit(f"vector shape {getattr(vectors, 'shape', None)}")
    vector_rows = []
    milvus_rows = []
    for row, vector in zip(chunk_rows, vectors):
        vector_rows.append(
            {
                "chunk_id": row["chunk_id"],
                "dim": 768,
                "document_id": document_id,
                "page": row["page"],
                "split": "train",
                "text_sha256": row["text_sha256"],
                "vector": [round(float(value), 6) for value in vector],
            }
        )
        milvus_rows.append(
            {
                "chunk_id": row["chunk_id"],
                "document_id": document_id,
                "page": row["page"],
                "split": "train",
                "text_sha256": row["text_sha256"],
                "vector": vector.tolist(),
            }
        )
    write_jsonl(DUMPS / "06_vectors.jsonl", vector_rows)

    store = HERE / "milvus_mcux.db"
    if store.exists():
        import shutil

        shutil.rmtree(store) if store.is_dir() else store.unlink()
    client = MilvusClient(str(store))
    client.create_collection(
        collection_name=COLLECTION,
        dimension=768,
        primary_field_name="chunk_id",
        id_type="string",
        max_length=64,
        metric_type="COSINE",
        auto_id=False,
    )
    batch = 64
    for start in range(0, len(milvus_rows), batch):
        client.insert(collection_name=COLLECTION, data=milvus_rows[start : start + batch])
    points = client.get_collection_stats(COLLECTION)["row_count"]

    query_page = next(row for row in validation_pages if row["page"] == 18)
    query = " ".join(query_page["text"].split())
    query = query[:200]
    query_vector = model.encode_query([query], convert_to_numpy=True)[0]
    hits = client.search(
        collection_name=COLLECTION,
        data=[query_vector.tolist()],
        limit=5,
        output_fields=["page", "split", "text_sha256"],
    )[0]
    hit_rows = []
    for rank, hit in enumerate(hits, start=1):
        entity = hit["entity"]
        chunk_id = hit.get("chunk_id") or hit.id
        hit_rows.append(
            {
                "chunk_id": chunk_id,
                "distance": round(float(hit["distance"]), 6),
                "page": entity["page"],
                "rank": rank,
                "split": entity["split"],
            }
        )
        print(
            f"hit {rank} {hit['distance']:.6f} page {entity['page']} {chunk_id}"
        )
    search_dump = {
        "collection": COLLECTION,
        "held_out_pages_in_hits": sorted({row["page"] for row in hit_rows} & VALIDATION_PAGES),
        "hits": hit_rows,
        "points": points,
        "query_page": 18,
        "query_preview": query[:120],
    }
    (DUMPS / "07_search.json").write_text(
        json.dumps(search_dump, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    held = search_dump["held_out_pages_in_hits"]
    print("points", points)
    print("validation pages absent from hits", held == [])
    client.close()
    if points != len(chunk_rows):
        raise SystemExit("milvus row count does not match the chunk file")
    if held:
        raise SystemExit(f"validation pages were stored: {held}")
    print("check train chunks stored: PASS")
    print("check validation pages absent: PASS")


if __name__ == "__main__":
    main()
