"""Keep EmbeddingGemma loaded and answer one search request per line."""

import json
import sys
from pathlib import Path

import torch
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
STORE = HERE / "milvus_all.db"
COLLECTION = "mcux_all_chunks"
LIMIT = 4


def main() -> None:
    model = SentenceTransformer("google/embeddinggemma-2", model_kwargs={"dtype": torch.float32})
    client = MilvusClient(str(STORE))
    client.load_collection(COLLECTION)
    sys.stdout.write("ready\n")
    sys.stdout.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        question = json.loads(line)["question"]
        vector = model.encode_query([question], convert_to_numpy=True)[0]
        hits = client.search(
            collection_name=COLLECTION,
            data=[vector.tolist()],
            limit=LIMIT,
            output_fields=["page"],
        )[0]
        rows = []
        for hit in hits:
            rows.append(
                {
                    "chunk_id": hit.get("chunk_id") or hit.id,
                    "distance": round(float(hit["distance"]), 6),
                    "page": hit["entity"]["page"],
                }
            )
        sys.stdout.write(json.dumps({"hits": rows}, ensure_ascii=True) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    sys.exit(main())
