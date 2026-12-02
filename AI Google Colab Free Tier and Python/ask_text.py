"""Ask two questions with the trained SentenceTransformer.

The answer is the closest chunk. This model does not write a new paragraph.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "text_model"
ROWS_PATH = HERE / "rows.jsonl"
TURNS_PATH = HERE / "turns.jsonl"
QUESTIONS = [
    "What document information is in MCUXIDECTUG Rev. 9?",
    "What is the issue description of the problem?",
]


def main() -> None:
    if not MODEL_DIR.is_dir() or not ROWS_PATH.is_file():
        raise SystemExit("Run train_text.py before ask_text.py.")
    rows = []
    with ROWS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) != 627:
        raise SystemExit(f"expected 627 rows, found {len(rows)}")
    model = SentenceTransformer(str(MODEL_DIR))
    documents = model.encode(
        [row["text"] for row in rows],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    turns = []
    for question in QUESTIONS:
        query = model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = documents @ query[0]
        order = np.argsort(-scores)[:4]
        hits = [rows[int(index)] for index in order]
        top = hits[0]
        turn = {
            "answer": top["text"],
            "chunk_ids": [hit["chunk_id"] for hit in hits],
            "pages": [hit["page"] for hit in hits],
            "question": question,
        }
        turns.append(turn)
        print("question", question)
        print("pages", turn["pages"])
        print("chunk_ids", turn["chunk_ids"])
        print("top page", top["page"])
        print("top chunk", top["chunk_id"])
    with TURNS_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        for turn in turns:
            handle.write(json.dumps(turn, ensure_ascii=True, sort_keys=True))
            handle.write("\n")
    print("wrote", TURNS_PATH.name)


if __name__ == "__main__":
    sys.exit(main())
