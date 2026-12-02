"""Train a free SentenceTransformer on the Phase 1 cleaned pages.

Google Colab Free Tier runs this file on Ubuntu. The same file runs outside Colab.
"""

import json
import os
import platform
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
EXPECTED_ROWS = 627
EXPECTED_PAGES = 148
REQUIRED_PAGES = {10, 15, 18, 20}
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
SEED = 1
HERE = Path(__file__).resolve().parent
LOG_PATH = HERE / "train_log.txt"
MODEL_DIR = HERE / "text_model"


def find_clean() -> Path:
    env = os.environ.get("CLEAN_JSONL", "").strip()
    if env:
        path = Path(env)
        if path.is_file():
            return path
        raise SystemExit("CLEAN_JSONL is set, but that file is not there.")
    candidates = [
        HERE.parent.parent / "phase1" / "pdf_check" / "dumps" / "02_clean.jsonl",
        HERE.parent / "phase1" / "pdf_check" / "dumps" / "02_clean.jsonl",
        HERE / "pdf_check" / "dumps" / "02_clean.jsonl",
        Path("/content/pdf_check/dumps/02_clean.jsonl"),
        Path("/content/phase1/pdf_check/dumps/02_clean.jsonl"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit(
        "Place the Phase 1 file pdf_check/dumps/02_clean.jsonl next to this folder, "
        "or set CLEAN_JSONL to that file."
    )


def chunks_for(text: str) -> list[tuple[int, int, str]]:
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


def shift_pair(text: str) -> tuple[str, str]:
    period = text.find(". ")
    if 20 <= period <= 160:
        cut = period + 1
    else:
        cut = min(140, max(1, len(text) // 4))
        window = text[cut : cut + 40]
        space = window.find(" ")
        if space >= 0:
            cut += space
    if cut >= len(text):
        cut = max(1, len(text) // 4)
    opening = text[:cut].rstrip()
    following = text[cut:].lstrip()
    if not opening or not following or opening == following:
        raise SystemExit("a chunk could not be split into two different strings")
    return opening, following


def load_rows(clean: Path) -> tuple[list[dict], list[dict]]:
    pages = []
    with clean.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pages.append(json.loads(line))
    rows = []
    for page in pages:
        for start, end, piece in chunks_for(page["text"]):
            opening, following = shift_pair(piece)
            rows.append(
                {
                    "chunk_id": f"p{page['page']:03d}-{start}-{end}",
                    "document_id": page["document_id"],
                    "following": following,
                    "opening": opening,
                    "page": page["page"],
                    "text": piece,
                }
            )
    page_counts = Counter(row["page"] for row in rows)
    page_numbers = set(page_counts)
    if len(rows) != EXPECTED_ROWS or len(page_numbers) != EXPECTED_PAGES:
        raise SystemExit(f"row count {len(rows)}, page count {len(page_numbers)}")
    if not REQUIRED_PAGES <= page_numbers:
        raise SystemExit("pages 10, 15, 18, and 20 must all be in the file")
    eligible = [i for i, row in enumerate(rows) if page_counts[row["page"]] >= 2]
    validation_ids = {rows[i]["chunk_id"] for i in eligible[4::5]}
    train_rows = []
    valid_rows = []
    train_pages = set()
    for row in rows:
        if row["chunk_id"] in validation_ids:
            row["split"] = "validation"
            valid_rows.append(row)
        else:
            row["split"] = "train"
            train_rows.append(row)
            train_pages.add(row["page"])
    if train_pages != page_numbers:
        raise SystemExit("a page is missing from the training rows")
    return train_rows, valid_rows


def batches(rows: list[dict], seed: int | None) -> list[list[dict]]:
    order = list(rows)
    if seed is not None:
        random.Random(seed).shuffle(order)
    return [order[i : i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]


def pair_features(model: SentenceTransformer, rows: list[dict]) -> list[dict]:
    openings = model.preprocess([row["opening"] for row in rows])
    followings = model.preprocess([row["following"] for row in rows])
    device = model.device

    def tensors(features: dict) -> dict:
        return {key: value.to(device) for key, value in features.items() if torch.is_tensor(value)}

    return [tensors(openings), tensors(followings)]


def mean_loss(model, loss_fn, rows: list[dict], update: bool, optimizer, seed: int | None) -> float:
    model.train(update)
    total = 0.0
    seen = 0
    for batch in batches(rows, seed):
        features = pair_features(model, batch)
        labels = torch.zeros(len(batch), device=model.device)
        if update:
            optimizer.zero_grad()
            value = loss_fn(features, labels)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        else:
            with torch.no_grad():
                value = loss_fn(features, labels)
        total += float(value.detach()) * len(batch)
        seen += len(batch)
    return total / seen


def main() -> None:
    clean = find_clean()
    train_rows, valid_rows = load_rows(clean)
    print("clean file", clean.name)
    print("rows", EXPECTED_ROWS)
    print("pages", EXPECTED_PAGES)
    print("train rows", len(train_rows))
    print("validation rows", len(valid_rows))
    print("platform", platform.system(), platform.release())
    print("python", platform.python_version())
    import sentence_transformers

    print("sentence_transformers", sentence_transformers.__version__)
    print("torch", torch.__version__)
    print("model", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = 128
    transformer = model[0].auto_model.config
    trainable = sum(item.numel() for item in model.parameters() if item.requires_grad)
    total = sum(item.numel() for item in model.parameters())
    print("layers", transformer.num_hidden_layers)
    print("hidden size", transformer.hidden_size)
    print("trainable params", trainable)
    print("all params", total)
    print("loss MultipleNegativesRankingLoss")
    print("loss scale 20")
    print("learning rate", f"{LEARNING_RATE:.5f}")
    print("batch size", BATCH_SIZE)
    print("device", model.device.type)
    loss_fn = MultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    lines = []
    best_epoch = None
    best_valid = None
    for epoch in range(1, EPOCHS + 1):
        train_loss = mean_loss(
            model, loss_fn, train_rows, True, optimizer, SEED + epoch
        )
        valid_loss = mean_loss(model, loss_fn, valid_rows, False, optimizer, None)
        line = (
            f"epoch {epoch} train {train_loss:.6f} validation {valid_loss:.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        if best_valid is None or valid_loss < best_valid:
            best_valid = valid_loss
            best_epoch = epoch
            model.save(str(MODEL_DIR))
            print("saved", MODEL_DIR.name, flush=True)
    if best_epoch is None:
        raise SystemExit("no epoch was scored")
    print("stop epoch", best_epoch)
    print("stop validation", f"{best_valid:.6f}")
    reloaded = SentenceTransformer(str(MODEL_DIR))
    print("reloaded dimension", reloaded.get_embedding_dimension())
    header = [
        f"clean file {clean.name}",
        f"rows {EXPECTED_ROWS}",
        f"pages {EXPECTED_PAGES}",
        f"train rows {len(train_rows)}",
        f"validation rows {len(valid_rows)}",
        f"platform {platform.system()} {platform.release()}",
        f"python {platform.python_version()}",
        f"sentence_transformers {sentence_transformers.__version__}",
        f"torch {torch.__version__}",
        f"model {MODEL_NAME}",
        f"layers {transformer.num_hidden_layers}",
        f"hidden size {transformer.hidden_size}",
        f"trainable params {trainable}",
        f"all params {total}",
        "loss MultipleNegativesRankingLoss",
        "loss scale 20",
        f"learning rate {LEARNING_RATE:.5f}",
        f"batch size {BATCH_SIZE}",
        f"device {model.device.type}",
        *lines,
        f"stop epoch {best_epoch}",
        f"stop validation {best_valid:.6f}",
        f"reloaded dimension {reloaded.get_embedding_dimension()}",
    ]
    LOG_PATH.write_text("\n".join(header) + "\n", encoding="utf-8")
    rows_path = HERE / "rows.jsonl"
    with rows_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in train_rows + valid_rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")
    print("wrote", LOG_PATH.name)


if __name__ == "__main__":
    sys.exit(main())
