"""Rebuild training rows from every cleaned page. No weight update."""

import json
import sys
from collections import Counter
from pathlib import Path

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
OUT = HERE / "rows.jsonl"
SUMMARY = HERE / "split.json"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
EXPECTED_ROWS = 627
EXPECTED_PAGES = 148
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


def shift_pair(text: str) -> tuple[str, str]:
    cut = max(1, len(text) // 2)
    window = text[cut : cut + 40]
    space = window.find(" ")
    if space >= 0:
        cut += space + 1
    if cut >= len(text):
        cut = len(text) // 2
    prompt = text[:cut].rstrip()
    target = text[cut:].lstrip()
    if not prompt or not target:
        raise SystemExit("a chunk could not be split into two different strings")
    return prompt, target


def main() -> None:
    if not CLEAN.exists():
        raise SystemExit(f"missing {CLEAN}")
    pages = []
    with CLEAN.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pages.append(json.loads(line))
    rows = []
    for page in pages:
        for start, end, piece in chunks_for(page["text"]):
            prompt, target = shift_pair(piece)
            rows.append(
                {
                    "chunk_id": f"p{page['page']:03d}-{start}-{end}",
                    "document_id": page["document_id"],
                    "end": end,
                    "input": prompt,
                    "output": target,
                    "page": page["page"],
                    "start": start,
                }
            )
    page_counts = Counter(row["page"] for row in rows)
    page_numbers = set(page_counts)
    if len(rows) != EXPECTED_ROWS or len(page_numbers) != EXPECTED_PAGES:
        raise SystemExit(f"rebuild count {len(rows)} rows, {len(page_numbers)} pages")
    if not REQUIRED_PAGES <= page_numbers:
        raise SystemExit(f"missing required pages {sorted(REQUIRED_PAGES - page_numbers)}")

    eligible = [i for i, row in enumerate(rows) if page_counts[row["page"]] >= 2]
    validation_ids = {rows[i]["chunk_id"] for i in eligible[4::5]}
    train_pages = set()
    for row in rows:
        row["split"] = "validation" if row["chunk_id"] in validation_ids else "train"
        if row["split"] == "train":
            train_pages.add(row["page"])
    if train_pages != page_numbers:
        missing = sorted(page_numbers - train_pages)
        raise SystemExit(f"pages missing from the training rows: {missing}")
    for row in rows:
        if row["input"] == row["output"]:
            raise SystemExit(f"input matches output on {row['chunk_id']}")

    with OUT.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")
    summary = {
        "chunk_overlap": CHUNK_OVERLAP,
        "chunk_size": CHUNK_SIZE,
        "document_id": rows[0]["document_id"],
        "pages": EXPECTED_PAGES,
        "required_pages_present": sorted(REQUIRED_PAGES),
        "rows": EXPECTED_ROWS,
        "train_rows": sum(1 for row in rows if row["split"] == "train"),
        "validation_rows": len(validation_ids),
    }
    SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("rows", summary["rows"])
    print("pages", summary["pages"])
    print("train rows", summary["train_rows"])
    print("validation rows", summary["validation_rows"])
    print("required pages present", summary["required_pages_present"])
    print("input differs from output", sum(1 for row in rows if row["input"] != row["output"]))
    for page in (10, 15, 18, 20):
        train_n = sum(1 for row in rows if row["page"] == page and row["split"] == "train")
        valid_n = sum(1 for row in rows if row["page"] == page and row["split"] == "validation")
        print(f"page {page} train {train_n} validation {valid_n}")
    print("every page is in the training rows")


if __name__ == "__main__":
    sys.exit(main())
