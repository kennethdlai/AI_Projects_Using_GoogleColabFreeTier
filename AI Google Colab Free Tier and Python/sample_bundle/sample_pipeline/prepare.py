"""Extract the remaining sample types, clean text, and split documents."""

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

from collect import load_config, rel_to


class TagStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style", "title"):
            self.skip = True
        if tag in ("p", "h1", "div", "br", "li", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "title"):
            self.skip = False

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


def strip_html(raw: str) -> str:
    parser = TagStripper()
    parser.feed(raw)
    return parser.text()


def clean_text(raw: str, boilerplate: set[str]) -> tuple[str, list[str]]:
    notes: list[str] = []
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    joined, count = re.subn(r"-\n(?=[a-z])", "", text)
    if count:
        notes.append(f"joined {count} hyphenated line break(s)")
        text = joined
    kept: list[str] = []
    removed = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped in boilerplate:
            removed += 1
            continue
        kept.append(stripped)
    if removed:
        notes.append(f"removed {removed} boilerplate line(s)")
    collapsed: list[str] = []
    blank = False
    for line in kept:
        if not line:
            if blank:
                continue
            blank = True
            collapsed.append("")
        else:
            blank = False
            collapsed.append(line)
    cleaned = "\n".join(collapsed).strip()
    if cleaned:
        cleaned += "\n"
    return cleaned, notes


def tag_language(text: str, english: set[str], spanish: set[str]) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return "und"
    en_hits = sum(word in english for word in words) / len(words)
    es_hits = sum(word in spanish for word in words) / len(words)
    if en_hits >= 0.08 and en_hits >= es_hits:
        return "en"
    if es_hits >= 0.08 and es_hits > en_hits:
        return "es"
    return "und"


def shingles(text: str, size: int) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def jaccard(left: set[tuple[str, ...]], right: set[tuple[str, ...]]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def chunk_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    body = text
    length = len(body)
    if length == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(start + size, length)
        if end < length:
            cut = body.rfind("\n", start, end)
            if cut <= start:
                cut = body.rfind(" ", start, end)
            if cut > start + size // 2:
                end = cut
        if end <= start:
            end = min(start + size, length)
        spans.append((start, end))
        if end >= length:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return spans


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def extract_pending_html(root: Path, conn: sqlite3.Connection) -> list[str]:
    config = load_config(root / "collector_config.json")
    landing = root / config["landing_dir"]
    extracted = landing / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    rows = conn.execute(
        """
        SELECT id, sha256, source_name, stored_relpath
        FROM documents
        WHERE status = 'stored' AND file_type = 'html' AND extract_status = 'pending'
        ORDER BY source_name
        """
    ).fetchall()
    for row in rows:
        stored = root / row["stored_relpath"]
        raw = stored.read_text(encoding="utf-8", errors="replace")
        text = strip_html(raw)
        stem = Path(row["source_name"]).stem
        dest = extracted / f"{row['sha256'][:12]}_{stem}.txt"
        dest.write_text(text, encoding="utf-8", newline="\n")
        rel = rel_to(root, dest)
        conn.execute(
            """
            UPDATE documents
            SET extract_status = 'extracted', extract_relpath = ?
            WHERE id = ?
            """,
            (rel, row["id"]),
        )
        lines.append(f"html extracted  {row['source_name']}  {rel}")
    conn.commit()
    if not lines:
        lines.append("html extracted  none pending")
    return lines


def load_groups(root: Path, conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT sha256, source_name, file_type, status, extract_status, extract_relpath, reject_reason
        FROM documents
        ORDER BY source_name
        """
    ).fetchall()
    grouped: dict[str, dict] = {}
    for row in rows:
        if row["status"] != "stored" or row["extract_status"] != "extracted":
            continue
        bucket = grouped.setdefault(
            row["sha256"],
            {
                "document_id": row["sha256"],
                "sources": [],
                "file_type": row["file_type"],
                "extract_relpath": row["extract_relpath"],
            },
        )
        bucket["sources"].append(row["source_name"])
    groups = list(grouped.values())
    for group in groups:
        group["sources"] = sorted(group["sources"])
        raw = (root / group["extract_relpath"]).read_text(encoding="utf-8")
        group["raw_extract"] = raw
    return groups


def assign_splits(documents: list[dict]) -> None:
    clusters: dict[str, str] = {}

    def find(doc_id: str) -> str:
        while clusters[doc_id] != doc_id:
            clusters[doc_id] = clusters[clusters[doc_id]]
            doc_id = clusters[doc_id]
        return doc_id

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            clusters[right_root] = left_root
        else:
            clusters[left_root] = right_root

    for doc in documents:
        clusters[doc["document_id"]] = doc["document_id"]
    for doc in documents:
        for other in doc["near_ids"]:
            union(doc["document_id"], other)
    for doc in documents:
        doc["near_group"] = find(doc["document_id"])

    groups = sorted({doc["near_group"] for doc in documents})
    split_of = {}
    for index, group in enumerate(groups):
        slot = index % 4
        if slot == 3:
            split_of[group] = "test"
        elif slot == 2:
            split_of[group] = "validation"
        else:
            split_of[group] = "train"
    for doc in documents:
        doc["split"] = split_of[doc["near_group"]]


def build(root: Path) -> dict:
    prep = load_config(root / "prepare_config.json")
    boilerplate = set(prep["boilerplate_lines"])
    english = set(prep["english_words"])
    spanish = set(prep["spanish_words"])
    conn = connect(root / "manifest.sqlite")
    html_lines = extract_pending_html(root, conn)
    groups = load_groups(root, conn)
    conn.close()

    ready = root / "landing" / "ready"
    ready.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    dropped: list[dict] = []
    clean_notes: list[str] = []
    for group in groups:
        cleaned, notes = clean_text(group["raw_extract"], boilerplate)
        label = ", ".join(group["sources"])
        for note in notes:
            clean_notes.append(f"{note}  {label}")
        if not cleaned.strip():
            dropped.append(
                {
                    "document_id": group["document_id"],
                    "sources": group["sources"],
                    "reason": "empty_extract",
                }
            )
            continue
        rel = f"landing/ready/{group['document_id'][:12]}.txt"
        (root / rel).write_text(cleaned, encoding="utf-8", newline="\n")
        kept.append(
            {
                "document_id": group["document_id"],
                "sources": group["sources"],
                "file_type": group["file_type"],
                "language": tag_language(cleaned, english, spanish),
                "clean_relpath": rel,
                "text": cleaned,
                "near_ids": [],
                "near_score": 0.0,
            }
        )

    size = prep["shingle_size"]
    threshold = prep["near_jaccard"]
    bags = [(doc, shingles(doc["text"], size)) for doc in kept]
    near_lines: list[str] = []
    for i, (left, left_bag) in enumerate(bags):
        best = 0.0
        for right, right_bag in bags[i + 1 :]:
            score = jaccard(left_bag, right_bag)
            if score > best:
                best = score
            if score >= threshold:
                left["near_ids"].append(right["document_id"])
                right["near_ids"].append(left["document_id"])
                near_lines.append(
                    f"near duplicate  {score:.3f}  {left['sources'][0]}  {right['sources'][0]}"
                )
        left["near_score"] = max(left["near_score"], best)
    if not near_lines:
        near_lines.append("near duplicate  none")

    assign_splits(kept)

    out = root / "out"
    if out.exists():
        for old in out.iterdir():
            if old.is_file():
                old.unlink()
    out.mkdir(parents=True, exist_ok=True)

    chunk_rows: list[dict] = []
    for doc in kept:
        for start, end in chunk_spans(doc["text"], prep["chunk_chars"], prep["chunk_overlap"]):
            piece = doc["text"][start:end]
            chunk_rows.append(
                {
                    "chunk_id": f"{doc['document_id'][:12]}-{start}-{end}",
                    "document_id": doc["document_id"],
                    "split": doc["split"],
                    "language": doc["language"],
                    "sources": doc["sources"],
                    "start": start,
                    "end": end,
                    "text": piece,
                }
            )
    chunks_path = out / "chunks.jsonl"
    write_jsonl(chunks_path, chunk_rows)

    def example_row(doc: dict) -> dict:
        row = {
            "document_id": doc["document_id"],
            "sources": doc["sources"],
            "language": doc["language"],
            "messages": [
                {
                    "role": "user",
                    "content": "Repeat the shop document exactly.",
                },
                {"role": "assistant", "content": doc["text"].strip()},
            ],
        }
        keys = set(row)
        roles = [item["role"] for item in row["messages"]]
        if keys != {"document_id", "sources", "language", "messages"} or roles != [
            "user",
            "assistant",
        ]:
            raise SystemExit("example row shape drifted")
        return row

    train_rows = [example_row(doc) for doc in kept if doc["split"] == "train"]
    validation_rows = [example_row(doc) for doc in kept if doc["split"] == "validation"]
    test_rows = [example_row(doc) for doc in kept if doc["split"] == "test"]
    train_path = out / "train.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(out / "validation.jsonl", validation_rows)
    write_jsonl(out / "test.jsonl", test_rows)

    split_rows = []
    for doc in sorted(kept, key=lambda item: item["document_id"]):
        split_rows.append(
            {
                "document_id": doc["document_id"],
                "split": doc["split"],
                "language": doc["language"],
                "sources": doc["sources"],
                "near_group": doc["near_group"],
                "chars": len(doc["text"]),
                "clean_relpath": doc["clean_relpath"],
            }
        )
    for doc in dropped:
        split_rows.append(
            {
                "document_id": doc["document_id"],
                "split": None,
                "language": "und",
                "sources": doc["sources"],
                "near_group": None,
                "chars": 0,
                "clean_relpath": None,
                "dropped_reason": doc["reason"],
            }
        )
    splits_path = out / "splits.json"
    splits_path.write_text(
        json.dumps({"documents": split_rows}, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    report = {
        "html_lines": html_lines,
        "clean_notes": clean_notes,
        "near_lines": near_lines,
        "dropped": dropped,
        "documents": split_rows,
        "chunk_count": len(chunk_rows),
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "test_count": len(test_rows),
        "chunks_sha256": file_sha256(chunks_path),
        "train_sha256": file_sha256(train_path),
        "validation_sha256": file_sha256(out / "validation.jsonl"),
        "test_sha256": file_sha256(out / "test.jsonl"),
        "splits_sha256": file_sha256(splits_path),
        "checks": leakage_checks(kept, train_rows, threshold),
    }
    return report


def write_jsonl(path: Path, rows: list[dict]) -> None:
    lines = [json.dumps(row, ensure_ascii=True, sort_keys=True) for row in rows]
    text = "\n".join(lines)
    if text:
        text += "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def leakage_checks(documents: list[dict], train_rows: list[dict], threshold: float) -> list[str]:
    lines: list[str] = []
    by_id: dict[str, set[str]] = {}
    for doc in documents:
        by_id.setdefault(doc["document_id"], set()).add(doc["split"])
    bad_ids = [doc_id for doc_id, splits in by_id.items() if len(splits) > 1]
    if bad_ids:
        lines.append(f"check same document id in two splits: FAIL {len(bad_ids)}")
    else:
        lines.append("check same document id in two splits: PASS")

    max_score = 0.0
    max_pair = ""
    bags = [(doc, shingles(doc["text"], 5)) for doc in documents]
    for i, (left, left_bag) in enumerate(bags):
        for right, right_bag in bags[i + 1 :]:
            if left["split"] == right["split"]:
                continue
            score = jaccard(left_bag, right_bag)
            if score > max_score:
                max_score = score
                max_pair = f"{left['sources'][0]} {right['sources'][0]}"
    if max_score >= threshold:
        lines.append(
            f"check max jaccard across splits: FAIL {max_score:.3f} {max_pair}"
        )
    else:
        lines.append(f"check max jaccard across splits: PASS {max_score:.3f}")

    train_ids = {row["document_id"] for row in train_rows}
    held_out = {doc["document_id"] for doc in documents if doc["split"] != "train"}
    leaked = sorted(train_ids & held_out)
    blob = "\n".join(row["messages"][1]["content"] for row in train_rows)
    text_hit = []
    for doc in documents:
        if doc["split"] == "train":
            continue
        sample = doc["text"].strip()
        if len(sample) >= 40 and sample in blob:
            text_hit.append(doc["document_id"][:12])
    if leaked or text_hit:
        lines.append(
            f"check held-out document in train jsonl: FAIL ids={len(leaked)} text={len(text_hit)}"
        )
    else:
        lines.append("check held-out document in train jsonl: PASS")
    return lines


def print_report(report: dict) -> None:
    print("extract")
    for line in report["html_lines"]:
        print(line)
    print()
    print("clean")
    if report["clean_notes"]:
        for line in report["clean_notes"]:
            print(line)
    else:
        print("no clean edits")
    dropped = report["dropped"]
    print(f"dropped empty extracts {len(dropped)}")
    for doc in dropped:
        names = ", ".join(doc["sources"])
        print(f"  {doc['reason']}  {names}")
    print()
    print("near")
    for line in report["near_lines"]:
        print(line)
    print()
    print("split")
    counts = {"train": 0, "validation": 0, "test": 0}
    for doc in report["documents"]:
        if doc["split"] in counts:
            counts[doc["split"]] += 1
            names = ", ".join(doc["sources"])
            print(f"{doc['split']:<12}{doc['language']:<6}{doc['document_id'][:12]}  {names}")
    print(
        f"documents train {counts['train']}  validation {counts['validation']}  test {counts['test']}"
    )
    print(f"chunks {report['chunk_count']}")
    print(f"train jsonl rows {report['train_count']}")
    print(f"validation jsonl rows {report['validation_count']}")
    print(f"test jsonl rows {report['test_count']}")
    print(f"train.jsonl sha256 {report['train_sha256']}")
    print(f"validation.jsonl sha256 {report['validation_sha256']}")
    print(f"test.jsonl sha256 {report['test_sha256']}")
    print(f"chunks.jsonl sha256 {report['chunks_sha256']}")
    print(f"splits.json sha256 {report['splits_sha256']}")
    print()
    print("checks")
    for line in report["checks"]:
        print(line)


def self_test() -> None:
    train_doc = {
        "document_id": "a" * 64,
        "sources": ["train.txt"],
        "split": "train",
        "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa\n",
        "near_ids": [],
    }
    test_doc = {
        "document_id": "b" * 64,
        "sources": ["test.txt"],
        "split": "test",
        "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa\n",
        "near_ids": [],
    }
    same = {
        "document_id": "c" * 64,
        "sources": ["same.txt"],
        "split": "train",
        "text": "unrelated words about crates on the south dock today\n",
        "near_ids": [],
    }
    same_again = dict(same)
    same_again["split"] = "test"
    overlap_lines = leakage_checks(
        [train_doc, test_doc],
        [{"document_id": train_doc["document_id"], "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": train_doc["text"].strip()}]}],
        0.5,
    )
    id_lines = leakage_checks([same, same_again], [], 0.5)
    leaked_row = {
        "document_id": test_doc["document_id"],
        "messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": test_doc["text"].strip()},
        ],
    }
    leak_lines = leakage_checks([train_doc, test_doc], [leaked_row], 0.5)
    print("self-test high overlap across splits:", "FAIL" if any("FAIL" in line and "jaccard" in line for line in overlap_lines) else "PASS")
    print("self-test same document id in two splits:", "FAIL" if any("FAIL" in line and "document id" in line for line in id_lines) else "PASS")
    print("self-test held-out document in train jsonl:", "FAIL" if any("FAIL" in line and "held-out" in line for line in leak_lines) else "PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean extracts and write the split files.")
    parser.add_argument("--check", action="store_true", help="Rebuild outputs and print checks.")
    parser.add_argument("--self-test", action="store_true", help="Show the checks failing on purpose.")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    root = Path(__file__).resolve().parent
    report = build(root)
    print_report(report)
    if args.check:
        failed = [line for line in report["checks"] if "FAIL" in line]
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
