"""Hash, type, and file each source file into the landing zone."""

import argparse
import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def file_type(path: Path, aliases: dict) -> str:
    suffix = path.suffix.lower().lstrip(".")
    if not suffix:
        return "unknown"
    suffix = aliases.get(suffix, suffix)
    return suffix


def safe_name(name: str) -> str:
    cleaned = []
    for char in name:
        if char.isascii() and (char.isalnum() or char in "._-"):
            cleaned.append(char)
        else:
            cleaned.append("_")
    out = "".join(cleaned).strip("._")
    return out or "file"


def unique_dest(folder: Path, sha256: str, source_name: str) -> Path:
    base = f"{sha256[:12]}_{safe_name(source_name)}"
    candidate = folder / base
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    number = 2
    while True:
        alt = folder / f"{stem}-{number}{suffix}"
        if not alt.exists():
            return alt
        number += 1


def rel_to(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def seed_incoming(source: Path, incoming: Path) -> int:
    if not source.is_dir():
        raise SystemExit(f"seed folder not found: {source}")
    count = 0
    for path in sorted(item for item in source.iterdir() if item.is_file()):
        shutil.copy2(path, incoming / path.name)
        count += 1
    return count


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY,
            sha256 TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            source_name TEXT NOT NULL,
            source_relpath TEXT NOT NULL,
            stored_relpath TEXT NOT NULL,
            file_type TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('stored', 'rejected')),
            reject_reason TEXT,
            extract_status TEXT NOT NULL CHECK (
                extract_status IN ('extracted', 'pending', 'skipped')
            ),
            extract_relpath TEXT,
            collected_at TEXT NOT NULL
        )
        """
    )
    return conn


def write_text_extract(stored_path: Path, extract_path: Path) -> None:
    raw = stored_path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    extract_path.write_text(text, encoding="utf-8", newline="\n")


def collect(root: Path, config: dict) -> list[dict]:
    landing = root / config["landing_dir"]
    folders = {
        name: landing / name
        for name in ("incoming", "stored", "extracted", "rejected", "ready")
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    store_types = set(config["store_types"])
    text_types = set(config["text_types"])
    aliases = config["type_aliases"]
    rows = []
    incoming_files = sorted(
        path for path in folders["incoming"].rglob("*") if path.is_file()
    )

    conn = connect(root / config["manifest"])
    try:
        for source in incoming_files:
            sha256, size = sha256_file(source)
            kind = file_type(source, aliases)
            seen_as = source.relative_to(folders["incoming"]).as_posix()
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            if size == 0:
                status = "rejected"
                reason = "empty"
                dest_dir = folders["rejected"]
            elif kind not in store_types and kind not in aliases.values():
                status = "rejected"
                reason = "unsupported_type"
                dest_dir = folders["rejected"]
            else:
                status = "stored"
                reason = ""
                dest_dir = folders["stored"]

            dest = unique_dest(dest_dir, sha256, source.name)
            shutil.move(str(source), dest)

            extract_status = "skipped"
            extract_relpath = None
            if status == "stored" and kind in text_types:
                extract_path = unique_dest(folders["extracted"], sha256, f"{source.stem}.txt")
                write_text_extract(dest, extract_path)
                extract_status = "extracted"
                extract_relpath = rel_to(root, extract_path)
            elif status == "stored":
                extract_status = "pending"

            stored_relpath = rel_to(root, dest)
            conn.execute(
                """
                INSERT INTO documents (
                    sha256, byte_size, source_name, source_relpath, stored_relpath,
                    file_type, status, reject_reason, extract_status, extract_relpath,
                    collected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sha256,
                    size,
                    source.name,
                    seen_as,
                    stored_relpath,
                    kind,
                    status,
                    reason or None,
                    extract_status,
                    extract_relpath,
                    now,
                ),
            )
            conn.commit()
            rows.append(
                {
                    "status": status,
                    "file_type": kind,
                    "byte_size": size,
                    "extract_status": extract_status,
                    "sha256": sha256,
                    "source_name": source.name,
                    "reject_reason": reason,
                }
            )
    finally:
        conn.close()

    return rows


def print_report(seed_count: int | None, rows: list[dict]) -> None:
    if seed_count is not None:
        print(f"seeded {seed_count} file(s)")
    stored = sum(1 for row in rows if row["status"] == "stored")
    rejected = sum(1 for row in rows if row["status"] == "rejected")
    extracted = sum(1 for row in rows if row["extract_status"] == "extracted")
    print(f"stored {stored}")
    print(f"rejected {rejected}")
    print(f"extracted {extracted}")
    print()
    header = (
        f"{'status':<10}{'type':<10}{'bytes':<8}{'extract':<12}"
        f"{'sha256_12':<14}{'name':<18}reason"
    )
    print(header)
    for row in sorted(rows, key=lambda item: item["source_name"]):
        print(
            f"{row['status']:<10}{row['file_type']:<10}{row['byte_size']:<8}"
            f"{row['extract_status']:<12}{row['sha256'][:12]:<14}"
            f"{row['source_name']:<18}{row['reject_reason']}"
        )

    groups: dict[str, list[str]] = {}
    for row in rows:
        groups.setdefault(row["sha256"], []).append(row["source_name"])
    shared = [(sha, names) for sha, names in groups.items() if len(names) > 1]
    if shared:
        print()
        print("same hash, kept as separate rows:")
        for sha, names in shared:
            listed = ", ".join(sorted(names))
            print(f"  {sha}  {listed}")


def reset_landing(root: Path, config: dict) -> None:
    landing = root / config["landing_dir"]
    if landing.exists():
        shutil.rmtree(landing)
    manifest = root / config["manifest"]
    if manifest.exists():
        manifest.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect files into the landing zone.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete landing/ and the manifest before collecting. Does not touch sample_corpus.",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        help="Copy files from this folder into landing/incoming, then collect.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    config = load_config(root / "collector_config.json")
    if args.reset:
        reset_landing(root, config)
    incoming = root / config["landing_dir"] / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)

    seed_count = None
    if args.seed is not None:
        seed_count = seed_incoming(args.seed.resolve(), incoming)

    rows = collect(root, config)
    print_report(seed_count, rows)


if __name__ == "__main__":
    main()
