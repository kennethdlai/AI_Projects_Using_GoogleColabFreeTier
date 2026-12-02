"""Ingest four made-up files and embed the stored copies with EmbeddingGemma 2."""

import hashlib
import importlib.metadata
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

HERE = Path(__file__).resolve().parent
FILES = HERE / "files"
PIPELINE = HERE.parent / "sample_pipeline"
COLLECTION = "shop_media"
QUERY = "South dock is open for inbound crates."
MODALITY = {"txt": "text", "png": "image", "wav": "audio", "mp4": "video"}
ORDER = {"text": 0, "image": 1, "audio": 2, "video": 3}
EXPECTED = ("text", "image", "audio", "video")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def collect_demo(root: Path) -> list[dict]:
    sys.path.insert(0, str(PIPELINE))
    from collect import collect, load_config, print_report

    config = load_config(PIPELINE / "collector_config.json")
    incoming = root / config["landing_dir"] / "incoming"
    incoming.mkdir(parents=True)
    names = []
    for name in sorted(FILES.iterdir()):
        if name.is_file():
            (incoming / name.name).write_bytes(name.read_bytes())
            names.append(name.name)
    rows = collect(root, config)
    print_report(len(names), rows)
    stored = [row for row in rows if row["status"] == "stored"]
    if len(stored) != 4:
        raise SystemExit("media collect did not store 4 files")
    kinds = {MODALITY.get(row["file_type"]) for row in stored}
    if kinds != set(EXPECTED):
        raise SystemExit(f"media collect modalities drifted: {sorted(kinds)}")
    return stored


def video_frames(path: Path) -> list:
    import imageio.v2 as imageio
    from PIL import Image

    reader = imageio.get_reader(path)
    frames = [Image.fromarray(frame) for frame in reader]
    reader.close()
    if not frames:
        raise SystemExit(f"no frames in {path.name}")
    return frames


def payload(path: Path, modality: str) -> dict:
    if modality == "text":
        return {"text": path.read_text(encoding="utf-8").strip()}
    if modality == "image":
        return {"image": str(path)}
    if modality == "audio":
        return {"audio": str(path)}
    if modality == "video":
        return {"video": video_frames(path)}
    raise SystemExit(f"unknown modality {modality}")


def check(label: str, ok: bool, failures: list[str]) -> None:
    print(f"check {label}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append(label)


def main() -> None:
    print("sentence-transformers", importlib.metadata.version("sentence-transformers"))
    print("pymilvus", importlib.metadata.version("pymilvus"))
    print("milvus-lite", importlib.metadata.version("milvus-lite"))
    print("python", sys.version.split()[0])
    print()

    import torch
    from pymilvus import MilvusClient
    from sentence_transformers import SentenceTransformer

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stored = collect_demo(root)
        print()
        model = SentenceTransformer(
            "google/embeddinggemma-2",
            model_kwargs={"dtype": torch.float32},
        )
        documents = []
        for row in sorted(stored, key=lambda item: ORDER[MODALITY[item["file_type"]]]):
            modality = MODALITY[row["file_type"]]
            path = root / row["stored_relpath"]
            digest = sha256_file(path)
            if digest != row["sha256"]:
                raise SystemExit(f"{row['source_name']} hash does not match the manifest")
            encoded = model.encode([payload(path, modality)], convert_to_numpy=True)
            vector = encoded[0]
            if vector.shape != (768,):
                raise SystemExit(f"{row['source_name']} dim {vector.shape}")
            documents.append((row, modality, vector))
            print(
                f"embedded {modality:<6} {row['source_name']} {digest[:12]} dim {vector.shape[0]}"
            )

        query = model.encode_query([QUERY], convert_to_numpy=True)[0]
        if query.shape != (768,):
            raise SystemExit(f"query dim {query.shape}")
        print("embedded query dim", query.shape[0])

        store = HERE / "milvus_media.db"
        if store.exists():
            if store.is_dir():
                import shutil

                shutil.rmtree(store)
            else:
                store.unlink()
        client = MilvusClient(str(store))
        client.create_collection(
            collection_name=COLLECTION,
            dimension=768,
            primary_field_name="sha256",
            id_type="string",
            max_length=64,
            metric_type="COSINE",
            auto_id=False,
        )
        client.insert(
            collection_name=COLLECTION,
            data=[
                {
                    "sha256": row["sha256"],
                    "vector": vector.tolist(),
                    "source": row["source_name"],
                    "modality": modality,
                }
                for row, modality, vector in documents
            ],
        )
        hits = client.search(
            collection_name=COLLECTION,
            data=[query.tolist()],
            limit=4,
            output_fields=["source", "modality", "sha256"],
        )[0]
        points = client.get_collection_stats(COLLECTION)["row_count"]
        print()
        print("query", QUERY)
        print(f"points {points}")
        returned = []
        for rank, hit in enumerate(hits, start=1):
            entity = hit["entity"]
            returned.append(entity)
            print(
                f"hit {rank} {hit['distance']:.6f} {entity['modality']} "
                f"{entity['source']} {entity['sha256'][:12]}"
            )
        known = {row["sha256"] for row, _modality, _vector in documents}
        top = returned[0] if returned else {}
        modalities = {entity["modality"] for entity in returned}
        failures: list[str] = []
        check("media records 4", points == 4 and len(returned) == 4, failures)
        check(
            "media modalities text image audio video",
            modalities == set(EXPECTED),
            failures,
        )
        check(
            "media top hit dock-note.txt",
            top.get("source") == "dock-note.txt" and top.get("modality") == "text",
            failures,
        )
        check(
            "media ids match the manifest",
            {entity["sha256"] for entity in returned} == known,
            failures,
        )
        client.close()
    if failures:
        raise SystemExit("media checks failed")


if __name__ == "__main__":
    main()
