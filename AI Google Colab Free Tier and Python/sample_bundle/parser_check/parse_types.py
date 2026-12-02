"""Convert the four parser-check files. They are not part of the 16-note sample."""

import importlib.metadata
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore", message="Workbook contains no default style")

from docling.document_converter import DocumentConverter

HERE = Path(__file__).resolve().parent
FILES = (
    "crane-note.pdf",
    "gasket-note.docx",
    "parts-note.xlsx",
    "shift-note.pptx",
)


def main() -> int:
    missing = [name for name in FILES if not (HERE / name).is_file()]
    if missing:
        print("missing", " ".join(missing))
        return 1
    print("docling", importlib.metadata.version("docling"))
    print("python", sys.version.split()[0])
    converter = DocumentConverter()
    for name in FILES:
        result = converter.convert(str(HERE / name))
        text = result.document.export_to_markdown().replace("\r\n", "\n").strip()
        print()
        print(f"file {name}")
        print(f"chars {len(text)}")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
