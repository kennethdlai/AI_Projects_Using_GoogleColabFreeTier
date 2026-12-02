"""Write every value in text_model/model.safetensors to safetensors_full.txt.

Each tensor starts with its name, shape, and count. The following lines are all
of its values. A 1-D tensor is one line. A 2-D tensor is one row per line.
"""

import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "safetensors_full.txt"
CANDIDATES = [
    HERE / "text_model" / "model.safetensors",
    Path("/content/text_model/model.safetensors"),
]


def find_weights() -> Path:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.is_file():
            return path
        raise SystemExit("Pass the path to model.safetensors.")
    for path in CANDIDATES:
        if path.is_file():
            return path
    raise SystemExit("Place model.safetensors in text_model next to read_safetensors.py.")


def main() -> None:
    path = find_weights()
    tensors = 0
    weights = 0
    with safe_open(path, framework="numpy") as handle, OUT_PATH.open(
        "w", encoding="utf-8", newline="\n"
    ) as dest:
        dest.write(f"file {path.name}\n")
        for name in handle.keys():
            tensor = np.asarray(handle.get_tensor(name))
            shape = [int(dim) for dim in tensor.shape]
            count = int(tensor.size)
            dest.write(f"{name} {shape} {count}\n")
            rows = tensor.reshape(1, -1) if tensor.ndim <= 1 else tensor.reshape(tensor.shape[0], -1)
            np.savetxt(dest, rows, fmt="%.8g")
            tensors += 1
            weights += count
        dest.write(f"tensors {tensors}\n")
        dest.write(f"weights {weights}\n")
    print("wrote", OUT_PATH.name)
    print("bytes", OUT_PATH.stat().st_size)
    print("tensors", tensors)
    print("weights", weights)


if __name__ == "__main__":
    sys.exit(main())
