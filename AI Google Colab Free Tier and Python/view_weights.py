"""Print the saved weights in text_model/model.safetensors.

Each line is one tensor: the name, the shape, the count, and the first four values.
The last lines are the weight count for the embeddings, each of the six encoder
layers, the pooler, and the classifier.
"""

import sys
from pathlib import Path

from safetensors import safe_open

HERE = Path(__file__).resolve().parent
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
    raise SystemExit("Place model.safetensors in text_model next to view_weights.py.")


def group_name(name: str) -> str:
    if name.startswith("bert.encoder.layer."):
        return "encoder layer " + name.split(".")[3]
    if name.startswith("bert.embeddings."):
        return "embeddings"
    if name.startswith("bert.pooler."):
        return "pooler"
    if name.startswith("classifier."):
        return "classifier"
    return name


def main() -> None:
    path = find_weights()
    groups = {}
    order = []
    tensors = 0
    weights = 0
    print("file", path.name)
    with safe_open(path, framework="numpy") as handle:
        for name in handle.keys():
            tensor = handle.get_tensor(name)
            shape = [int(dim) for dim in tensor.shape]
            count = int(tensor.size)
            first = [round(float(value), 6) for value in tensor.reshape(-1)[:4]]
            print(name, shape, count, "first", first)
            key = group_name(name)
            if key not in groups:
                order.append(key)
                groups[key] = 0
            groups[key] += count
            tensors += 1
            weights += count
    print("tensors", tensors)
    print("weights", weights)
    for key in order:
        print(key, groups[key])


if __name__ == "__main__":
    sys.exit(main())
