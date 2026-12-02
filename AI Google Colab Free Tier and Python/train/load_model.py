"""Load one small instruct model and print its shared layer size.

This script does not update weights.
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = Path(__file__).resolve().parent / "model_record.json"


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("cuda is not available")
    config = AutoConfig.from_pretrained(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
    )
    model.to("cuda")
    model.eval()
    record = {
        "capability": ".".join(str(part) for part in torch.cuda.get_device_capability(0)),
        "gpu": torch.cuda.get_device_name(0),
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "model_id": MODEL_ID,
        "num_attention_heads": int(config.num_attention_heads),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_key_value_heads": int(config.num_key_value_heads),
        "revision": config._commit_hash,
        "torch": torch.__version__,
        "torch_dtype": "float16",
        "vocab_size": int(config.vocab_size),
    }
    OUT.write_text(
        json.dumps(record, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("model", record["model_id"])
    print("revision", record["revision"])
    print("layers", record["num_hidden_layers"])
    print("hidden size", record["hidden_size"])
    print("intermediate size", record["intermediate_size"])
    print("attention heads", record["num_attention_heads"])
    print("key value heads", record["num_key_value_heads"])
    print("vocab size", record["vocab_size"])
    print("dtype", record["torch_dtype"])
    print("gpu", record["gpu"])
    print("tokenizer", tokenizer.__class__.__name__)
    print("weights loaded")
    del model


if __name__ == "__main__":
    sys.exit(main())
