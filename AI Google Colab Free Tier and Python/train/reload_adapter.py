"""Reload one saved adapter in a fresh process and print a short continuation."""

import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "Status:"
LOG = HERE / "reload_log.txt"


def main():
    folder = HERE / "adapters" / "pass_05"
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
    if not folder.exists():
        raise SystemExit(f"missing {folder}")
    if not torch.cuda.is_available():
        raise SystemExit("cuda is not available")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        quantization_config=quant,
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
    model = PeftModel.from_pretrained(base, folder)
    model.eval()
    tokens = tokenizer(PROMPT, return_tensors="pt").to("cuda")
    prompt_len = int(tokens["input_ids"].shape[1])
    with torch.no_grad():
        produced = model.generate(
            **tokens,
            do_sample=False,
            max_new_tokens=16,
        )
    new_tokens = produced[0, prompt_len:]
    continuation = tokenizer.decode(new_tokens, skip_special_tokens=True)
    lines = [
        f"loaded {folder.name}",
        f"prompt tokens {prompt_len}",
        f"new tokens {int(new_tokens.shape[0])}",
        f"continuation {continuation}",
    ]
    text = "\n".join(lines) + "\n"
    LOG.write_text(text, encoding="utf-8")
    print(text, end="", flush=True)


if __name__ == "__main__":
    sys.exit(main())
