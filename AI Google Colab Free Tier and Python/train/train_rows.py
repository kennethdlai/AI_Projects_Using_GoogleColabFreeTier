"""Update the shared text-model weights from the training rows only.

The validation rows are scored after each pass. They are not used
for the weight update. This script does not choose a stop pass.
"""

import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parent
ROWS = HERE / "rows.jsonl"
ADAPTERS = HERE / "adapters"
LOG_TXT = HERE / "train_log.txt"
LOG_JSON = HERE / "train_log.json"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PASSES = 5
BATCH_SIZE = 2
MAX_LENGTH = 512
LEARNING_RATE = 0.0002
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
GRAD_CLIP = 1.0
SEED = 1
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_rows():
    rows = [json.loads(line) for line in ROWS.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [row for row in rows if row["split"] == "train"]
    valid_rows = [row for row in rows if row["split"] == "validation"]
    if len(rows) != 627 or len(train_rows) != 504 or len(valid_rows) != 123:
        raise SystemExit(
            f"row count {len(rows)} train {len(train_rows)} validation {len(valid_rows)}"
        )
    train_ids = {row["chunk_id"] for row in train_rows}
    valid_ids = {row["chunk_id"] for row in valid_rows}
    if train_ids & valid_ids:
        raise SystemExit("a row is in both splits")
    if len({row["page"] for row in train_rows}) != 148:
        raise SystemExit("a page is missing from the training rows")
    return train_rows, valid_rows


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        quantization_config=quant,
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=TARGET_MODULES,
        ),
    )
    model.config.use_cache = False
    return model, tokenizer


def encode_row(row, tokenizer):
    prompt_ids = tokenizer(row["input"], add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]
    labels = [-100] * len(prompt_ids) + target_ids + [tokenizer.eos_token_id]
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    if not any(label != -100 for label in labels):
        raise SystemExit(f"no target tokens on {row['chunk_id']}")
    return input_ids, labels


def collate(pairs, pad_id):
    width = max(len(ids) for ids, _labels in pairs)
    input_rows = []
    label_rows = []
    mask_rows = []
    for ids, labels in pairs:
        pad_n = width - len(ids)
        input_rows.append(ids + [pad_id] * pad_n)
        label_rows.append(labels + [-100] * pad_n)
        mask_rows.append([1] * len(ids) + [0] * pad_n)
    device = "cuda"
    return {
        "attention_mask": torch.tensor(mask_rows, dtype=torch.long, device=device),
        "input_ids": torch.tensor(input_rows, dtype=torch.long, device=device),
        "labels": torch.tensor(label_rows, dtype=torch.long, device=device),
    }


def token_totals(model, batch):
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    shift_logits = outputs.logits[:, :-1, :].float()
    shift_labels = batch["labels"][:, 1:]
    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    tokens = (shift_labels != -100).sum()
    return loss_sum, tokens


def score(model, encoded, pad_id):
    model.eval()
    loss_sum = torch.zeros((), device="cuda")
    tokens = torch.zeros((), device="cuda")
    with torch.no_grad():
        for start in range(0, len(encoded), BATCH_SIZE):
            batch = collate(encoded[start : start + BATCH_SIZE], pad_id)
            batch_loss, batch_tokens = token_totals(model, batch)
            loss_sum = loss_sum + batch_loss
            tokens = tokens + batch_tokens
    if int(tokens.item()) == 0:
        raise SystemExit("score saw no target tokens")
    return round((loss_sum / tokens).item(), 6)


def batches(encoded, order, pad_id):
    for start in range(0, len(order), BATCH_SIZE):
        picked = [encoded[index] for index in order[start : start + BATCH_SIZE]]
        yield collate(picked, pad_id)


class Logger:
    def __init__(self, path):
        self.path = path
        self.lines = []

    def line(self, text):
        print(text, flush=True)
        self.lines.append(text)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("cuda is not available")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    train_rows, valid_rows = load_rows()
    model, tokenizer = load_model()
    train_encoded = [encode_row(row, tokenizer) for row in train_rows]
    valid_encoded = [encode_row(row, tokenizer) for row in valid_rows]
    longest = max(len(ids) for ids, _labels in train_encoded + valid_encoded)
    if longest > MAX_LENGTH:
        raise SystemExit(f"a row is longer than {MAX_LENGTH}")
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    logger = Logger(LOG_TXT)
    logger.line(f"model {MODEL_ID}")
    logger.line(f"revision {REVISION}")
    logger.line(f"layers {model.config.num_hidden_layers}")
    logger.line(f"hidden size {model.config.hidden_size}")
    logger.line(f"intermediate size {model.config.intermediate_size}")
    logger.line("quantization 4bit-nf4")
    logger.line("double quant True")
    logger.line("compute dtype float16")
    logger.line(f"lora r {LORA_R}")
    logger.line(f"lora alpha {LORA_ALPHA}")
    logger.line(f"lora dropout {LORA_DROPOUT}")
    logger.line(f"learning rate {LEARNING_RATE}")
    logger.line(f"grad clip {GRAD_CLIP}")
    logger.line(f"batch size {BATCH_SIZE}")
    logger.line(f"seed {SEED}")
    logger.line(f"passes {PASSES}")
    logger.line(f"train rows {len(train_encoded)}")
    logger.line(f"validation rows {len(valid_encoded)}")
    logger.line(f"longest tokens {longest}")
    logger.line(f"trainable params {trainable}")
    logger.line(f"all params {total}")
    logger.line("update uses validation rows False")
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=LEARNING_RATE,
    )
    pad_id = tokenizer.pad_token_id
    passes = []
    steps_total = 0
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    for number in range(1, PASSES + 1):
        order = list(range(len(train_encoded)))
        random.shuffle(order)
        model.train()
        steps_this_pass = 0
        for batch in batches(train_encoded, order, pad_id):
            optimizer.zero_grad(set_to_none=True)
            loss_sum, tokens = token_totals(model, batch)
            loss = loss_sum / tokens
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (param for param in model.parameters() if param.requires_grad),
                GRAD_CLIP,
            )
            optimizer.step()
            steps_this_pass += 1
            steps_total += 1
        train_error = score(model, train_encoded, pad_id)
        valid_error = score(model, valid_encoded, pad_id)
        saved = ADAPTERS / f"pass_{number:02d}"
        model.save_pretrained(saved)
        logger.line(f"pass {number}")
        logger.line(f"steps this pass {steps_this_pass}")
        logger.line(f"steps total {steps_total}")
        logger.line(f"train error {train_error:.6f}")
        logger.line(f"validation error {valid_error:.6f}")
        logger.line(f"saved {saved.name}")
        passes.append(
            {
                "pass": number,
                "saved": saved.name,
                "steps_this_pass": steps_this_pass,
                "steps_total": steps_total,
                "train_error": train_error,
                "validation_error": valid_error,
            }
        )
        LOG_JSON.write_text(
            json.dumps(
                {
                    "all_params": total,
                    "batch_size": BATCH_SIZE,
                    "compute_dtype": "float16",
                    "double_quant": True,
                    "error": "mean token cross-entropy",
                    "grad_clip": GRAD_CLIP,
                    "hidden_size": model.config.hidden_size,
                    "intermediate_size": model.config.intermediate_size,
                    "layers": model.config.num_hidden_layers,
                    "learning_rate": LEARNING_RATE,
                    "lora_alpha": LORA_ALPHA,
                    "lora_dropout": LORA_DROPOUT,
                    "lora_r": LORA_R,
                    "longest_tokens": longest,
                    "model_id": MODEL_ID,
                    "passes": passes,
                    "passes_planned": PASSES,
                    "quantization": "4bit-nf4",
                    "revision": REVISION,
                    "seed": SEED,
                    "target_modules": TARGET_MODULES,
                    "train_rows": len(train_encoded),
                    "trainable_params": trainable,
                    "update_uses_validation_rows": False,
                    "validation_rows": len(valid_encoded),
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    logger.line("weight update finished")
    logger.line("stop pass not chosen")


if __name__ == "__main__":
    sys.exit(main())
