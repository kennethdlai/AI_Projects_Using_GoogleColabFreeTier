"""One local page. Search all 627 chunks, then answer with the stop-pass adapter."""

import json
import os
import socket
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parent
CHUNKS = HERE / "chunks.jsonl"
TURNS = HERE / "turns.jsonl"
ADAPTER = HERE.parent / "train" / "adapters" / "pass_02"


def search_python() -> Path:
    override = os.environ.get("SEARCH_PYTHON")
    if override and Path(override).is_file():
        return Path(override)
    local = HERE.parent / "search_venv" / "Scripts" / "python.exe"
    if local.is_file():
        return local
    raise SystemExit("Create search_venv in the phase2 folder before starting the page.")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
HOST = "127.0.0.1"
PORT = 8877

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>MCUXIDECTUG Rev. 9</title>
<style>
html { color-scheme: light; }
body { font-family: Calibri, sans-serif; margin: 0; background: #ffffff; color: #1a1a1a; }
header { background: #1f4e79; color: #ffffff; padding: 28px 40px 22px; }
header h1 { margin: 0; font-size: 28px; font-weight: 600; }
header p { margin: 8px 0 0; font-size: 16px; }
main { max-width: 860px; margin: 0 auto; padding: 28px 40px 48px; }
label { display: block; font-size: 18px; font-weight: 700; margin-bottom: 8px; }
textarea { width: 100%; height: 110px; box-sizing: border-box; font: 16px Calibri, sans-serif; background: #ffffff; color: #1a1a1a; border: 1px solid #8aa0b8; padding: 10px; }
button { margin-top: 14px; font: 16px Calibri, sans-serif; background: #1f4e79; color: #ffffff; border: 0; padding: 8px 18px; }
button:disabled { background: #8aa0b8; }
#status { margin-top: 22px; color: #3d4c5c; }
#result { margin-top: 8px; }
#result h2 { font-size: 20px; margin: 22px 0 8px; }
.answer { font-size: 17px; line-height: 1.45; margin: 0; white-space: pre-wrap; }
.source { border: 1px solid #d5dbe3; border-left: 4px solid #1f4e79; background: #f7f9fb; padding: 12px 16px; margin: 12px 0; }
.page { font-weight: 700; margin: 0; }
.chunk { font-family: Consolas, monospace; font-size: 13px; color: #3d4c5c; margin: 4px 0 8px; }
.excerpt { margin: 0; white-space: pre-wrap; line-height: 1.4; }
</style>
</head>
<body>
<header>
<h1>MCUXpresso Config Tools User's Guide</h1>
<p>Rev. 9. This page searches all 627 chunks, then writes the answer from the pages that come back.</p>
</header>
<main>
<form id="ask">
<label for="question">Question</label>
<textarea id="question" name="question" required></textarea>
<button type="submit">Submit</button>
</form>
<p id="status"></p>
<div id="result"></div>
</main>
<script>
function addText(parent, tag, text, className) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  parent.appendChild(node);
  return node;
}

function showResult(data) {
  const result = document.getElementById("result");
  result.replaceChildren();
  addText(result, "h2", "Answer");
  addText(result, "p", data.answer, "answer");
  addText(result, "h2", "Pages used");
  data.sources.forEach(function (source) {
    const card = document.createElement("article");
    card.className = "source";
    addText(card, "p", "Page " + source.page, "page");
    addText(card, "p", source.chunk_id, "chunk");
    addText(card, "p", source.text, "excerpt");
    result.appendChild(card);
  });
}

document.getElementById("ask").addEventListener("submit", async function (event) {
  event.preventDefault();
  const button = event.target.querySelector("button");
  const question = event.target.question.value;
  button.disabled = true;
  document.getElementById("status").textContent = "Searching the guide...";
  document.getElementById("result").replaceChildren();
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: question})
    });
    const data = await response.json();
    if (!response.ok) {
      document.getElementById("status").textContent = "The question did not complete.";
      return;
    }
    document.getElementById("status").textContent = "";
    showResult(data);
  } catch (error) {
    document.getElementById("status").textContent = "The question did not complete.";
  } finally {
    button.disabled = false;
  }
});
</script>
</body>
</html>
"""


def load_chunks():
    rows = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["chunk_id"]: row for row in rows}


def load_answer_model():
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
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    return model, tokenizer


def start_search():
    env = os.environ.copy()
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["TQDM_DISABLE"] = "1"
    env["TRANSFORMERS_VERBOSITY"] = "error"
    process = subprocess.Popen(
        [str(search_python()), "-u", str(HERE / "search_daemon.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
        env=env,
    )
    ready = ""
    for _ in range(30):
        line = process.stdout.readline()
        if not line:
            break
        ready = line.strip()
        if ready == "ready":
            return process
    raise SystemExit(f"search daemon failed: {ready}")


class App:
    def __init__(self):
        self.chunks = load_chunks()
        self.model, self.tokenizer = load_answer_model()
        self.search = start_search()

    def hits_for(self, question: str):
        self.search.stdin.write(json.dumps({"question": question}, ensure_ascii=True) + "\n")
        self.search.stdin.flush()
        return json.loads(self.search.stdout.readline())["hits"]

    def answer(self, question: str, hits):
        excerpts = []
        for hit in hits:
            row = self.chunks[hit["chunk_id"]]
            excerpts.append(f"Page {row['page']}: {row['text']}")
        prompt = (
            "Answer the question in two or three sentences. Use the excerpts.\n\n"
            f"Question: {question}\n\n" + "\n\n".join(excerpts)
        )
        messages = [{"role": "user", "content": prompt}]
        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")
        attention_mask = torch.ones_like(encoded)
        with torch.no_grad():
            produced = self.model.generate(
                encoded,
                attention_mask=attention_mask,
                do_sample=False,
                max_new_tokens=120,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        new_tokens = produced[0, encoded.shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def ask(self, question: str):
        hits = self.hits_for(question)
        pages = []
        chunk_ids = []
        sources = []
        for hit in hits:
            row = self.chunks[hit["chunk_id"]]
            chunk_ids.append(row["chunk_id"])
            if row["page"] not in pages:
                pages.append(row["page"])
            sources.append(
                {
                    "chunk_id": row["chunk_id"],
                    "page": row["page"],
                    "text": row["text"],
                }
            )
        text = self.answer(question, hits)
        record = {
            "answer": text,
            "chunk_ids": chunk_ids,
            "pages": pages,
            "question": question,
        }
        with TURNS.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
        shown = dict(record)
        shown["sources"] = sources
        return shown


APP = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, code, body, content_type):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if urlparse(self.path).path != "/":
            self._send(404, "Not found", "text/plain; charset=utf-8")
            return
        self._send(200, PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        if urlparse(self.path).path != "/ask":
            self._send(404, "Not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        question = (payload.get("question") or "").strip()
        if not question:
            self._send(400, json.dumps({"error": "empty question"}), "application/json")
            return
        try:
            record = APP.ask(question)
        except Exception:
            self._send(500, json.dumps({"error": "question failed"}), "application/json")
            return
        self._send(200, json.dumps(record, ensure_ascii=True), "application/json")


class LocalServer(HTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    global APP
    if TURNS.exists():
        TURNS.unlink()
    server = LocalServer((HOST, PORT), Handler)
    APP = App()
    print(f"page http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
