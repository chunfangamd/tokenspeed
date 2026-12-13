"""Zero-shot GSM8K accuracy of a running server: greedy, thinking off, the first N
questions of OpenAI's GSM8K test split.

  python3 gsm8k.py --port 8000 [--n 400] [--threads 8] [--thinking] [--out FILE.jsonl]
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = "Qwen/Qwen3.8-Flash-Next-FP8"
TEST_SPLIT = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
INSTRUCTION = (
    "Solve the following math problem step by step. "
    "End your reply with the final answer on its own line as '#### <number>'.\n\n"
)


def _number(text: str) -> str | None:
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"(-?[\d,]*\.?\d+)", text)
    if not m:
        return None
    value = m[-1].replace(",", "").rstrip(".")
    try:
        f = float(value)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def load_questions(n: int) -> list[dict]:
    with urllib.request.urlopen(TEST_SPLIT, timeout=120) as r:
        lines = r.read().decode().splitlines()
    items = []
    for line in lines[:n]:
        row = json.loads(line)
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        items.append({"question": row["question"], "answer": gold})
    return items


def ask(port: int, question: str, thinking: bool, max_tokens: int) -> dict:
    # The Qwen chat format, written out for /v1/completions; an empty think block turns
    # thinking off.
    prompt = f"<|im_start|>user\n{INSTRUCTION}{question}<|im_end|>\n<|im_start|>assistant\n"
    if not thinking:
        prompt += "<think>\n\n</think>\n\n"
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.load(r)
    text = data["choices"][0]["text"]
    if thinking and "</think>" in text:
        text = text.split("</think>", 1)[1]
    return {
        "text": text,
        "tokens": data.get("usage", {}).get("completion_tokens"),
        "seconds": time.perf_counter() - t0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--out")
    args = p.parse_args()
    items = load_questions(args.n)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.threads) as pool:
        results = list(
            pool.map(lambda it: ask(args.port, it["question"], args.thinking, args.max_tokens), items)
        )
    correct = 0
    for it, res in zip(items, results):
        res["pred"] = _number(res["text"])
        res["gold"] = it["answer"]
        res["ok"] = res["pred"] is not None and float(res["pred"]) == float(it["answer"])
        correct += res["ok"]
    if args.out:
        with open(args.out, "w") as f:
            for res in results:
                f.write(json.dumps(res) + "\n")
    toks = sum(r["tokens"] or 0 for r in results)
    print(
        f"port {args.port}: {correct}/{len(items)} = {correct / len(items):.4f} "
        f"| {toks} completion tokens in {time.perf_counter() - t0:.0f} s"
    )


if __name__ == "__main__":
    main()
