#!/usr/bin/env python3
# Copyright 2026 Antfly, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare three native CUDA answer paths on nested ranked 256-token chunks."""

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import time
from pathlib import Path

from gemma_native_qa import read_jsonl
from gemma_session import request

SIZES = (5, 10, 25, 50)
MODES = ("rag", "pooled", "copy")
SEED = 23


def pieces(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def chunks(tok, source, ids):
    docs = []
    for offset in range(0, len(ids) - 255, 256):
        block = ids[offset : offset + 256]
        text = tok.decode(block, skip_special_tokens=False)
        # A boundary inside a Unicode byte sequence can create U+FFFD.
        if (
            text in source
            and pieces(tok, text) == block
            and "<|" not in text
            and "|>" not in text
        ):
            docs.append(text)
    return docs


def collections(tok, path):
    rows = [
        r
        for r in read_jsonl(path)
        if r["kind"] == "original" and r["source"] == "triviaqa"
    ]
    random.Random(SEED).shuffle(rows)
    for row in rows:
        source = "\n\n".join(row["documents"])
        ids = pieces(tok, source)
        if len(ids) < max(SIZES) * 256:
            continue
        docs = chunks(tok, source, ids)
        if len(docs) >= max(SIZES):
            yield row, docs


def validate(tok, prompt, row, docs, mode, output, shortlist=2):
    ids = output["prompt_ids"]
    generated = output["generated_ids"]
    if not 0 < output["first_us"] <= output["total_us"]:
        raise ValueError("invalid timing")
    stop = (1, 50, 106)
    if (
        not (1 <= len(generated) <= 64)
        or any(i in stop for i in generated[:-1])
        or (len(generated) < 64 and generated[-1] not in stop)
    ):
        raise ValueError("invalid generation length or stop")
    q = row["question"].strip() + prompt["suffix"] + "<turn|>\n<|turn>model\n"
    ev = output.get("evidence")
    if mode == "rag":
        text = (
            "<bos><|turn>system\nYou are a helpful assistant.<turn|>\n<|turn>user\n"
            + "\n\n".join(docs)
            + "\n\n"
            + q
        )
        expected = pieces(tok, text)
    else:
        system = (
            "<bos><|turn>system\n"
            + prompt["system"]
            + "\nMemory"
            + "<|image|>" * 16
            + "Memory<turn|>\n<|turn>user\n"
        )
        if ids.count(258880) != 16 or (mode == "copy") != (ev is not None):
            raise ValueError("wrong memory mode")
        if ev and (
            ev["document"] not in range(shortlist)
            or ev["window_text"] not in docs[ev["document"]]
        ):
            raise ValueError("evidence outside shortlist")
        if ev and ev["open"]:
            expected = (
                pieces(tok, system + "Source excerpt:\n")
                + ev["window_ids"]
                + pieces(tok, "\n\n" + q)
            )
        else:
            expected = pieces(tok, system + q)
    if ids != expected:
        raise ValueError(
            f"{row['name']} {len(docs)} {mode} token mismatch {len(ids)} vs {len(expected)} at {next((i for i, (x, y) in enumerate(zip(ids, expected, strict=False)) if x != y), -1)}"
        )


def trial(proc, tok, prompt, row, ranked, mode, size, block):
    payload = {"run": {"mode": mode, "count": size, "block": block}}
    out = request(proc, json.dumps(payload))
    validate(tok, prompt, row, ranked[:size], mode, out)
    ev = out.get("evidence", {})
    print(
        row["name"],
        size,
        mode,
        len(out["prompt_ids"]),
        len(out["generated_ids"]),
        round(out["first_us"] / 1000),
        round(out["total_us"] / 1000),
        flush=True,
    )
    return {
        "name": row["name"],
        "mode": mode,
        "size": size,
        "block": block,
        "reference": row["answer"],
        "answer": out["answer"],
        "tokens": out["generated_ids"],
        "prompt_tokens": len(out["prompt_ids"]),
        "first_ms": out["first_us"] / 1000,
        "ms": out["total_us"] / 1000,
        "gate": ev.get("open"),
        "document": ev.get("document"),
        "window": ev.get("window_ids"),
    }


def run(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.decoder / "tokenizer.json"))
    prompts = args.bundle / "prompts.json"
    prompt = json.loads(prompts.read_text())["triviaqa"]
    if prompt["max_new_tokens"] != 64:
        raise ValueError("expected TriviaQA 64-token limit")
    cmd = [
        args.exe,
        "--cuda",
        "--scale",
        args.bundle / "model.safetensors",
        "--ask-copy",
        args.encoder,
        args.head,
        args.decoder,
        prompts,
        "triviaqa",
    ]
    rng = random.Random(SEED)
    collection = collections(tok, args.sample)
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / "runs.jsonl").open("x") as runs,
        (args.output / "ranks.jsonl").open("x") as ranks,
        subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc,
    ):
        try:
            for i in range(-1, args.questions):
                row, docs = next(collection)
                data = {"prepare": {"question": row["question"], "documents": docs}}
                payload = json.dumps(data, ensure_ascii=False)
                print("prepare", i, row["name"], len(docs), flush=True)
                start = time.monotonic()
                order = request(proc, payload)["indices"]
                if sorted(order) != list(range(len(docs))):
                    raise ValueError("invalid ranking")
                ranked = [docs[j] for j in order]
                print(
                    json.dumps(
                        {
                            "index": i,
                            "name": row["name"],
                            "hash": hashlib.sha256(payload.encode()).hexdigest(),
                            "order": order,
                            "prepare_s": time.monotonic() - start,
                        }
                    ),
                    file=ranks,
                    flush=True,
                )
                if i < 0:
                    for mode in MODES:
                        item = trial(
                            proc, tok, prompt, row, ranked, mode, 5, args.block
                        )
                        if mode == "rag":
                            reference = trial(
                                proc, tok, prompt, row, ranked, mode, 5, 16384
                            )
                            if item["tokens"] != reference["tokens"]:
                                raise ValueError(
                                    "blocked and unblocked RAG prefill disagree on warmup"
                                )
                    trial(proc, tok, prompt, row, ranked, "rag", 50, args.block)
                    continue
                schedule = [(size, mode) for size in SIZES for mode in MODES]
                rng.shuffle(schedule)
                for size, mode in schedule:
                    result = trial(
                        proc, tok, prompt, row, ranked, mode, size, args.block
                    )
                    print(json.dumps(result), file=runs, flush=True)
        finally:
            proc.stdin.close()
        if proc.wait(timeout=90):
            raise RuntimeError("runner failed")


def summarize(runs, ranks, count):
    from gemma_soft_memory import exact_match, token_f1

    names = [r["name"] for r in ranks]
    if (
        count < 1
        or len(names) != count + 1
        or len(set(names)) != len(names)
        or [r["index"] for r in ranks] != list(range(-1, count))
        or any(
            len(r["order"]) < max(SIZES)
            or sorted(r["order"]) != list(range(len(r["order"])))
            for r in ranks
        )
    ):
        raise ValueError("missing or invalid ranking")
    keys = {(r["name"], r["size"], r["mode"]): r for r in runs}
    expected = {(name, n, m) for name in names[1:] for n in SIZES for m in MODES}
    if len(keys) != len(runs) or keys.keys() != expected:
        raise ValueError("expected one measurement per question, size and mode")
    if len({r["block"] for r in runs}) != 1:
        raise ValueError("inconsistent prefill configuration")
    for name in names[1:]:
        if len({keys[name, n, m]["reference"] for n in SIZES for m in MODES}) != 1:
            raise ValueError("reference changed")
        for n in SIZES:
            head = keys[name, n, "copy"]
            if not head["gate"] and head["tokens"] != keys[name, n, "pooled"]["tokens"]:
                raise ValueError("closed gate diverged from pooled")
            base = keys[name, SIZES[0], "copy"]
            if any(head[k] != base[k] for k in ("window", "document", "gate")):
                raise ValueError("copy evidence changed despite identical top two")
    summary = {
        "questions": count,
        "timed_requests": len(runs),
        "block": runs[0]["block"],
        "sizes": {},
    }
    for n in SIZES:
        arm = summary["sizes"][n] = {}
        for m in MODES:
            rows = [keys[name, n, m] for name in names[1:]]
            ms = [r["ms"] for r in rows]
            first = [r["first_ms"] for r in rows]
            prompt = [r["prompt_tokens"] for r in rows]
            arm[m] = {
                "median_ms": statistics.median(ms),
                "min_ms": min(ms),
                "max_ms": max(ms),
                "median_first_ms": statistics.median(first),
                "prompt_min": min(prompt),
                "prompt_max": max(prompt),
                "mean_generated_ids": statistics.mean(len(r["tokens"]) for r in rows),
                "limit": sum(
                    len(r["tokens"]) == 64 and r["tokens"][-1] not in (1, 50, 106)
                    for r in rows
                ),
                "exact": int(
                    sum(exact_match(r["answer"], r["reference"]) for r in rows)
                ),
                "f1": 100
                * statistics.mean(token_f1(r["answer"], r["reference"]) for r in rows),
                "opened": sum(r["gate"] is True for r in rows),
            }
        for m in ("copy", "pooled"):
            arm[m]["faster_than_rag"] = sum(
                keys[name, n, "rag"]["ms"] > keys[name, n, m]["ms"]
                for name in names[1:]
            )
            arm[m]["rag_ratio"] = arm["rag"]["median_ms"] / arm[m]["median_ms"]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    inputs = ["exe", "bundle", "head", "encoder", "decoder", "sample"]
    for opt in inputs:
        parser.add_argument("--" + opt, type=Path)
    parser.add_argument("--questions", type=int, default=12)
    parser.add_argument("--block", type=int, default=1024)
    args = parser.parse_args()
    if args.score:
        summary = summarize(
            list(read_jsonl(args.output / "runs.jsonl")),
            list(read_jsonl(args.output / "ranks.jsonl")),
            args.questions,
        )
        print(json.dumps(summary, indent=2))
    else:
        if args.questions < 1 or not 128 <= args.block <= 16384:
            parser.error("invalid question count or block size")
        for opt in inputs:
            if getattr(args, opt) is None:
                parser.error(f"--{opt} required")
        run(args)
