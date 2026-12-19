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

"""Matched 25-chunk copy-depth study with a frozen two-document Gemmarilla head."""

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import gemma_chunk_scale as scale
from gemma_native_qa import read_jsonl
from gemma_session import request

SEED = 23
COUNT = 25
MODES = ("pooled", "copy", "top5", "adaptive")


def fingerprint(docs):
    return hashlib.sha256("\n\n".join(docs).encode()).hexdigest()


def prepare(args):
    import pyarrow.parquet as pq
    import sentencepiece
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.decoder / "tokenizer.json"))
    sp = sentencepiece.SentencePieceProcessor(
        model_file=str(args.encoder / "tokenizer.model")
    )
    questions, sources = set(), set()
    for split in ("dev", "validation", "audit", "train"):
        for item in read_jsonl(args.cache / f"{split}.jsonl"):
            if item["kind"] == "original" and item["source"] == "triviaqa":
                questions.add(item["question"].strip().casefold())
                sources.add(fingerprint(item["documents"]))

    files = sorted((args.data / "triviaqa").glob("validation-*.parquet"))
    if not files:
        raise ValueError("missing TriviaQA validation")
    table = pq.read_table(files, columns=["question", "answer", "documents"])
    order = list(range(len(table)))
    random.Random(SEED).shuffle(order)
    taken = 0
    with args.sample.open("x") as out:
        for idx in order:
            q = table["question"][idx].as_py().strip()
            answer = table["answer"][idx].as_py().strip()
            if (
                not q
                or not answer
                or q.casefold() in questions
                or "<|" in q
                or "|>" in q
            ):
                continue
            docs = table["documents"][idx].as_py()
            key = fingerprint(docs)
            if key in sources:
                continue
            source = "\n\n".join(docs)
            ids = scale.pieces(tokenizer, source)
            if len(ids) < COUNT * 256:
                continue
            blocks = []
            for block in scale.chunks(tokenizer, source, ids):
                tokens = sp.encode(block)
                if (
                    tokens == scale.pieces(tokenizer, block)
                    and sp.decode(tokens) == block
                    and all(
                        t >= 107
                        and t not in (255999, 256000)
                        and not 258880 <= t <= 258884
                        for t in tokens
                    )
                ):
                    blocks.append(block)
            if not COUNT <= len(blocks) <= 1024:
                continue
            questions.add(q.casefold())
            sources.add(key)
            row = {
                "name": f"triviaqa-validation-{idx}",
                "question": q,
                "answer": answer,
                "documents": blocks,
                "source_hash": key,
            }
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            taken += 1
            if taken % 20 == 0:
                print("prepared", taken, flush=True)
            if taken == args.questions + 1:
                return
    raise ValueError("not enough fresh collections")


def trial(proc, tok, prompt, row, ranked, mode):
    data = request(proc, json.dumps({"run": {"mode": mode, "count": COUNT}}))
    scale.validate(
        tok,
        prompt,
        row,
        ranked,
        "pooled" if mode == "pooled" else "copy",
        data,
        shortlist=2 if mode == "copy" else 5,
    )
    ev = data.get("evidence")
    if ev and (
        not 1 <= len(ev["window_ids"]) <= 32 or ev["span_text"] not in ev["window_text"]
    ):
        raise ValueError("invalid excerpt")
    return {
        "mode": mode,
        "answer": data["answer"],
        "tokens": data["generated_ids"],
        "prompt_tokens": len(data["prompt_ids"]),
        "first_ms": data["first_us"] / 1000,
        "ms": data["total_us"] / 1000,
        "inspected": data["inspected"],
        "passes": data["passes"],
        "evidence": ev,
    }


def check_modes(trials):
    if len(trials) != len(MODES) or {t["mode"] for t in trials} != set(MODES):
        raise ValueError("missing or duplicate mode")
    by_mode = {t["mode"]: t for t in trials}
    full = by_mode["top5"]["passes"]
    if len(full) != 3 or any(
        x["document"] not in range(i * 2, min(i * 2 + 2, 5)) for i, x in enumerate(full)
    ):
        raise ValueError("wrong candidate groups")
    threshold = by_mode["copy"]["evidence"]["threshold"]
    strong = next(
        (
            i + 1
            for i, x in enumerate(full)
            if x["margin"] > 0 and x["margin"] >= threshold
        ),
        3,
    )
    outputs = {}
    windows = {}
    for mode, count in zip(MODES, (0, 1, 3, strong), strict=True):
        result = by_mode[mode]
        if result["passes"] != full[:count] or result["inspected"] != min(2 * count, 5):
            raise ValueError("inconsistent search trace")
        ev = result["evidence"]
        if mode == "pooled":
            if ev is not None:
                raise ValueError("unexpected copy")
        else:
            best = max(full[:count], key=lambda p: p["margin"])
            if best != {"document": ev["document"], "margin": ev["margin"]}:
                raise ValueError("wrong selected passage")
            if windows.setdefault(ev["document"], ev["window_ids"]) != ev["window_ids"]:
                raise ValueError("changed window for identical search group")
            if ev["open"] != (
                ev["margin"] >= threshold and (mode != "adaptive" or ev["margin"] > 0)
            ):
                raise ValueError("wrong gate")
        key = tuple(ev["window_ids"]) if ev and ev["open"] else ()
        if outputs.setdefault(key, result["tokens"]) != result["tokens"]:
            raise ValueError("equal prompts produced different answers")


def sample_rows(args):
    rows = list(read_jsonl(args.sample))
    if (
        len(rows) != args.questions + 1
        or len({r["name"] for r in rows}) != len(rows)
        or len({r["source_hash"] for r in rows}) != len(rows)
    ):
        raise ValueError("unexpected sample")
    return rows


def run(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.decoder / "tokenizer.json"))
    prompts = args.bundle / "prompts.json"
    prompt = json.loads(prompts.read_text())["triviaqa"]
    if prompt["max_new_tokens"] != 64:
        raise ValueError("expected 64-token limit")
    rows = sample_rows(args)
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
    start = time.monotonic()
    with (
        args.output.open("x") as out,
        subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc,
    ):
        try:
            for i, row in enumerate(rows):
                schedule = list(MODES)
                rng.shuffle(schedule)
                docs = row["documents"]
                print("prepare", i, row["name"], len(docs), flush=True)
                payload = json.dumps(
                    {"prepare": {"question": row["question"], "documents": docs}},
                    ensure_ascii=False,
                )
                before = time.monotonic()
                order = request(proc, payload)["indices"]
                prepare_s = time.monotonic() - before
                if sorted(order) != list(range(len(docs))) or len(docs) < COUNT:
                    raise ValueError("bad ranking")
                ranked = [docs[j] for j in order[:COUNT]]
                results = [
                    trial(proc, tok, prompt, row, ranked, mode) for mode in schedule
                ]
                check_modes(results)
                if i:
                    print(
                        json.dumps(
                            {
                                "name": row["name"],
                                "source_hash": row["source_hash"],
                                "order": order,
                                "prepare_s": prepare_s,
                                "trials": results,
                            }
                        ),
                        file=out,
                        flush=True,
                    )
                print(
                    "done",
                    i,
                    round(time.monotonic() - start, 1),
                    [(r["mode"], r["inspected"], round(r["ms"])) for r in results],
                    flush=True,
                )
        finally:
            proc.stdin.close()
        if proc.wait(timeout=90):
            raise RuntimeError("runner failed")


def score(args):
    from collections import Counter

    import numpy as np
    from gemma_copy_study import paired_interval
    from gemma_soft_memory import exact_match, normalize_answer, token_f1

    rows = sample_rows(args)[1:]
    runs = list(read_jsonl(args.output))
    if len(runs) != len(rows):
        raise ValueError("incomplete run")
    coverage = Counter({k: 0 for k in (2, 5, COUNT)})
    scores = {m: [] for m in MODES}
    for row, run in zip(rows, runs, strict=True):
        docs = row["documents"]
        if (
            run["name"] != row["name"]
            or run["source_hash"] != row["source_hash"]
            or len(docs) < COUNT
            or sorted(run["order"]) != list(range(len(docs)))
        ):
            raise ValueError("invalid row or ranking")
        check_modes(run["trials"])
        ref = row["answer"]
        target = normalize_answer(ref)

        def contains(text, target=target):
            return bool(target) and f" {target} " in f" {normalize_answer(text)} "

        ranked = [docs[i] for i in run["order"][:COUNT]]
        first = next((i + 1 for i, d in enumerate(ranked) if contains(d)), COUNT + 1)
        for k in coverage:
            coverage[k] += first <= k
        for t in run["trials"]:
            ev = t["evidence"]
            if ev and ev["window_text"] not in ranked[ev["document"]]:
                raise ValueError("excerpt outside source")
            if not 0 < t["first_ms"] <= t["ms"] or not 1 <= len(t["tokens"]) <= 64:
                raise ValueError("invalid timing or token count")
            opened = bool(ev and ev["open"])
            scores[t["mode"]].append(
                {
                    "em": exact_match(t["answer"], ref),
                    "answer": normalize_answer(t["answer"]),
                    "f1": token_f1(t["answer"], ref),
                    "inspected": t["inspected"],
                    "opened": opened,
                    "source_hit": opened and contains(ranked[ev["document"]]),
                    "hit": opened and contains(ev["window_text"]),
                    "rank": ev["document"] + 1 if opened else 0,
                    "first": t["first_ms"],
                    "ms": t["ms"],
                    "length": len(t["tokens"]),
                    "limit": t["tokens"][-1] not in (1, 50, 106),
                }
            )
    summary = {}
    for mode, items in scores.items():

        def values(field, items=items):
            return np.array([r[field] for r in items])

        summary[mode] = {
            "correct": int(values("em").sum()),
            "em": float(values("em").mean() * 100),
            "f1": float(values("f1").mean() * 100),
            "opened": int(values("opened").sum()),
            "source_hits": int(values("source_hit").sum()),
            "window_hits": int(values("hit").sum()),
            "inspected": dict(Counter(r["inspected"] for r in items)),
            "ranks": dict(Counter(r["rank"] for r in items)),
            "median_first_ms": float(np.median(values("first"))),
            "median_ms": float(np.median(values("ms"))),
            "p95_ms": float(np.percentile(values("ms"), 95)),
            "under_500": int((values("ms") < 500).sum()),
            "mean_ids": float(values("length").mean()),
            "limit": int(values("limit").sum()),
        }
    paired = {}
    for i, m in enumerate(MODES):
        for base in MODES[:i]:
            pair = paired[f"{m}-{base}"] = {}
            pair["changed_answers"] = sum(
                a["answer"] != b["answer"]
                for a, b in zip(scores[m], scores[base], strict=True)
            )
            for key in ("em", "f1"):
                diff = np.array(
                    [
                        a[key] - b[key]
                        for a, b in zip(scores[m], scores[base], strict=True)
                    ]
                )
                pair[key] = {
                    "points": float(100 * diff.mean()),
                    "ci95": paired_interval(diff),
                    "wins": int((diff > 0).sum()),
                    "losses": int((diff < 0).sum()),
                }
    return {
        "questions": len(rows),
        "reference_in_top_k": dict(coverage),
        "modes": summary,
        "paired": paired,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "score"])
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=200)
    inputs = {
        "prepare": ["data", "cache", "encoder", "decoder"],
        "run": ["exe", "head", "encoder", "decoder", "bundle", "output"],
        "score": ["output"],
    }
    for opt in sorted({name for options in inputs.values() for name in options}):
        parser.add_argument("--" + opt, type=Path)
    args = parser.parse_args()
    if args.questions < 1:
        parser.error("expected positive question count")
    for opt in inputs[args.command]:
        if not getattr(args, opt):
            parser.error(f"--{opt} required")
    if args.command == "prepare":
        prepare(args)
    elif args.command == "run":
        run(args)
    else:
        print(json.dumps(score(args), indent=2))
