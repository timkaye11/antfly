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

"""Paired warm latency and QA for persistent Spark runners on a frozen retrieval sample."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from gemma_session import request


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def sample(path):
    # Share the identical retrieved passages in source order, including
    # one-document cases. No reference text or proposed answer enters the prompt.
    for row in read_jsonl(path):
        if row["kind"] != "original":
            continue
        docs = row["documents"]
        indices = [p["doc"] for p in row["proposals"]]
        if (
            len(indices) != min(len(docs), 2)
            or len(indices) != len(set(indices))
            or any(not 0 <= i < len(docs) for i in indices)
        ):
            raise ValueError("incomplete or invalid retrieval cache")
        yield (
            row,
            {
                "question": row["question"],
                "documents": [docs[i] for i in sorted(indices)],
            },
        )


def run(args):
    rows = list(sample(args.sample))
    if not rows or len({r["name"] for r, _ in rows}) != len(rows):
        raise ValueError("empty or duplicate validation rows")
    args.output.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        path = args.output / f"{mode}.jsonl"
        cmd = [args.exe, "--cuda", "--serve"]
        if mode == "rag":
            cmd += ["--rag", args.decoder, args.bundle / "prompts.json", "triviaqa"]
        elif mode == "verified":
            cmd += ["--extract-verified", args.encoder, args.verified]
        else:
            cmd += [
                args.bundle / "model.safetensors",
                "--ask-copy" if mode == "copy" else "--ask",
                args.encoder,
            ]
            if mode == "copy":
                cmd.append(args.head)
            cmd += [args.decoder, args.bundle / "prompts.json", "triviaqa"]
        start = time.perf_counter()
        with (
            path.open("x") as out,
            subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
            ) as proc,
        ):
            for i, (row, q) in enumerate([rows[0], *rows], -1):
                t = time.perf_counter()
                result = request(proc, json.dumps(q))
                ms = 1000 * (time.perf_counter() - t)
                if i < 0:
                    if "error" in result:
                        raise ValueError(result)
                    print(mode, "first answer", time.perf_counter() - start, flush=True)
                    continue
                ev = result.get("evidence", {})
                ids = result.get("generated_ids", [])
                rec = {
                    "name": row["name"],
                    "source": row["source"],
                    "ms": ms,
                    "answer": result.get("answer"),
                    "error": result.get("error"),
                    "gate": ev.get("open"),
                    "tokens": len(ids),
                    "prompt_tokens": len(result.get("prompt_ids", [])),
                    "reached_limit": len(ids) == 64 and ids[-1] not in (1, 50, 106),
                }
                print(json.dumps(rec), file=out, flush=True)
                if (i + 1) % 50 == 0:
                    print(
                        mode, i + 1, round(time.perf_counter() - start, 1), flush=True
                    )
            proc.stdin.close()
            if proc.wait(timeout=90):
                raise RuntimeError("runner failed")


def summarize(rows, records):
    import numpy as np
    from gemma_soft_memory import exact_match, token_f1

    names = [r["name"] for r in rows]
    if not names or len(set(names)) != len(names):
        raise ValueError("empty or duplicate validation rows")
    for mode, predictions in records.items():
        if len(rows) != len(predictions) or any(
            (p["name"], p["source"]) != (r["name"], r["source"])
            for p, r in zip(predictions, rows, strict=True)
        ):
            raise ValueError(f"{mode} validation rows differ")
        if any(
            p["error"]
            or not isinstance(p["answer"], str)
            or not np.isfinite(p["ms"])
            or p["ms"] <= 0
            for p in predictions
        ):
            raise ValueError(f"{mode} failed requests, inspect JSONL before comparing")
    report = {}
    for group in ["all", *sorted({r["source"] for r in rows})]:
        ix = [i for i, r in enumerate(rows) if group == "all" or r["source"] == group]
        data = report[group] = {"count": len(ix)}
        truth = [rows[i]["answer"] for i in ix]
        scores = {}
        for mode, predictions in records.items():
            items = [predictions[i] for i in ix]
            answers = [p["answer"] for p in items]
            valid = np.array(
                [p["gate"] is True if mode == "verified" else True for p in items]
            )
            ms = np.array([p["ms"] for p in items])

            pairs = list(zip(answers, truth, strict=True))
            em = scores[mode] = valid * np.array([exact_match(a, t) for a, t in pairs])
            f1 = valid * np.array([token_f1(a, t) for a, t in pairs])
            data[mode] = {
                "em": 100 * em.mean(),
                "f1": 100 * f1.mean(),
                "answered": int(valid.sum()),
                "answered_em": 100 * em[valid].mean() if valid.any() else None,
                "exact": int(em.sum()),
                "open": sum(p["gate"] is True for p in items),
                "p50_ms": np.median(ms),
                "p95_ms": np.percentile(ms, 95),
                "mean_ms": ms.mean(),
                "mean_tokens": np.mean([p["tokens"] for p in items]),
                "mean_prompt_tokens": np.mean([p["prompt_tokens"] for p in items])
                if all("prompt_tokens" in p for p in items)
                else None,
                "limit": sum(p["reached_limit"] for p in items),
            }
        for left, right in [("copy", "pooled"), ("copy", "rag"), ("pooled", "rag")]:
            if left not in scores or right not in scores:
                continue
            delta = scores[left] - scores[right]
            rng = np.random.default_rng(23)
            boot = np.concatenate(
                [rng.choice(delta, (500, len(delta))).mean(axis=1) for _ in range(20)]
            )
            # Similar-length answers separate decode length from prefill cost.
            # This subset is descriptive because length depends on the answer.
            same_length = [
                i
                for i in ix
                if records[left][i]["tokens"] == records[right][i]["tokens"]
            ]
            data[f"{left}_minus_{right}"] = {
                "same_length": len(same_length),
                "same_length_median_delta_ms": np.median(
                    [
                        records[left][i]["ms"] - records[right][i]["ms"]
                        for i in same_length
                    ]
                )
                if same_length
                else None,
                "em": 100 * delta.mean(),
                "ci": np.percentile(100 * boot, [2.5, 97.5]).tolist(),
                "wins": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
                "paired_median_ms": np.median(
                    [records[left][i]["ms"] - records[right][i]["ms"] for i in ix]
                ),
            }
    if "copy" in records and "rag" in records:
        # Exploratory bins on the input length, not a routing policy.
        bins = report["all"]["by_rag_prompt_length"] = []
        pairs = list(zip(records["rag"], records["copy"], strict=True))
        for lo, hi in [(0, 160), (160, 256), (256, 320), (320, 2049)]:
            selected = [(r, c) for r, c in pairs if lo <= r["prompt_tokens"] < hi]
            if selected:
                bins.append(
                    {
                        "from": lo,
                        "until_exclusive": hi,
                        "rows": len(selected),
                        "rag_median_ms": np.median([r["ms"] for r, c in selected]),
                        "copy_median_ms": np.median([c["ms"] for r, c in selected]),
                        "paired_median_delta_ms": np.median(
                            [c["ms"] - r["ms"] for r, c in selected]
                        ),
                    }
                )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in (
        "exe",
        "encoder",
        "decoder",
        "head",
        "verified",
        "bundle",
        "sample",
        "output",
    ):
        p.add_argument("--" + opt, type=Path, required=opt in ("sample", "output"))
    modes = ["verified", "copy", "pooled", "rag"]
    p.add_argument("--modes", nargs="+", choices=modes, default=modes)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.score:
        inputs = [r for r, _ in sample(args.sample)]
        results = {
            mode: list(read_jsonl(args.output / f"{mode}.jsonl")) for mode in args.modes
        }
        print(json.dumps(summarize(inputs, results), indent=2))
    else:
        needed = {"exe"}
        for mode in args.modes:
            if mode != "rag":
                needed.add("encoder")
            if mode != "verified":
                needed.update(["bundle", "decoder"])
            if mode in ("verified", "copy"):
                needed.add("verified" if mode == "verified" else "head")
        for key in sorted(needed):
            if not getattr(args, key):
                p.error(f"--{key} required to run requested modes")
        run(args)
