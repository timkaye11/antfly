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

"""Evaluate a frozen window model on the existing private 25-chunk comparison."""

import argparse
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

import gemma_copy_depth as depth
import gemma_window_blend as blend
import gemma_window_rank as rank
import torch
from gemma_native_qa import read_jsonl
from gemma_session import request

MODES = ("pooled", "copy", "window")


def load(args):
    meta = json.loads((args.model / "window.json").read_text())
    weights = args.model / "window.safetensors"
    if (
        meta["schema"] != "antfly.gemmarilla.window-rank.v1"
        or rank.copy.digest(weights) != meta["sha256"]
    ):
        raise ValueError("invalid window model")
    if meta["encoder_sha256"] != rank.copy.digest(
        args.encoder / "model.safetensors"
    ) or meta["tokenizer_sha256"] != rank.copy.digest(args.encoder / "tokenizer.model"):
        raise ValueError("wrong encoder")
    meta["mix"] = {}
    if args.blend:
        config = json.loads(args.blend.read_text())
        if (
            not args.head
            or not 0 <= config["span_weight"] <= 1
            or config["window_sha256"] != meta["sha256"]
            or config["sample_sha256"] != meta["sample_sha256"]
            or config["head_sha256"]
            != rank.copy.digest(args.head / "span-head.safetensors")
        ):
            raise ValueError("invalid span mix or mismatched weights")
        meta["mix"] = {k: config[k] for k in ("span_weight", "head_sha256")}
    return meta, weights


def cases(root):
    sample = list(read_jsonl(root / "sample.jsonl"))
    prior = list(read_jsonl(root / "runs.jsonl"))
    if len(sample) != len(prior) + 1 or len({r["name"] for r in sample}) != len(sample):
        raise ValueError("wrong cohort")
    for row, run in zip(sample, [None, *prior], strict=True):
        docs = row["documents"]
        if run:
            if (
                row["name"] != run["name"]
                or row["source_hash"] != run["source_hash"]
                or sorted(run["order"]) != list(range(len(docs)))
            ):
                raise ValueError("ranking mismatch")
            docs = [docs[j] for j in run["order"]]
        if len(docs) < depth.COUNT:
            raise ValueError("short collection")
        yield row, docs[: depth.COUNT], run


@torch.inference_mode()
def reference(args):
    meta, path = load(args)
    tok = rank.copy.tokenizer(args.encoder)
    encoder = rank.copy.encoder(args.encoder)
    model = rank.WindowRanker().eval().cuda()
    model.load_state_dict(rank.load_file(path))
    weight = meta["mix"].get("span_weight", 0.0)
    if weight:
        old, _ = rank.copy.load_head(args.head, args.encoder)
        old.cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = list(cases(args.baseline))[1:]
    questions = [r["question"] for r, _, _ in rows]
    if len(set(map(rank.question_key, questions))) != len(rows):
        raise ValueError("duplicate questions")
    pairs = [[tok.encode(d) for d in docs[:2]] for _, docs, _ in rows]
    if any(len(ids) != rank.SIZE for pair in pairs for ids in pair):
        raise ValueError("wrong passage length")
    answers = []
    for qs in [questions, questions[1:] + questions[:1]]:
        layouts = [
            (rank.copy.prefix(tok, q), pair) for q, pair in zip(qs, pairs, strict=True)
        ]
        outputs = []
        for i in range(0, len(layouts), 32):
            states = rank.copy.features(
                encoder, tok, layouts[i : i + 32], 48, dual=True
            )
            x = states.view(-1, 2, rank.SIZE, 1024).cuda().float()
            scores = model(x)
            if weight:
                scores = scores.lerp(blend.frozen_scores(old, x), weight)
            outputs.extend(scores.cpu().tolist())
        answers.append(outputs)
    with args.output.open("x") as out:
        for (row, _, _), scores, rotated in zip(rows, *answers, strict=True):
            print(
                json.dumps(
                    {
                        "name": row["name"],
                        "sha256": meta["sha256"],
                        "mix": meta["mix"],
                        "scores": scores,
                        "rotated": rotated,
                    }
                ),
                file=out,
            )


def verify_window(ev, docs, tok):
    if (
        not ev
        or not ev["open"]
        or ev["document"] not in (0, 1)
        or ev["window_start"] not in rank.STARTS
        or len(ev["window_ids"]) != rank.WIDTH
    ):
        raise ValueError("invalid window")
    start = ev["window_start"]
    ids = tok.encode(docs[ev["document"]])
    if (
        ids[start : start + rank.WIDTH] != ev["window_ids"]
        or tok.decode(ev["window_ids"]) != ev["window_text"]
    ):
        raise ValueError("window identity mismatch")


def run(args):
    from tokenizers import Tokenizer

    meta, path = load(args)
    sp = rank.copy.tokenizer(args.encoder)
    tok = Tokenizer.from_file(str(args.decoder / "tokenizer.json"))
    prompts = args.bundle / "prompts.json"
    prompt = json.loads(prompts.read_text())["triviaqa"]
    if prompt["max_new_tokens"] != 64:
        raise ValueError("bad budget")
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
    rng = random.Random(rank.SEED)
    with (
        args.output.open("x") as out,
        subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc,
    ):
        try:
            if request(
                proc,
                json.dumps(
                    {
                        "load_window": {
                            "path": str(path),
                            "sha256": meta["sha256"],
                            "span_weight": meta["mix"].get("span_weight", 0.0),
                        }
                    }
                ),
            ) != {"loaded": True}:
                raise ValueError("model load failed")
            for i, (row, docs, run) in enumerate(cases(args.baseline)):
                reply = request(
                    proc,
                    json.dumps(
                        {"prepare": {"question": row["question"], "documents": docs}},
                        ensure_ascii=False,
                    ),
                )
                order = reply["indices"]
                if sorted(order) != list(range(depth.COUNT)) or (
                    run and order != sorted(order)
                ):
                    raise ValueError("retrieval order changed")
                ranked = [docs[j] for j in order]
                modes = list(MODES)
                rng.shuffle(modes)
                results = {
                    mode: depth.trial(proc, tok, prompt, row, ranked, mode)
                    for mode in modes
                }
                verify_window(results["window"]["evidence"], ranked, sp)
                if run:
                    old = {t["mode"]: t for t in run["trials"]}
                    if (
                        old["copy"]["evidence"]["window_ids"]
                        != results["copy"]["evidence"]["window_ids"]
                    ):
                        raise ValueError("baseline evidence changed")
                    print(
                        json.dumps(
                            {
                                "name": row["name"],
                                "sha256": meta["sha256"],
                                "mix": meta["mix"],
                                "results": results,
                            }
                        ),
                        file=out,
                        flush=True,
                    )
                print(
                    i,
                    row["name"],
                    [(k, round(v["ms"])) for k, v in results.items()],
                    flush=True,
                )
        finally:
            proc.stdin.close()
        if proc.wait(timeout=90):
            raise RuntimeError("runner failed")


def score(args):
    import numpy as np
    from gemma_copy_study import paired_interval
    from gemma_soft_memory import exact_match, token_f1

    meta, _ = load(args)
    tok = rank.copy.tokenizer(args.encoder)
    scores = {m: [] for m in MODES}
    references = list(read_jsonl(args.reference))
    prior = list(cases(args.baseline))[1:]
    replay = dict.fromkeys(("copy", "pooled"), 0)
    checks = Counter()
    regrets = []
    controls = []
    for (row, docs, run), pred, ref in zip(
        prior, read_jsonl(args.runs), references, strict=True
    ):
        if not (
            ref["name"] == pred["name"] == row["name"]
            and ref["sha256"] == pred["sha256"] == meta["sha256"]
            and ref.get("mix", {}) == pred.get("mix", {}) == meta["mix"]
        ):
            raise ValueError("wrong cohort or model")
        current = pred["results"]
        if set(current) != set(MODES):
            raise ValueError("missing method")
        old = {t["mode"]: t for t in run["trials"]}
        verify_window(current["window"]["evidence"], docs, tok)
        answer = row["answer"]
        target = rank.normalize(answer)
        pair = [tok.encode(d) for d in docs[:2]]
        matches = rank.labels(tok, pair, target)
        checks["available"] += any(matches)
        for key in ("scores", "rotated"):
            if len(ref[key]) != len(matches) or not np.isfinite(ref[key]).all():
                raise ValueError("bad reference logits")
            best = int(np.argmax(ref[key]))
            checks[key + "_hits"] += matches[best]
        ev = current["window"]["evidence"]
        choice = ev["document"] * len(rank.STARTS) + ev["window_start"] // rank.STRIDE
        regrets.append(max(ref["scores"]) - ref["scores"][choice])
        controls.append(
            int(matches[int(np.argmax(ref["scores"]))])
            - int(matches[int(np.argmax(ref["rotated"]))])
        )
        checks["same_window"] += int(choice == int(np.argmax(ref["scores"])))
        checks["same_passage"] += int(
            ev["document"] == int(np.argmax(ref["scores"])) // len(rank.STARTS)
        )
        checks["same_passage_as_copy"] += int(
            ev["document"] == current["copy"]["evidence"]["document"]
        )
        for mode, t in current.items():
            if mode in replay:
                replay[mode] += int(t["tokens"] == old[mode]["tokens"])
            evidence = t["evidence"]
            if (
                t["mode"] != mode
                or t["inspected"] != (0 if mode == "pooled" else 2)
                or (mode == "pooled") != (evidence is None)
                or not 0 < t["first_ms"] <= t["ms"]
            ):
                raise ValueError("invalid trial")
            opened = evidence is not None and evidence["open"]
            scores[mode].append(
                {
                    "em": exact_match(t["answer"], answer),
                    "f1": token_f1(t["answer"], answer),
                    "opened": opened,
                    "source": opened
                    and rank.contains(docs[evidence["document"]], target),
                    "excerpt": opened
                    and rank.contains(evidence["window_text"], target),
                    "first": t["first_ms"],
                    "ms": t["ms"],
                    "ids": len(t["tokens"]),
                    "limit": t["tokens"][-1] not in (1, 50, 106),
                }
            )
    # Does picking an excerpt with an answer string actually improve generation?
    shifts = {}
    for before, after in zip(scores["copy"], scores["window"], strict=True):
        key = (
            ("both" if before["excerpt"] else "gained")
            if after["excerpt"]
            else ("lost" if before["excerpt"] else "neither")
        )
        group = shifts.setdefault(key, Counter(rows=0, wins=0, losses=0))
        group["rows"] += 1
        group["wins"] += int(after["em"] > before["em"])
        group["losses"] += int(after["em"] < before["em"])
    summary = {}
    comparisons = {}
    for i, m in enumerate(MODES):
        fields = {k: np.asarray([r[k] for r in scores[m]]) for k in scores[m][0]}
        summary[m] = {
            "correct": int(fields["em"].sum()),
            "em": float(100 * fields["em"].mean()),
            "f1": float(100 * fields["f1"].mean()),
            "median_first_ms": float(np.median(fields["first"])),
            "median_ms": float(np.median(fields["ms"])),
            "p95_ms": float(np.percentile(fields["ms"], 95)),
            "mean_ids": float(fields["ids"].mean()),
            "under_500": int((fields["ms"] < 500).sum()),
            **{
                k: int(fields[k].sum())
                for k in ("limit", "opened", "source", "excerpt")
            },
        }
        for base in MODES[:i]:
            result = comparisons[f"{m}-{base}"] = {}
            for k in ("em", "f1", "excerpt"):
                diff = fields[k].astype(float) - np.array([r[k] for r in scores[base]])
                result[k] = {
                    "points": float(diff.mean() * 100),
                    "ci95": paired_interval(diff),
                    "wins": int((diff > 0).sum()),
                    "losses": int((diff < 0).sum()),
                }
    report = {
        "questions": len(prior),
        "weights": meta["sha256"],
        "modes": summary,
        "matched_baseline_ids": replay,
        "diagnostics": dict(
            checks,
            max_regret=max(regrets),
            mean_regret=float(np.mean(regrets)),
            question_delta=100 * float(np.mean(controls)),
            question_ci95=paired_interval(controls),
        ),
        "mix": meta["mix"],
        "paired": comparisons,
        "em_by_excerpt_change": shifts,
    }
    with args.output.open("x") as out:
        print(json.dumps(report, indent=2), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, extra in [
        ("reference", []),
        ("run", ["exe", "bundle", "decoder", "head"]),
        ("score", ["reference", "runs"]),
    ]:
        sub = subs.add_parser(name)
        sub.add_argument("--blend", type=Path)
        if "head" not in extra:
            sub.add_argument("--head", type=Path)
        for key in ["encoder", "model", "baseline", "output", *extra]:
            sub.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "reference":
        reference(args)
    elif args.command == "run":
        run(args)
    else:
        score(args)
