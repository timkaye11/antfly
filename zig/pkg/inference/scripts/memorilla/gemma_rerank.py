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

"""Rerank five literal spans per passage with the frozen dual-layer proposal head."""

import argparse
import json
from pathlib import Path

import gemma_semantic as sem
import torch
from gemma_semantic import copy, ev, study

K = 5


def replay(args, tok):
    """Replay retrieval without accessing labels, recomputing incomplete rankings."""
    embedder = None
    for split in ("train", "dev", "validation", "audit", "paired", "dispatch"):
        rows, _ = sem.load(args.cache, split, args.study / "dual")
        missing = [r for r in rows if len(r["proposals"]) < min(2, len(r["documents"]))]
        if missing and embedder is None:
            embedder = ev.store.OfficialEmbedder.load(args.encoder, device="cuda")
        fallback = iter(study.pool(embedder, missing) if missing else [])
        examples = []
        for r in rows:
            ps = r.pop("proposals")
            n = len(r["documents"])
            if len(ps) < min(2, n):
                x = next(fallback)
            else:
                x = torch.full((n + 1, 1), -2.0, dtype=torch.float64)
                x[0] = 1.0
                for p in ps:
                    x[1 + p["doc"]] = p["similarity"]
            examples.append((r, x))
        print(split, "retrieval recomputed", len(missing), flush=True)
        yield split, examples


SCHEMA = "antfly.gemmarilla.rerank.v1"
MODES = ("confidence", "semantic")


def matrix(rows, hidden, labels=False):
    x, indices, y, categories = sem.matrix(rows, hidden, labels=labels)
    proposals = {p["index"]: p for r in rows for p in r["proposals"]}
    extra = torch.tensor([[proposals[i]["rank"], proposals[i]["gap"]] for i in indices])
    return torch.cat([x[:, :13], extra, x[:, 13:]], dim=1), indices, y, categories


def winners(options):
    """Overlapping alternatives in one passage compete. Distinct passages can disagree."""
    best = {}
    for p in options:
        if ev.short_answer(p, "supported")[0] is not None:
            best.setdefault(p["doc"], p)
    return list(best.values())


def load(args, split):
    manifest = json.loads((args.work / "manifest.json").read_text())
    if manifest.get("top_k") != K:
        raise ValueError("wrong proposal count")
    return sem.load(args.work, split, args.study / "dual")


def fit(args):
    from safetensors.torch import save_file

    rows, h = load(args, "train")
    train = matrix(rows, h, True)
    dev, h = load(args, "dev")
    held = matrix(dev, h)
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    meta = {
        "schema": SCHEMA,
        "top_k": K,
        "head": copy.digest(args.study / "dual/span-head.safetensors"),
        "cache": copy.digest(args.work / "manifest.json"),
        "profiles": {},
        "seed": sem.SEED,
    }
    for mode in MODES:
        model = sem.learn(mode, train, extra=2)
        ranked = [winners(x) for x in sem.rank(dev, held, model)]
        calibration = sem.calibrate(dev, ranked)
        dest = out / f"{mode}.safetensors"
        save_file(model.state_dict(), dest)
        meta["profiles"][mode] = {**calibration, "hash": copy.digest(dest)}
        print(mode, calibration, flush=True)
    meta["selected"] = max(
        MODES, key=lambda k: meta["profiles"][k]["hits"] - meta["profiles"][k]["wrong"]
    )
    (out / "freeze.json").write_text(json.dumps(meta, indent=2) + "\n")


def restore(args):
    from safetensors.torch import load_file

    meta = json.loads((args.output / "freeze.json").read_text())
    if (
        meta["schema"] != SCHEMA
        or meta["top_k"] != K
        or meta["head"] != copy.digest(args.study / "dual/span-head.safetensors")
    ):
        raise ValueError("wrong head or reranker")
    nets = {}
    for mode in MODES:
        path = args.output / f"{mode}.safetensors"
        spec = meta["profiles"][mode]
        if copy.digest(path) != spec["hash"] or not -5 <= spec["threshold"] <= 10:
            raise ValueError("invalid fitted reranker")
        net = sem.Verifier(mode, extra=2)
        net.load_state_dict(load_file(path))
        nets[mode] = (net.eval(), spec["threshold"])
    return meta, nets


@torch.inference_mode()
def evaluate(args):
    meta, nets = restore(args)
    if meta["cache"] != copy.digest(args.work / "manifest.json"):
        raise ValueError("wrong reranker cache")
    summary = {}
    for split in ("validation", "audit", "paired", "dispatch"):
        rows, h = load(args, split)
        features = matrix(rows, h)
        scores = {k: sem.rank(rows, features, net) for k, (net, _) in nets.items()}
        baseline = study.read_rows(args.baseline / f"{split}.jsonl")
        records = []
        groups = {}
        eligible = hits = reranked = 0
        for i, (r, b) in enumerate(zip(rows, baseline, strict=True)):
            fields = {k: r[k] for k in ("name", "kind", "source", "answer")}
            if any(b[k] != v for k, v in fields.items()):
                raise ValueError("baseline row mismatch")
            predictions = {m: b["predictions"][m] for m in MODES}
            for m, (_, threshold) in nets.items():
                opts = winners(scores[m][i])
                predictions["multi_" + m] = sem.decision(opts, threshold)[0]
            record = {**fields, "predictions": predictions}
            records.append(record)
            group = r["kind"]
            if group == "original":
                group = "present" if r["answer"] is not None else "missing"
                groups.setdefault(r["source"], []).append(record)
                ranked = scores[meta["selected"]][i]
                eligible += any(
                    ev.correct(r, p["answer"])
                    and ev.short_answer(p, "supported")[0] is not None
                    for p in ranked
                )
                first = winners(ranked)
                hits += bool(first and ev.correct(r, first[0]["answer"]))
                reranked += bool(
                    first
                    and first[0]["rank"] > 1
                    and ev.correct(r, predictions["multi_" + meta["selected"]])
                )
            groups.setdefault(group, []).append(record)
        study.write_rows(args.output / f"{split}.jsonl", records)
        result = {k: sem.stats(v) for k, v in groups.items()}
        if split in ("validation", "audit"):
            result["opportunity"] = {
                "eligible": eligible,
                "ungated_correct": hits,
                "correct_from_lower_ranks": reranked,
            }
            result["paired"] = sem.paired(
                groups["present"], "multi_" + meta["selected"], MODES
            )
        print(split, result["present"], flush=True)
        summary[split] = result
    (args.output / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


@torch.inference_mode()
def extract(row, tok, embedder, head, profile):
    hidden = []

    def capture(p, states, s, e):
        p["index"] = len(hidden)
        hidden.append(sem.representation(p, states, s, e))

    xs = study.pool(embedder, [row])
    proposals = next(
        ev.propose(tok, embedder.text_model, head, [row], xs, capture=capture, top_k=K)
    )
    if not any(ev.valid(row, p) for p in proposals):
        return {"answer": "UNKNOWN", "reason": "fragment"}
    rows = [{**row, "proposals": proposals}]
    net, threshold = profile
    options = winners(sem.rank(rows, matrix(rows, torch.stack(hidden)), net)[0])
    answer, reason = sem.decision(options, threshold)
    result = {"answer": answer or "UNKNOWN", "reason": reason, "threshold": threshold}
    if answer:
        result["evidence"] = {
            k: options[0][k] for k in ("doc", "rank", "start", "end", "offset", "score")
        }
    return result


def ask(args):
    import time

    meta, nets = restore(args)
    head, _ = copy.load_head(args.study / "dual", args.encoder)
    tok = copy.tokenizer(args.encoder)
    torch.backends.cuda.matmul.allow_tf32 = False
    embedder = ev.store.OfficialEmbedder.load(args.encoder, device="cuda")
    head.cuda()
    row = {"documents": args.documents, "question": args.question}
    times = []
    for _ in range(args.repeat):
        t = time.perf_counter()
        result = extract(row, tok, embedder, head, nets[meta["selected"]])
        times.append(round((time.perf_counter() - t) * 1000, 3))
    print(
        json.dumps(
            {**result, "profile": meta["selected"], "ms": times}, ensure_ascii=False
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="cmd", required=True)
    for cmd, paths in {
        "collect": ["work", "cache", "encoder"],
        "fit": ["work", "output"],
        "evaluate": ["work", "output", "baseline"],
        "ask": ["encoder", "output"],
    }.items():
        sub = cmds.add_parser(cmd)
        for arg in ["study", *paths]:
            sub.add_argument("--" + arg, type=Path, required=True)
        if cmd == "ask":
            sub.add_argument("--repeat", type=int, default=1)
            sub.add_argument("question")
            sub.add_argument("documents", nargs="+")
    args = p.parse_args()
    if getattr(args, "repeat", 1) < 1:
        p.error("repeat must be positive")
    if args.cmd == "collect":
        sem.collect(args, top_k=K, examples_by_split=replay)
    else:
        {"fit": fit, "evaluate": evaluate, "ask": ask}[args.cmd](args)


if __name__ == "__main__":
    main()
