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

"""Rank literal evidence windows in two fixed-length, question-conditioned passages."""

import argparse
import hashlib
import json
import math
import random
import re
import string
from collections import Counter
from pathlib import Path

import gemma_span_copy as copy
import torch
from gemma_native_qa import read_jsonl
from safetensors.torch import load_file, save_file

SEED = 23
SIZE = 256
WIDTH = 32
STRIDE = 8
STARTS = range(0, SIZE - WIDTH + 1, STRIDE)
DELETE = str.maketrans("", "", string.punctuation)


def normalize(text):
    return " ".join(
        re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(DELETE)).split()
    )


def question_key(text):
    return " ".join(text.casefold().split())


def contains(text, target):
    return bool(target) and f" {target} " in f" {normalize(text)} "


def labels(tok, pair, target):
    return [
        contains(tok.decode(ids[i : i + WIDTH]), target) for ids in pair for i in STARTS
    ]


def lexical_pair(tok, q, ids):
    """Retrieve within a training collection, without reading its answer."""
    words = set(tok.encode(q)) - {tok.piece_to_id("▁")}
    candidates = []
    freq = Counter()
    for start in range(0, len(ids) - SIZE + 1, SIZE):
        block = ids[start : start + SIZE]
        if any(
            t < 107 or t in (255999, 256000) or 258880 <= t <= 258884 for t in block
        ):
            continue
        match = words.intersection(block)
        candidates.append((block, match))
        freq.update(match)
    if len(candidates) < 2:
        return None
    weights = {
        t: math.log1p((len(candidates) - n + 0.5) / (n + 0.5)) for t, n in freq.items()
    }
    candidates.sort(key=lambda pair: -sum(weights[t] for t in sorted(pair[1])))
    result = []
    seen = set()
    for block, _ in candidates:
        text = tok.decode(block)
        if text not in seen and tok.encode(text) == block:
            result.append(block)
            seen.add(text)
            if len(result) == 2:
                return result
    return None


def prepare(args):
    import pyarrow.parquet as pq

    tok = copy.tokenizer(args.encoder)
    rng = random.Random(SEED)
    questions = set()
    sources = set()
    for item in read_jsonl(args.exclude):
        questions.add(question_key(item["question"]))
        sources.add(item["source_hash"])
    # Set aside whole questions and source collections before selecting
    # checkpoints. The validation questions never supply training labels.
    files = sorted((args.data / "triviaqa").glob("train-*.parquet"))
    rng.shuffle(files)
    target = args.train + args.dev
    split = ["train"] * args.train + ["dev"] * args.dev
    rng.shuffle(split)
    total = 0
    hits = Counter()
    with args.output.open("x") as f:
        for path in files:
            table = pq.ParquetFile(path)
            for batch in table.iter_batches(
                96, columns=["question", "answer", "documents"]
            ):
                rows = []
                for r in batch.to_pylist():
                    q = r["question"].strip()
                    if (
                        not q
                        or question_key(q) in questions
                        or len(tok.encode(q)) > 235
                    ):
                        continue
                    source = "\n\n".join(r["documents"])
                    key = hashlib.sha256(source.encode()).hexdigest()
                    if (
                        key in sources
                        or len(source) < SIZE * 2
                        or not normalize(r["answer"])
                    ):
                        continue
                    rows.append((q, r["answer"], key, source))
                if not rows:
                    continue
                tokens = tok.encode([r[3] for r in rows], num_threads=6)
                for (q, answer, key, _), ids in zip(rows, tokens, strict=True):
                    if key in sources or question_key(q) in questions:
                        continue
                    pair = lexical_pair(tok, q, ids)
                    if not pair:
                        continue
                    y = labels(tok, pair, normalize(answer))
                    sources.add(key)
                    questions.add(question_key(q))
                    part = split[total]
                    record = {
                        "split": part,
                        "question": q,
                        "source_hash": key,
                        "pair": pair,
                        "labels": y,
                    }
                    print(json.dumps(record), file=f)
                    hits[part] += int(any(y))
                    total += 1
                    if total % 256 == 0:
                        print(total, dict(hits), flush=True)
                        f.flush()
                    if total == target:
                        return
    raise ValueError("insufficient training collections")


@torch.inference_mode()
def cache(args):
    tok = copy.tokenizer(args.encoder)
    rows = list(read_jsonl(args.sample))
    if len(rows) != args.train + args.dev:
        raise ValueError("incomplete sample")
    args.output.mkdir(exist_ok=False)
    model = copy.encoder(args.encoder)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = {
        "data": copy.digest(args.sample),
        "encoder": copy.digest(args.encoder / "model.safetensors"),
        "tokenizer": copy.digest(args.encoder / "tokenizer.model"),
        "shards": {},
    }
    for i in range(0, len(rows), 256):
        shard = rows[i : i + 256]
        layouts = [(copy.prefix(tok, r["question"]), r["pair"]) for r in shard]
        features = copy.features(model, tok, layouts, 48, dual=True).reshape(
            len(shard), 2, SIZE, 1024
        )
        if not torch.isfinite(features).all():
            raise ValueError("non-finite states")
        path = args.output / f"{i:05d}.safetensors"
        save_file({"x": features}, path)
        manifest["shards"][path.name] = copy.digest(path)
        print("cached", i + len(shard), flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))


class WindowRanker(torch.nn.Module):
    """Token salience plus average local support, shared by both passages."""

    def __init__(self):
        super().__init__()
        self.project = torch.nn.Linear(1024, 128)
        self.out = torch.nn.Linear(128, 2)
        self.first_bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        h = torch.nn.functional.gelu(self.project(x))
        y = self.out(
            torch.nn.functional.dropout(h, p=0.20, training=self.training)
        ).float()
        windows = y.unfold(2, WIDTH, STRIDE)
        scores = windows[..., 0, :].logsumexp(-1) + windows[..., 1, :].mean(-1)
        return torch.cat((scores[:, 0] + self.first_bias, scores[:, 1]), dim=-1)

    @torch.no_grad()
    def export(self, mean, std):
        model = WindowRanker()
        model.load_state_dict(self.state_dict())
        model.project.weight.div_(std.cpu())
        model.project.bias.sub_(model.project.weight @ mean.cpu())
        return model.eval()


def objective(scores, labels):
    # Multiple matching windows are valid. The extra class is no supporting
    # window (zero logit). Negative pairs therefore still train the scorer.
    scores = torch.nn.functional.pad(scores, (0, 1))
    valid = torch.cat((labels, ~labels.any(dim=1, keepdim=True)), dim=1)
    return (
        scores.logsumexp(1) - scores.masked_fill(~valid, -torch.inf).logsumexp(1)
    ).mean()


def training_data(args):
    meta = json.loads((args.cache / "manifest.json").read_text())
    if meta["data"] != copy.digest(args.sample):
        raise ValueError("wrong cache sample")
    rows = list(read_jsonl(args.sample))
    n = len(rows)
    if (
        len({question_key(r["question"]) for r in rows}) != n
        or len({r["source_hash"] for r in rows}) != n
    ):
        raise ValueError("overlapping examples")
    x = torch.empty((n, 2, SIZE, 1024), device="cuda", dtype=torch.float16)
    for i in range(0, n, 256):
        path = args.cache / f"{i:05d}.safetensors"
        if meta["shards"][path.name] != copy.digest(path):
            raise ValueError("corrupt features")
        features = load_file(path)["x"]
        if features.shape != x[i : i + 256].shape:
            raise ValueError("wrong feature shape")
        x[i : i + 256].copy_(features)
    y = torch.tensor([r["labels"] for r in rows], device=x.device, dtype=torch.bool)
    if y.shape != (n, 2 * len(STARTS)):
        raise ValueError("wrong target shape")
    indices = {
        k: torch.tensor(
            [i for i, r in enumerate(rows) if r["split"] == k], device=x.device
        )
        for k in ("train", "dev")
    }
    if sum(map(len, indices.values())) != n or min(map(len, indices.values())) == 0:
        raise ValueError("invalid splits")
    return meta, x, y, indices["train"], indices["dev"]


def fit(args):
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    meta, x, y, train, dev = training_data(args)
    args.output.mkdir(exist_ok=False)
    # The fixed normalizer is absorbed into the projection at export.
    std, mean = torch.std_mean(x[train[:256]].float(), dim=(0, 1, 2))
    std = std.clamp_min(0.005)
    model = WindowRanker().cuda()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.project.parameters()},
            {"params": model.out.parameters()},
            {"params": [model.first_bias], "lr": 0.01},
        ],
        lr=0.0015,
        weight_decay=0.02,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=0.00012
    )
    best = None
    history = []
    report = {
        "schema": "antfly.gemmarilla.window-rank.v1",
        "seed": SEED,
        "encoder_sha256": meta["encoder"],
        "tokenizer_sha256": meta["tokenizer"],
        "sample_sha256": meta["data"],
        "train": len(train),
        "dev": len(dev),
        "train_supported": int(y[train].any(1).sum()),
        "dev_supported": int(y[dev].any(1).sum()),
        "selection": "most dev questions with reference in selected window, then lower dev loss, then earlier epoch",
        "history": history,
    }
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        for idx in train[torch.randperm(len(train), device=x.device)].split(64):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model((x[idx].float() - mean) / std)
            loss = objective(scores, y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        model.eval()
        with torch.no_grad():
            scores = torch.cat(
                [model((x[idx].float() - mean) / std) for idx in dev.split(64)]
            )
            dev_loss = float(objective(scores, y[dev]))
            if not math.isfinite(dev_loss):
                raise ValueError("nonfinite loss")
            hits = int(y[dev].gather(1, scores.argmax(1, keepdim=True)).sum())
            stats = {
                "epoch": epoch,
                "train_loss": total / len(train),
                "dev_loss": dev_loss,
                "dev_hits": hits,
                "rank_bias": model.first_bias.item(),
            }
            history.append(stats)
            print(json.dumps(stats), flush=True)
            key = hits, -dev_loss
            if best is None or key > best:
                best = key
                folded = model.export(mean, std)
                replay = torch.cat(
                    [folded.cuda()(x[idx].float()) for idx in dev.split(64)]
                )
                torch.testing.assert_close(scores, replay, atol=0.0002, rtol=0.0001)
                if not torch.equal(scores.argmax(1), replay.argmax(1)):
                    raise ValueError("export changed window")
                report["selected"] = epoch
                save_file(folded.cpu().state_dict(), args.output / "window.safetensors")
    report["sha256"] = copy.digest(args.output / "window.safetensors")
    (args.output / "window.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name, fn, inputs in [
        ("prepare", prepare, ["data", "encoder", "exclude"]),
        ("cache", cache, ["encoder", "sample"]),
        ("fit", fit, ["sample", "cache"]),
    ]:
        sub = commands.add_parser(name)
        sub.set_defaults(fn=fn)
        for key in [*inputs, "output"]:
            sub.add_argument("--" + key, type=Path, required=True)
        if name != "fit":
            sub.add_argument("--train", type=int, default=8192)
            sub.add_argument("--dev", type=int, default=768)
        else:
            sub.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if any(v < 1 for k, v in vars(args).items() if k in ("epochs", "train", "dev")):
        parser.error("counts must be positive")
    args.fn(args)
