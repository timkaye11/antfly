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

"""Development-only calibration of window and frozen span scores."""

import argparse
import json
from pathlib import Path

import gemma_window_rank as rank
import torch


def span_scores(start, end):
    """Log mass of complete, legal spans within each candidate window."""

    def windows(logits):
        return (
            logits[:, 1:].reshape(-1, 2, rank.SIZE).unfold(-1, rank.WIDTH, rank.STRIDE)
        )

    scores = windows(start).unsqueeze(-1) + windows(end).unsqueeze(-2)
    i = torch.arange(rank.WIDTH, device=start.device)
    legal = ((i[None, :] - i[:, None]) >= 0) & (
        (i[None, :] - i[:, None]) < rank.copy.MAX_SPAN
    )
    return scores.masked_fill(~legal, -torch.inf).logsumexp((-2, -1)).flatten(1)


def frozen_scores(old, x):
    mask = torch.ones(len(x), 512, dtype=torch.bool, device=x.device)
    segments = (torch.arange(512, device=x.device) // 256).expand(len(x), -1)
    s, e, _ = old(x.flatten(1, 2), mask, segments)
    return span_scores(s, e)


@torch.inference_mode()
def development(args):
    meta = json.loads((args.model / "window.json").read_text())
    weights = args.model / "window.safetensors"
    if (
        rank.copy.digest(weights) != meta["sha256"]
        or rank.copy.digest(args.sample) != meta["sample_sha256"]
    ):
        raise ValueError("wrong training set or weights")
    rows = list(rank.read_jsonl(args.sample))
    old, _ = rank.copy.load_head(args.head, args.encoder)
    net = rank.WindowRanker().eval()
    net.load_state_dict(rank.load_file(weights))
    manifest = json.loads((args.cache / "manifest.json").read_text())
    if (
        manifest["data"] != meta["sample_sha256"]
        or manifest["encoder"] != meta["encoder_sha256"]
        or manifest["tokenizer"] != meta["tokenizer_sha256"]
        or manifest["encoder"] != rank.copy.digest(args.encoder / "model.safetensors")
        or manifest["tokenizer"] != rank.copy.digest(args.encoder / "tokenizer.model")
    ):
        raise ValueError("wrong cache or encoder")
    span, window, labels = [], [], []
    for i in range(0, len(rows), 256):
        idx = [j for j, r in enumerate(rows[i : i + 256]) if r["split"] == "dev"]
        if not idx:
            continue
        path = args.cache / f"{i:05d}.safetensors"
        if rank.copy.digest(path) != manifest["shards"][path.name]:
            raise ValueError("feature hash mismatch")
        x = rank.load_file(path)["x"][idx].float()
        span.append(frozen_scores(old, x))
        window.append(net(x))
        labels.extend(rows[i + j]["labels"] for j in idx)
    if len(labels) != meta["dev"] or len(labels) < 5:
        raise ValueError("expected at least five development examples")
    report = calibrate(
        torch.cat(span).double().numpy(), torch.cat(window).double().numpy(), labels
    )
    report.update(
        window_sha256=meta["sha256"],
        head_sha256=rank.copy.digest(args.head / "span-head.safetensors"),
        sample_sha256=meta["sample_sha256"],
    )
    with args.output.open("x") as out:
        print(json.dumps(report, indent=2), file=out)


def calibrate(a, b, labels):
    import numpy as np

    labels = np.asarray(labels, dtype=bool)
    if not (
        a.shape == b.shape == labels.shape
        and np.isfinite(a).all()
        and np.isfinite(b).all()
    ):
        raise ValueError("invalid development logits")
    # Fixed grid. Ties prefer the simpler window-only predictor.
    alpha = np.arange(11) / 10
    winners = np.stack([(w * a + (1 - w) * b).argmax(1) for w in alpha])
    correct = labels[np.arange(len(labels)), winners]
    folds = np.random.default_rng(rank.SEED).permutation(len(labels)) % 5
    selected = []
    oof = np.zeros(len(labels), bool)
    for k in range(5):
        test = folds == k
        best = correct[:, ~test].sum(1).argmax()
        selected.append(float(alpha[best]))
        oof[test] = correct[best, test]
    best = correct.sum(1).argmax()
    return {
        "dev": len(labels),
        "grid_hits": correct.sum(1).tolist(),
        "span_weight": float(alpha[best]),
        "fold_weights": selected,
        "heldout_hits": int(oof.sum()),
        "wins": int((oof & ~correct[0]).sum()),
        "losses": int((~oof & correct[0]).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("sample", "output", "model", "encoder", "head", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    development(parser.parse_args())
