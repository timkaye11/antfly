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

"""Train and materialize vocabulary-head LoRA on the native Qwen4 NVFP4 decoder."""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

WIDTH = 2048
VOCAB = 248320
HEAD = "lm_head.weight"
A = "base_model.model.lm_head.lora_A.weight"
B = "base_model.model.lm_head.lora_B.weight"
# Rows are emitted by the native decoder at the position predicting the label.
ROW = np.dtype([("label", "<i4"), ("hidden", "<f4", (WIDTH,))])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def head_shard(model):
    name = read_json(model / "model.safetensors.index.json")["weight_map"][HEAD]
    if Path(name).name != name:
        raise ValueError("Expected a shard in the model directory")
    return model / name


def weight_identity(head):
    if head.dtype != torch.bfloat16 or head.shape != (VOCAB, WIDTH):
        raise ValueError("Expected the released Qwen4 BF16 vocabulary head")
    return hashlib.sha256(memoryview(head.view(torch.uint8).numpy())).hexdigest()


def features(path):
    if path.stat().st_size == 0 or path.stat().st_size % ROW.itemsize:
        raise ValueError(f"Incomplete training features in {path}")
    return np.memmap(path, mode="r", dtype=ROW)


def loss(rows, head, a, b):
    x = torch.from_numpy(rows["hidden"].copy()).to(device=head.device)
    y = torch.from_numpy(rows["label"].copy()).to(device=head.device, dtype=torch.long)
    logits = F.linear(x, head) + F.linear(F.linear(x, a), b)
    return F.cross_entropy(logits, y)


@torch.no_grad()
def evaluate(data, head, a, b, batch_size):
    total = 0.0
    for start in range(0, len(data), batch_size):
        rows = data[start : start + batch_size]
        total += loss(rows, head, a, b).item() * len(rows)
    value = total / len(data)
    if not math.isfinite(value):
        raise ValueError("Nonfinite supervised token loss")
    return value


def train(args, stage):
    if min(args.steps, args.rank, args.batch_size) < 1 or args.rank > WIDTH:
        raise ValueError("Expected positive steps, batch size and rank (at most 2048)")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Expected a positive finite learning rate")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with TemporaryDirectory(dir=stage.parent) as temp:
        temp = Path(temp)
        datasets = {"train": args.dataset}
        if args.eval_dataset:
            datasets["eval"] = args.eval_dataset
        cmd = [args.features_bin, args.model]
        for split, path in datasets.items():
            cmd.extend([path, temp / split])
        subprocess.run(cmd, check=True)
        data = {split: features(temp / split) for split in datasets}
        with safe_open(head_shard(args.model), framework="pt") as shard:
            base = shard.get_tensor(HEAD)
            digest = weight_identity(base)
            head = base.to(device="cuda", dtype=torch.float32)
        torch.set_float32_matmul_precision("highest")
        a = torch.empty((args.rank, WIDTH), device="cuda")
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        a.requires_grad_()
        b = torch.zeros((VOCAB, args.rank), device="cuda", requires_grad=True)
        optimizer = torch.optim.AdamW([a, b], lr=args.learning_rate, weight_decay=0)
        report = {
            "steps": args.steps,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "base_head_sha256": digest,
        }
        for split, rows in data.items():
            report[f"{split}_tokens"] = len(rows)
            report[f"{split}_nll_before"] = evaluate(rows, head, a, b, args.batch_size)
        # Each epoch visits every supervised token, including each turn-end label.
        step = 0
        while step < args.steps:
            order = rng.permutation(len(data["train"]))
            for start in range(0, len(order), args.batch_size):
                indices = order[start : start + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                nll = loss(data["train"][indices], head, a, b)
                nll.backward()
                torch.nn.utils.clip_grad_norm_(
                    [a, b], float("inf"), error_if_nonfinite=True
                )
                optimizer.step()
                step += 1
                if step == args.steps:
                    break
        for split, rows in data.items():
            report[f"{split}_nll_after"] = evaluate(rows, head, a, b, args.batch_size)
        weights = {A: a.detach().cpu(), B: b.detach().cpu()}
        save_file(weights, stage / "adapter_model.safetensors")
        restored = load_file(stage / "adapter_model.safetensors")
        if any(
            not torch.equal(value, restored[name]) for name, value in weights.items()
        ):
            raise ValueError("Adapter reload mismatch")
        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "inference_mode": True,
            "base_model_name_or_path": str(args.model.resolve()),
            "target_modules": ["lm_head"],
            "r": args.rank,
            "lora_alpha": args.rank,
            "lora_dropout": 0.0,
            "bias": "none",
        }
        (stage / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
        (stage / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


def merge(args, stage):
    """Copy the head shard, apply the low-rank update in row blocks, and keep the index."""
    shard = head_shard(args.model)
    cfg = read_json(args.adapter / "adapter_config.json")
    rank = cfg["r"]
    weights = load_file(args.adapter / "adapter_model.safetensors")
    if (
        cfg["peft_type"] != "LORA"
        or cfg["bias"] != "none"
        or cfg["target_modules"] != ["lm_head"]
        or any(
            cfg.get(key)
            for key in (
                "fan_in_fan_out",
                "use_rslora",
                "use_dora",
                "rank_pattern",
                "alpha_pattern",
                "modules_to_save",
            )
        )
        or type(rank) is not int
        or not 0 < rank <= WIDTH
        or cfg["lora_alpha"] != rank
        or set(weights) != {A, B}
        or weights[A].shape != (rank, WIDTH)
        or weights[B].shape != (VOCAB, rank)
    ):
        raise ValueError("Expected a Qwen4 vocabulary-head adapter from this trainer")
    if not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError("Nonfinite adapter weights")
    # Safetensors stores offsets relative to the end of the JSON header.
    with shard.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError("Invalid safetensors header length")
        meta = json.loads(f.read(size))[HEAD]
        start, end = meta["data_offsets"]
        if end - start != WIDTH * VOCAB * 2:
            raise ValueError("Invalid head byte range")
        offset = 8 + size + start
    with safe_open(shard, framework="pt") as f:
        base = f.get_tensor(HEAD)
        if (
            weight_identity(base)
            != read_json(args.adapter / "result.json")["base_head_sha256"]
        ):
            raise ValueError("Base head differs from the training checkpoint")
        output = stage / shard.name
        shutil.copyfile(shard, output)
        with output.open("r+b") as dst:
            dst.seek(offset)
            for first in range(0, VOCAB, 1024):
                rows = slice(first, first + 1024)
                updated = (
                    base[rows].float() + weights[B][rows] @ weights[A]
                ).bfloat16()
                if not torch.isfinite(updated).all():
                    raise ValueError("Nonfinite merged weights")
                dst.write(updated.view(torch.uint8).numpy().tobytes())

    for name in set(
        read_json(args.model / "model.safetensors.index.json")["weight_map"].values()
    ):
        if Path(name).name != name:
            raise ValueError("Invalid shard name")
        if name != shard.name:
            try:
                os.link(args.model / name, stage / name)
            except OSError:
                shutil.copyfile(args.model / name, stage / name)
    for path in args.model.iterdir():
        if (
            path.is_file()
            and not path.name.startswith(".")
            and path.suffix in {".json", ".jinja", ".model", ".txt"}
        ):
            shutil.copyfile(path, stage / path.name)
    compat = args.model / "tokenizer-compat"
    if compat.is_dir():
        shutil.copytree(compat, stage / compat.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser(
        "train", help="train a CUDA text adapter from chat JSONL"
    )
    trainer.add_argument("model", type=Path)
    trainer.add_argument("dataset", type=Path)
    trainer.add_argument("output", type=Path)
    trainer.add_argument("--eval-dataset", type=Path)
    trainer.add_argument(
        "--features-bin",
        type=Path,
        default=Path(__file__).resolve().parents[4]
        / "zig-out/bin/antfly-inference-qwen4-training-features",
    )
    trainer.add_argument("--rank", type=int, default=8)
    trainer.add_argument("--steps", type=int, default=32)
    trainer.add_argument(
        "--batch-size", type=int, default=16, help="supervised tokens per update"
    )
    trainer.add_argument("--learning-rate", type=float, default=0.001)
    trainer.add_argument("--seed", type=int, default=7)
    merger = commands.add_parser(
        "merge", help="materialize the adapter for Antfly inference"
    )
    merger.add_argument("model", type=Path)
    merger.add_argument("adapter", type=Path)
    merger.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output must be a new directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "output"
        stage.mkdir()
        (train if args.command == "train" else merge)(args, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
