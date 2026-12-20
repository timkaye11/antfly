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

"""Check dense Decider training against raw prompts run by the publisher's BF16 model."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from check_readout_training import cross_entropy, records, training_records


def request(row):
    questions = {}
    for i, q in enumerate(row["questions"]):
        kind = q.get("kind", "choice")
        item = {"type": kind, "instructions": q["instruction"]}
        if kind == "choice":
            item["criteria"] = {
                o["key"]: None if o["key"] == o["description"] else o["description"]
                for o in q["options"]
            }
        elif kind == "score":
            item["criteria"] = [o["description"] for o in q["options"]]
        elif kind != "noul":
            raise ValueError(kind)
        questions[str(i)] = item
    return {"state": row["text"], "questions": questions}


def identity(job):
    digest = hashlib.sha256()
    base = Path(job["model_dir"])
    # The publisher corrected the tokenizer after creating the shard manifest.
    for name in (
        "release-manifest.json",
        "config.json",
        "joint_config.json",
        "decision_config.json",
        "tokenizer.json",
        "readout.safetensors",
    ):
        with (base / name).open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    for split in ("train", "eval"):
        digest.update(hashlib.sha256(Path(job[split + "_file"]).read_bytes()).digest())
    return digest.hexdigest()


def capture(jobs, output):
    from pplx_decider.model import Decider

    model = Decider(Path(jobs[0]["model_dir"]), fast=False)
    trunk = model.backbone.language_model
    for job in jobs:
        if job["model_dir"] != jobs[0]["model_dir"]:
            raise ValueError("Capture one checkpoint per process")
        tensors = {}
        for split in ("train", "eval"):
            residual, hidden, logits = [], [], []
            for row in records(job[split + "_file"]):
                chunk = model.encoder.encode(request(row))

                def before_mlp(module, inputs):
                    residual.append(inputs[0][0, chunk.markers].float().cpu())

                def before_head(module, inputs):
                    hidden.append(inputs[0].float().cpu())

                with (
                    trunk.layers[-1].post_attention_layernorm.register_forward_pre_hook(
                        before_mlp
                    ),
                    model.readout.register_forward_pre_hook(before_head),
                ):
                    answers = model.reference_logits([chunk])[0]
                logits.extend(torch.tensor(scores) for scores in answers)
            tensors[split + "_residual"] = torch.cat(residual)
            tensors[split + "_hidden"] = torch.cat(hidden)
            tensors[split + "_logits"] = torch.nn.utils.rnn.pad_sequence(
                logits, batch_first=True
            )
        path = output / (identity(job) + ".safetensors")
        save_file(tensors, path)
        print(path, flush=True)


def adapter_tail(job, report, head):
    """Return the last MLP and decision head with differentiable FP32 adapters."""
    from safetensors import safe_open
    from torch.nn import functional as F
    from merge_reference import checkpoint_index, nf4_base

    base = Path(job["model_dir"])
    config = json.loads((base / "config.json").read_text())["text_config"]
    index = checkpoint_index(base)["weight_map"]
    gate, up, down = report["target_weights"]

    def load(name):
        with safe_open(base / index[name], framework="pt", device="cpu") as reader:
            return reader.get_tensor(name).float()

    def projection(name):
        weight = load(name)
        if job["method"] == "qlora":
            return nf4_base(weight).float()
        if report["projection_dtype"] == "f16":
            return weight.half().float()
        return weight

    weights = {name: projection(name) for name in (gate, up, down)}
    pre = 1 + load(gate.split(".mlp.")[0] + ".post_attention_layernorm.weight")
    final = 1 + load("language_model.norm.weight")
    scale = job["alpha"] / job["rank"]

    def norm(x, weight):
        return F.rms_norm(x, (weight.numel(),), weight, config["rms_norm_eps"])

    def forward(x, params):
        def project(values, name):
            a, b = (params[name + ".lora_" + suffix] for suffix in "AB")
            return F.linear(values, weights[name]) + scale * F.linear(
                F.linear(values, a), b
            )

        h = norm(x, pre)
        gated = F.silu(project(h, gate)) * project(h, up)
        return F.linear(norm(x + project(gated, down), final), head)

    return forward


def check(job, reference):
    if job["method"] not in ("lora", "readout"):
        raise ValueError(
            "The publisher backbone is dense. Use the NF4 trajectory replay for QLoRA."
        )
    base, run = Path(job["model_dir"]), Path(job["output_dir"])
    report = json.loads((run / "report.json").read_text())
    native = load_file(run / "features.safetensors")
    publisher = load_file(reference / (identity(job) + ".safetensors"))
    rows = {s: training_records(job, s) for s in ("train", "eval")}
    temp = json.loads((base / "decision_config.json").read_text())["temperature"]
    head = load_file(base / "readout.safetensors")["weight"].float()
    step = report["updates"]
    snapshot = load_file(run / f"step-{step}.safetensors")
    previous = load_file(run / f"step-{step - 1}.safetensors") if step > 1 else None
    if job["method"] == "readout":
        key = "hidden"

        def forward(x, p):
            return x @ p["weight"].T

        params = {"weight": previous["weight"] if previous else head}
        gradients = {"weight": snapshot["gradient"]}
        final = load_file(run / "readout.safetensors")
        initial = {"weight": head}
    else:
        key = "residual"
        forward = adapter_tail(job, report, head)
        initial = load_file(run / "initial.safetensors")
        params = {name: (previous or initial)[name] for name in initial}
        gradients = {name: snapshot["grad." + name] for name in initial}
        final = load_file(run / "adapter_model.safetensors")

    # The final optimizer batch may contain only part of a joint request.
    n = len(rows["train"])
    start = (n - 1) // job["batch_size"] * job["batch_size"]

    def gradient_error(features):
        weights = {
            name: value.detach().requires_grad_() for name, value in params.items()
        }
        scores = forward(features[start:], weights)
        cross_entropy(scores.double(), rows["train"][start:], temp).backward()
        relative = {}
        for name, p in weights.items():
            delta = (p.grad - gradients[name]).norm()
            relative[name] = float(delta / p.grad.norm().clamp_min(1e-12))
            if not torch.isfinite(delta):
                raise ValueError(f"Non-finite gradient for {name}")
        return relative

    # Change only the backbone features. Both checks start from the same
    # pre-update parameters, label distribution and temperature.
    relative = gradient_error(publisher["train_" + key])
    control = gradient_error(native["train"])
    summary = {
        "max_gradient_relative_l2": max(relative.values()),
        "same_features_gradient_relative_l2": max(control.values()),
    }
    for stage in ("initial", "final"):
        errors, flips = [], 0
        for split in rows:
            x = publisher[split + "_" + key]
            raw = (
                publisher[split + "_logits"]
                if stage == "initial"
                else forward(x, final)
            )
            actual = forward(native[split], initial if stage == "initial" else final)
            for ref, got, row in zip(raw, actual, rows[split], strict=True):
                width = len(row["options"])
                want, have = [
                    (v[:width].double() / temp).softmax(0) for v in (ref, got)
                ]
                error = (want - have).abs().max()
                if not torch.isfinite(error):
                    raise ValueError("Non-finite decision probability")
                errors.append(float(error))
                flips += int(want.argmax() != have.argmax())
        summary[stage] = dict(rows=len(errors), flips=flips, max_dprob=max(errors))
    print(json.dumps(summary), flush=True)
    if not all(v <= 0.05 for v in control.values()):
        raise ValueError(f"Gradient control relative L2 exceeds 0.05: {control}")
    if not all(v <= 0.05 for v in relative.values()):
        raise ValueError(f"Publisher gradient relative L2 exceeds 0.05: {relative}")
    for stage in ("initial", "final"):
        if summary[stage]["flips"] or not summary[stage]["max_dprob"] <= 0.05:
            raise ValueError(f"Publisher probability or winner mismatch at {stage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "check"))
    parser.add_argument("reference", type=Path)
    parser.add_argument("jobs", type=Path, nargs="+")
    args = parser.parse_args()
    jobs = [json.loads(path.read_text()) for path in args.jobs]
    if args.action == "capture":
        args.reference.mkdir(exist_ok=True, parents=True)
        capture(jobs, args.reference)
    else:
        for job in jobs:
            check(job, args.reference)
