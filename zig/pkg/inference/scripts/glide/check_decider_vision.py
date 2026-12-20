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

"""Independently differentiate the first Decider vision LoRA update from raw images."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from check_decider_publisher import match_precision, request
from check_readout_training import cross_entropy, records, training_records


def first_gradient(model, job, targets):
    from pplx_decider.model import left_pad

    # At initialization every B factor is zero, so all effective projections
    # are the unmodified checkpoint tensors. The reference uses no native
    # features, logits, input gradients, or training graph operations.
    weights = {}
    for name in targets:
        if not name.startswith("visual.") or not name.endswith(".weight"):
            raise ValueError("Expected a Decider vision projection")
        weights[name] = model.backbone.get_parameter(name).requires_grad_()
    labels = training_records(job, "train")[: job.get("batch_size", 8)]
    end = 0
    total = 0.0
    for row in records(job["train_file"]):
        if end == len(labels):
            break
        chunk = model.encoder.encode(request(row, job["train_file"]))
        inputs = {
            key: value.to(model.device)
            for key, value in left_pad([chunk], model.encoder.pad_id).items()
        }
        # Keep all questions in the forward, even across a minibatch boundary.
        selected = labels[end : end + len(chunk.markers)]
        hidden = model.backbone(**inputs, use_cache=False).last_hidden_state
        logits = model.readout(hidden[0, chunk.markers[: len(selected)]]).double()
        loss = cross_entropy(logits, selected, model.temperature) * (
            len(selected) / len(labels)
        )
        if row.get("image_paths"):
            loss.backward()
        total += float(loss.detach())
        end += len(selected)
    if end != len(labels) or not math.isfinite(total):
        raise ValueError("Invalid loss or marker count")
    if any(p.grad is None for p in weights.values()):
        raise ValueError("First batch needs images connected to every target")
    return total, {name: p.grad.detach().float().cpu() for name, p in weights.items()}


def compare(run, report, loss, gradients):
    step = load_file(run / "step-1.safetensors")
    initial = load_file(run / "initial.safetensors")
    scale = report["alpha"] / report["rank"]
    relative = {}
    cosine = {}

    def measure(name, ref):
        actual = step["grad." + name]
        if actual.shape != ref.shape or not 0 < ref.norm() < math.inf:
            raise ValueError(f"Missing or invalid reference gradient for {name}")
        if not 0 < actual.norm() < math.inf:
            raise ValueError(f"Missing or invalid native gradient for {name}")
        relative[name] = float((actual - ref).norm() / ref.norm())
        cosine[name] = float(
            torch.nn.functional.cosine_similarity(
                actual.flatten(), ref.flatten(), dim=0
            )
        )

    for name, ref in gradients.items():
        measure(name, ref)
        # B is zero at initialization, so dA vanishes and only dB drives
        # the first update. A rank-limited projection can change alignment.
        measure(name + ".lora_B", scale * (ref @ initial[name + ".lora_A"].T))
    print(
        json.dumps(
            {
                "reference_loss": loss,
                "native_loss": report["step_nll"][0],
                "relative_l2": relative,
                "cosine": cosine,
            }
        ),
        flush=True,
    )
    if not relative or not all(error <= 0.05 for error in relative.values()):
        raise ValueError("Vision gradient relative L2 exceeds 0.05")


def check(job, precision):
    from pplx_decider.model import Decider

    run = Path(job["output_dir"])
    report = json.loads((run / "report.json").read_text())
    if (
        report.get("target") != "vision"
        or not report.get("joint")
        or not job.get("capture_trajectory")
    ):
        raise ValueError("Expected a captured Decider vision LoRA run")
    targets = report["target_weights"]
    initial = load_file(run / "initial.safetensors")
    if any(torch.count_nonzero(initial[name + ".lora_B"]) for name in targets):
        raise ValueError("Expected zero initial LoRA B factors")
    model = Decider(Path(job["model_dir"]), fast=False)
    if precision == "matched":
        match_precision(model, job)
    compare(run, report, *first_gradient(model, job, targets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument(
        "--precision", choices=("publisher", "matched"), default="publisher"
    )
    args = parser.parse_args()
    check(json.loads(args.job.read_text()), args.precision)
