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

"""Generate balanced image-only Decider fixtures and measure one CUDA job per process."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path


def tile(path, side, pair, label):
    """The two members of a pair differ only by a red/blue channel swap."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (side, side), (235, 235, 235))
    draw = ImageDraw.Draw(image)
    rgb = (185 + 7 * pair, 38 + 3 * pair, 41 + 5 * pair)
    margin = side * (pair + 2) // 64
    box = (margin, margin, side - margin - 1, side - margin - 1)
    draw.rounded_rectangle(
        box, radius=side // (5 + pair), fill=rgb[::-1] if label else rgb
    )
    image.save(path)


def prepare(model, directory, side, learning):
    if not 256 <= side <= 1280 or side % 32:
        raise ValueError("Expected a multiple of 32 from 256 through 1280")
    if learning and side != 256:
        raise ValueError("The learning fixture uses 256-pixel tiles")
    directory = directory.resolve()
    directory.mkdir(parents=True)
    for split, first, count in [("train", 0, 8), ("eval", 4, 12)]:
        with (directory / f"{split}.jsonl").open("x") as out:
            for row in range(count if learning else 1):
                pair = first + row // 2
                index = row % 2
                label = (index + pair) % 2
                path = directory / f"{split}-{pair}-{index}.png"
                tile(path, side, pair, label)
                question = {
                    "instruction": "Which processing lane should this tile use?",
                    "options": [{"key": k, "description": "Lane " + k} for k in "AB"],
                    "target": label,
                }
                print(
                    json.dumps({"image_paths": [path.name], "questions": [question]}),
                    file=out,
                )
    job = {
        "model_dir": str(model.resolve()),
        "train_file": str(directory / "train.jsonl"),
        "eval_file": str(directory / "eval.jsonl"),
        "output_dir": str(directory / "run"),
        "method": "lora",
        "target": "vision",
        "batch_size": 2 if learning else 1,
        "rank": 8,
        "alpha": 16,
        "learning_rate": 0.001,
        "capture_trajectory": learning,
        "epochs": 3 if learning else 1,
    }
    path = directory / "job.json"
    path.write_text(json.dumps(job, indent=2))
    return path


def measure(trainer, job, device=None):
    """Record the CUDA allocation ledger and optionally sample the trainer PID via NVML."""
    if device is not None:
        import pynvml as nvml

        nvml.nvmlInit()
    peak = samples = 0
    try:
        if device is not None:
            handle = nvml.nvmlDeviceGetHandleByIndex(device)
        log = job.parent / "train.log"
        with (
            log.open("x") as out,
            subprocess.Popen(
                [trainer, job],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, ANTFLY_TRAIN_WINDOW="1"),
            ) as proc,
        ):
            if device is not None:
                while proc.poll() is None:
                    for entry in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                        if entry.pid == proc.pid and entry.usedGpuMemory is not None:
                            peak = max(peak, entry.usedGpuMemory)
                            samples += 1
                    time.sleep(0.05)
            if proc.wait():
                raise RuntimeError(f"Training failed. See {log}")
    finally:
        if device is not None:
            nvml.nvmlShutdown()
    matches = re.findall(
        r"training_window updates=(\d+) elapsed_ns=(\d+) peak_bytes=(\d+)",
        log.read_text(),
    )
    if len(matches) != 1:
        raise ValueError("Expected one training window")
    updates, elapsed, allocated = map(int, matches[0])
    report = json.loads(
        (Path(json.loads(job.read_text())["output_dir"]) / "report.json").read_text()
    )
    if updates != report["updates"] or min(allocated, elapsed, updates) <= 0:
        raise ValueError("Invalid training measurement")
    result = dict(updates=updates, elapsed_ns=elapsed, cuda_peak_bytes=allocated)
    if device is not None:
        if not peak:
            raise ValueError(
                "No CUDA memory samples for this PID on the requested device"
            )
        result.update(nvml_peak_bytes=peak, nvml_samples=samples)
    (job.parent / "measurement.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--nvml-device", type=int, help="Physical GPU index to sample")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--side", type=int, default=256)
    mode.add_argument(
        "--learning",
        action="store_true",
        help="Train on eight tiles and evaluate twelve unseen tiles",
    )
    args = parser.parse_args()
    job = prepare(args.model, args.output.resolve(), args.side, args.learning)
    print(json.dumps(measure(args.trainer.resolve(), job, args.nvml_device)))
