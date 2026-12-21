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
import filecmp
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


def prepare(model, directory, side, learning, *, cache_mib=0, timed=False):
    if not 256 <= side <= 1280 or side % 32:
        raise ValueError("Expected a multiple of 32 from 256 through 1280")
    if learning and side != 256:
        raise ValueError("The learning fixture uses 256-pixel tiles")
    if timed and not learning:
        raise ValueError("Use --timed with --learning to disable trajectory capture")
    if not 0 <= cache_mib < 2**32:
        raise ValueError("Invalid activation cache budget")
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
        "capture_trajectory": learning and not timed,
        "epochs": 3 if learning else 1,
    }
    if cache_mib:
        job["vision_cache_mib"] = cache_mib
    path = directory / "job.json"
    path.write_text(json.dumps(job, indent=2))
    return path


def compare_fp32(run, reference, capture=True):
    """Require identical optimizer states and outputs across FP32 schedules."""
    return _compare_runs(run, reference, capture, changing_eval=False)


def compare_eval_modes(run, reference):
    """Check the entire optimizer trajectory when only validation has changed."""
    return _compare_runs(run, reference, True, changing_eval=True)


def _compare_runs(run, reference, capture, *, changing_eval):
    current, control = [
        json.loads((path / "report.json").read_text()) for path in (run, reference)
    ]
    modes = (
        current.get("vision_eval", "training"),
        control.get("vision_eval", "training"),
    )
    if changing_eval:
        if modes != ("inference", "training") or current.get(
            "vision_cache_mib", 0
        ) != control.get("vision_cache_mib", 0):
            raise ValueError(
                "Expected inference and training evaluation with the same cache budget"
            )
    elif reference.samefile(run) or control.get("vision_cache_mib", 0):
        raise ValueError("Expected a separate uncached reference run")
    elif modes[0] != modes[1]:
        raise ValueError("Different vision evaluation modes")
    if control.get("projection_math") != "f32" or control.get("target") != "vision":
        raise ValueError("Expected an FP32 vision reference")
    fields = (
        "projection_math",
        "target",
        "target_weights",
        "rank",
        "alpha",
        "updates",
        "step_nll",
        "initial_train",
        "final_train",
    )
    if not changing_eval:
        fields += ("initial_eval", "final_eval")
    for field in fields:
        if current[field] != control[field]:
            raise ValueError(f"FP32 mismatch in {field}")
    if not current["updates"] or len(current["step_nll"]) != current["updates"]:
        raise ValueError("Incomplete FP32 training report")
    names = ["adapter_model.safetensors"]
    if capture:
        names.extend(["eval_logits.safetensors", "initial.safetensors"])
        names.extend(f"step-{i}.safetensors" for i in range(1, current["updates"] + 1))
    for directory in (run, reference):
        if {path.name for path in directory.glob("*.safetensors")} != set(names):
            raise ValueError("Unexpected or incomplete FP32 trajectory")
    if changing_eval:
        # This file is independently gated against a fresh merged CUDA reload.
        names.remove("eval_logits.safetensors")
    for name in names:
        if not filecmp.cmp(run / name, reference / name, shallow=False):
            raise ValueError(f"FP32 mismatch in {name}")
    return len(names)


def gpu_sample(processes, pid):
    """Return the trainer's bytes and whether another compute context was visible."""
    own = None
    shared = False
    for entry in processes:
        if entry.pid == pid:
            own = entry.usedGpuMemory
            if own is not None and not 0 <= own < 2**64 - 1:
                raise ValueError("Invalid NVML memory sample for the trainer")
        else:
            shared = True
    return own, shared


def measure(trainer, job, device=None, *, reference=None):
    """Record CUDA allocations and optionally sample memory and GPU sharing via NVML."""
    if device is not None:
        import pynvml as nvml

        nvml.nvmlInit()
    peak = samples = shared_samples = 0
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
                    own, shared = gpu_sample(
                        nvml.nvmlDeviceGetComputeRunningProcesses(handle), proc.pid
                    )
                    if own is not None:
                        peak = max(peak, own)
                        samples += 1
                        shared_samples += int(shared)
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
    config = json.loads(job.read_text())
    run = Path(config["output_dir"])
    report = json.loads((run / "report.json").read_text())
    if updates != report["updates"] or min(allocated, elapsed, updates) <= 0:
        raise ValueError("Invalid training measurement")
    result = dict(updates=updates, elapsed_ns=elapsed, cuda_peak_bytes=allocated)
    budget = config.get("vision_cache_mib", 0)
    if (
        report.get("vision_cache_mib", 0) != budget
        or not 0 <= report.get("vision_cache_peak_bytes", 0) <= budget * 2**20
    ):
        raise ValueError("Invalid activation cache measurement")
    if budget:
        result.update(
            {
                key: report[key]
                for key in (
                    "vision_cache_mib",
                    "vision_cache_peak_bytes",
                    "vision_prefix_hits",
                    "decoder_blocks_saved",
                )
            }
        )
    if reference is not None:
        result["identical_files"] = compare_fp32(
            run, reference, config["capture_trajectory"]
        )
    if device is not None:
        if not peak:
            raise ValueError(
                "No CUDA memory samples for this PID on the requested device"
            )
        result.update(
            nvml_peak_bytes=peak,
            nvml_samples=samples,
            nvml_shared_samples=shared_samples,
        )
    (job.parent / "measurement.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument(
        "--cache-mib", type=int, default=0, help="Extra FP32 activation payload per GPU"
    )
    parser.add_argument(
        "--timed",
        action="store_true",
        help="Disable trajectory capture for learning timings",
    )
    parser.add_argument(
        "--reference-run",
        type=Path,
        help="Compare with an uncached run with the same capture setting",
    )
    parser.add_argument("--nvml-device", type=int, help="Physical GPU index to sample")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--side", type=int, default=256)
    mode.add_argument(
        "--learning",
        action="store_true",
        help="Train on eight tiles and evaluate twelve unseen tiles",
    )
    args = parser.parse_args()
    job = prepare(
        args.model,
        args.output.resolve(),
        args.side,
        args.learning,
        cache_mib=args.cache_mib,
        timed=args.timed,
    )
    print(
        json.dumps(
            measure(
                args.trainer.resolve(),
                job,
                args.nvml_device,
                reference=args.reference_run,
            )
        )
    )
