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

"""GPU data-parallel equivalence on the real models (for the 2+-GPU VM; skipped
elsewhere): 8 optimizer steps of 128 examples with the frozen Gemma 4 E4B
decoder, the pooled EmbeddingGemma 2 store of a seeded enwiki subset and
reader dropout 0.1, on one GPU (micro-batch 8, accumulation 16) and on two
GPUs (micro-batch 8, accumulation 8). Losses must agree within 1e-3 and the
reader weights within 1e-4 norm-relative.

Assets come from ``$MEMORILLA_ASSET_ROOT`` (or the workstation defaults).
``$GEMMA_SOFT_GPU_EQUIVALENCE_DIR`` keeps the subset, store and runs (default:
a pytest temporary directory). The plain command form is in
docs/plans/memorilla-gemma-pair.md section 7.9.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import gemma_soft_memory
import pytest
import torch

HERE = Path(__file__).resolve().parent
SCRIPT = str(HERE / "gemma_soft_memory.py")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs two or more CUDA GPUs (run on the VM)",
)


def call(argv, devices, log):
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": devices,
        "PYTHONUNBUFFERED": "1",
    }
    with open(log, "w") as stream:
        done = subprocess.run(argv, env=env, stdout=stream, stderr=subprocess.STDOUT)
    assert done.returncode == 0, Path(log).read_text()[-4000:]


def test_one_and_two_gpu_training_match_on_the_real_models(tmp_path):
    assets = gemma_soft_memory.default_assets()
    work = Path(os.environ.get("GEMMA_SOFT_GPU_EQUIVALENCE_DIR") or tmp_path)
    work.mkdir(parents=True, exist_ok=True)
    data, store = work / "data", work / "store"
    python = sys.executable
    torchrun = str(Path(python).with_name("torchrun"))
    if not (data / "subset.json").exists():
        call(
            [
                python,
                SCRIPT,
                "subset",
                "--data-root",
                str(assets["data_root"]),
                "--splits",
                "enwiki/train,enwiki/validation",
                "--train-rows",
                "2048",
                "--eval-rows",
                "64",
                "--output",
                str(data),
            ],
            "",
            work / "subset.log",
        )
    if not (store / "store.json").exists():
        call(
            [
                python,
                SCRIPT,
                "precompute",
                "--data-root",
                str(data),
                "--vector-store",
                str(store),
                "--splits",
                "enwiki/train,enwiki/validation",
            ],
            "0",
            work / "precompute.log",
        )
    common = [
        SCRIPT,
        "train",
        "--recipe",
        "stage1",
        "--reader-streams",
        "pooled",
        "--reader-dropout",
        "0.1",
        "--data-root",
        str(data),
        "--vector-store",
        str(store),
        "--batch",
        "8",
        "--effective-batch",
        "128",
        "--max-steps",
        "8",
        "--eval-every",
        "8",
        "--save-every",
        "8",
        "--validation-slice",
        "64",
        "--skip-initial-eval",
        "--deterministic",
        "--allow-shared-gpu",
    ]
    runs = {}
    for gpus, devices in ((1, "0"), (2, "0,1")):
        output = work / f"run-{gpus}gpu"
        if not (output / "candidate.json").exists():
            call(
                [
                    torchrun,
                    "--standalone",
                    "--nproc_per_node",
                    str(gpus),
                    *common,
                    "--output",
                    str(output),
                ],
                devices,
                work / f"run-{gpus}gpu.log",
            )
        runs[gpus] = output
    report = gemma_soft_memory.compare_runs(runs[1], runs[2], 1e-3, 1e-4)
    (work / "equivalence.json").write_text(json.dumps(report, indent=2) + "\n")
    assert report["same_examples_and_cursor"] and report["steps"] == 8
    assert report["passed"], {k: v for k, v in report.items() if k != "losses"}
