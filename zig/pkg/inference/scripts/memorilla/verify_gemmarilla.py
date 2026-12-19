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

"""Compare the native reader with every exported H100 BF16 memory row."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def verify(exe, bundle, reference, work, *, cuda=False):
    command = [exe] + (["--cuda"] if cuda else [])
    config = json.loads((bundle / "config.json").read_text())
    total = 0
    for task, variant in config["task_readers"].items():
        if task == "enwiki":
            continue
        root = reference / task
        manifest = json.loads((root / "cases.json").read_text())
        assert manifest["benchmark"] == task
        assert manifest["document_width"] == 768 and manifest["memory_width"] == 2560
        cases = manifest["cases"]
        assert len(cases) == 40

        def read(name, width, root=root, manifest=manifest):
            path = root / name
            with path.open("rb") as f:
                assert (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    == manifest["files"][name]["sha256"]
                )
            return np.fromfile(path, dtype="<f4").reshape(-1, width)

        docs = read("vectors.f32", 768)
        queries = read("questions.f32", 768)
        gold = read("memories.f32", 16 * 2560)
        spec = config["variants"][variant]
        weights = bundle / spec["file"]
        with weights.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == spec["sha256"]
        assert len(gold) == len(queries) == len(cases)
        counts = []
        with tempfile.NamedTemporaryFile(dir=work) as inputs:
            offset = 0
            for i, case in enumerate(cases):
                assert case["offset"] == offset and case["memory_offset"] == 16 * i
                assert case["reader"] == "readers/" + spec["source"].removeprefix(
                    "personalization-"
                ).replace("/", "-")
                count = case["documents"]
                queries[i].tofile(inputs)
                docs[offset : offset + count].tofile(inputs)
                counts.append(str(count))
                offset += count
            assert offset == len(docs)
            inputs.flush()
            output = subprocess.check_output(
                [*command, weights, inputs.name, "--counts", *counts]
            )
        got = np.frombuffer(output, dtype="<f4").reshape(gold.shape)

        def norm(x):
            return np.linalg.norm(x, axis=1)

        cosine = (gold * got).sum(axis=1) / (norm(gold) * norm(got))
        relative = norm(gold - got) / norm(gold)
        print(
            task,
            len(gold),
            "min cosine",
            cosine.min(),
            "max relative L2",
            relative.max(),
            flush=True,
        )
        # Compare unrounded native F32 with the BF16 autocast teacher.
        if not (cosine.min() > 0.995 and relative.max() < 0.1):
            raise ValueError(f"{task} memory mismatch")
        total += len(gold)
    if total != 320:
        raise ValueError("Incomplete handoff")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "bundle", "reference", "work"):
        p.add_argument(key, type=Path)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    verify(args.exe.resolve(), args.bundle, args.reference, args.work, cuda=args.cuda)
