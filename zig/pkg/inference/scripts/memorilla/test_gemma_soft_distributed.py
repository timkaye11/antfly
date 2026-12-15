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

"""CPU multi-process equivalence of the data-parallel trainer: 8 optimizer
steps of a tiny real ``Gemma4ForConditionalGeneration`` decoder with pooled
streams and reader dropout 0.1, one process (micro-batch 2, accumulation 4)
against two torchrun/gloo processes (micro-batch 2, accumulation 2), plus a
SIGTERM on one rank and a resume on a different process count.

Tolerance: the run-to-run noise floor of this problem in FP32 is ~2e-5 in
loss and ~1e-5 in norm-relative reader weights after 8 steps (two single
processes differing only in CPU thread count diverge that much: AdamW turns
summation-order rounding into lr-sized steps on near-zero gradients), so the
checks use 1e-4; the first steps agree to 1e-6."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import gemma_soft_memory
import pytest

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-4


def train_argv(assets, store, output, *extra):
    return [
        str(HERE / "gemma_soft_memory.py"),
        "train",
        "--device",
        "cpu",
        "--recipe",
        "stage1",
        "--reader-streams",
        "pooled",
        "--reader-dropout",
        "0.1",
        "--data-root",
        str(assets["data"]),
        "--decoder",
        str(assets["decoder"]),
        "--upstream-source",
        str(assets["upstream"]),
        "--vector-store",
        str(store),
        "--batch",
        "2",
        "--effective-batch",
        "8",
        "--max-steps",
        "8",
        "--eval-every",
        "4",
        "--save-every",
        "4",
        "--validation-slice",
        "4",
        "--max-answer-tokens",
        "32",
        "--warmup-steps",
        "2",
        "--output",
        str(output),
        *extra,
    ]


def environment():
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
    }


def torchrun(processes, argv):
    return [
        str(Path(sys.executable).with_name("torchrun")),
        "--standalone",
        "--nproc_per_node",
        str(processes),
        *argv,
    ]


def run(processes, argv):
    done = subprocess.run(
        torchrun(processes, argv),
        env=environment(),
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    return done


@pytest.fixture(scope="module")
def single_run(tiny_assets, tiny_store, tmp_path_factory):
    output = tmp_path_factory.mktemp("single") / "run"
    run(1, train_argv(tiny_assets, tiny_store, output))
    return output


def test_two_ranks_reproduce_one_rank_with_reader_dropout(
    tiny_assets, tiny_store, single_run, tmp_path
):
    output = tmp_path / "two"
    run(2, train_argv(tiny_assets, tiny_store, output))
    report = gemma_soft_memory.compare_runs(single_run, output, TOLERANCE, TOLERANCE)
    assert report["passed"], {k: v for k, v in report.items() if k != "losses"}
    assert report["same_examples_and_cursor"] and report["steps"] == 8
    assert all(row["difference"] <= 1e-6 for row in report["losses"][:3])
    one = json.loads((single_run / "protocol.json").read_text())
    two = json.loads((output / "protocol.json").read_text())
    assert (
        one["distributed"]["world_size"] == 1 and two["distributed"]["world_size"] == 2
    )
    assert (one["batch"], one["gradient_accumulation"]) == (2, 4)
    assert (two["batch"], two["gradient_accumulation"]) == (2, 2)
    assert one["effective_batch"] == two["effective_batch"] == 8
    # Identical training math: either protocol resumes the other.
    gemma_soft_memory.resume_protocol(one, two)
    assert two["loss_normalization"] == gemma_soft_memory.LOSS_NORMALIZATION
    assert two["reader_dropout_rng"] == gemma_soft_memory.DROPOUT_RNG
    assert two["reader_config"]["embedding_dim"] == 768
    assert two["reader_config"]["output_dim"] == 64 and two["memory_slots"] == 16
    result = json.loads((output / "result.json").read_text())
    for step in result["history"]:
        assert step["enwiki_token_share"] == 1
        assert step["enwiki_answer_tokens"] == step["answer_tokens"]
        assert step["enwiki_examples"] == step["examples"] == 8
    assert result["completed"] and set(result["trainable_parameters"]) == {
        "reader_body",
        "projection",
    }
    candidate = json.loads((output / "candidate.json").read_text())
    assert candidate["reader_streams"] == "pooled" and candidate["copy_slots"] == 0
    evaluations = [e["validation"]["enwiki"] for e in result["evaluations"]]
    assert [e["examples"] for e in evaluations] == [4, 4, 4]


def test_resume_after_preemption_during_initial_validation(
    tiny_assets, tiny_store, tmp_path, monkeypatch
):
    output = tmp_path / "initial"
    argv = train_argv(tiny_assets, tiny_store, output)[1:]
    with monkeypatch.context() as patch:

        def interrupted(*args, **kwargs):
            assert kwargs["should_stop"] is not None
            raise gemma_soft_memory.Preempted("SIGTERM during validation")

        patch.setattr(gemma_soft_memory, "validation_loss", interrupted)
        with pytest.raises(SystemExit) as exc:
            gemma_soft_memory.main(argv)
        assert exc.value.code == 143
    assert (output / "resume.pt").is_file()
    status = json.loads((output / "result.json").read_text())
    assert status["stopped"]["step"] == status["pending_evaluation"] == 0
    gemma_soft_memory.main([*argv, "--resume"])
    result = json.loads((output / "result.json").read_text())
    assert result["completed"]
    assert [e["step"] for e in result["evaluations"]] == [0, 4, 8]


def child_with_rank(parent, rank):
    for child in Path(f"/proc/{parent}/task/{parent}/children").read_text().split():
        environ = Path(f"/proc/{child}/environ").read_bytes().split(b"\0")
        if f"RANK={rank}".encode() in environ:
            return int(child)
    return None


def test_sigterm_on_one_rank_checkpoints_and_resumes_on_another_rank_count(
    tiny_assets, tiny_store, single_run, tmp_path
):
    output = tmp_path / "preempted"
    argv = train_argv(tiny_assets, tiny_store, output)
    process = subprocess.Popen(
        torchrun(2, argv),
        env=environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    signalled = False
    lines = []
    for line in process.stdout:
        lines.append(line)
        if not signalled and line.startswith('{"event": "step", "step": 2,'):
            child = child_with_rank(process.pid, 1)
            assert child is not None
            os.kill(child, signal.SIGTERM)  # rank 1 only: rank 0 must follow
            signalled = True
    process.wait(timeout=900)
    text = "".join(lines)
    assert signalled and process.returncode != 0, text[-3000:]
    result = json.loads((output / "result.json").read_text())
    stopped = result["stopped"]
    assert stopped["signal"] == "SIGTERM" and stopped["step"] in (2, 3)
    assert '"event": "preempted"' in text and not result["completed"]
    import torch

    state = torch.load(output / "resume.pt", map_location="cpu", weights_only=True)
    assert int(state["step"]) == stopped["step"]
    assert state["result"]["cursor"] == stopped["step"] * 8
    # Resume on ONE process (different world size, same effective batch).
    run(1, [*argv, "--resume"])
    resumed = json.loads((output / "result.json").read_text())
    assert resumed["completed"] and "stopped" not in resumed
    assert resumed["resumes"][0]["world_size"] == 1
    assert resumed["resumes"][0]["step"] == stopped["step"]
    report = gemma_soft_memory.compare_runs(single_run, output, TOLERANCE, TOLERANCE)
    assert report["passed"], {k: v for k, v in report.items() if k != "losses"}
