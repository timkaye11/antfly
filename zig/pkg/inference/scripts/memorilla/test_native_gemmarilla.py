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

"""Native runner regression checks on synthetic inputs. No network access."""

import argparse
import base64
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path


def verify_evidence(case, reference, result):
    record = result["evidence"]
    expected = reference["evidence"]
    assert reference["title"] == case["title"]
    for key in (
        "document",
        "token_start",
        "token_end",
        "span_text",
        "window_start",
        "window_ids",
        "window_text",
        "open",
    ):
        assert record[key] == expected[key], (key, record, expected)
    assert record["open"] == (record["margin"] >= record["threshold"])
    assert record["window_text"] in case["documents"][record["document"]]
    ids, window = result["prompt_ids"], record["window_ids"]
    assert ids.count(258880) == 16
    if record["open"]:
        assert any(ids[i : i + len(window)] == window for i in range(len(ids)))
    else:
        assert ids == case["gemma"]["prompt_ids"]
    assert result["answer"] == reference["gated"], result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "bundle", "work"):
        p.add_argument(key, type=Path)
    p.add_argument("encoder", nargs="?", type=Path)
    p.add_argument("decoder", nargs="?", type=Path)
    p.add_argument(
        "--head", type=Path, help="optional original or dual Spark span head"
    )
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    if bool(args.encoder) != bool(args.decoder):
        p.error("supply both model paths or neither")
    if args.head and not args.encoder:
        p.error("--head needs the encoder and decoder")
    command = [args.exe.resolve()] + (["--cuda"] if args.cuda else [])
    weights = args.bundle / "model.safetensors"
    path = Path(__file__).resolve().parents[2] / "web/memory/examples.json"
    cases = json.loads(path.read_text())["cases"]
    inputs = [base64.b64decode(c["gemma"]["input"]) for c in cases]
    counts = [str(len(c["documents"])) for c in cases]
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        vectors = Path(tmp) / "batch.f32"
        vectors.write_bytes(b"".join(inputs))
        out = subprocess.check_output([*command, weights, vectors, "--counts", *counts])
        size = 16 * 2560
        assert len(out) == len(cases) * size * 4
        for i, case in enumerate(cases):
            values = struct.unpack_from(f"<{size}f", out, i * size * 4)
            reference = struct.unpack(
                "<640f", base64.b64decode(case["gemma"]["sample"])
            )
            assert math.dist(values[::64], reference) < 1e-4 * math.hypot(*reference)
            for slot, norm in enumerate(case["gemma"]["norms"]):
                assert math.isclose(
                    math.hypot(*values[slot * 2560 : (slot + 1) * 2560]),
                    norm,
                    rel_tol=1e-4,
                )
        print("Verified six native memory matrices", flush=True)
        for content, options, reason in [
            (inputs[0][:-1], [], "BadRowSize"),
            (inputs[0], ["--counts", "2"], "BadDocumentCount"),
            (struct.pack("<f", math.nan) + inputs[0][4:], [], "InvalidMemorillaInput"),
        ]:
            vectors.write_bytes(content)
            result = subprocess.run(
                [*command, weights, vectors, *options], check=False, capture_output=True
            )
            assert result.returncode != 0 and not result.stdout
            assert reason.encode() in result.stderr, result.stderr
        print("Rejected malformed, mismatched and nonfinite inputs", flush=True)
    if args.encoder:
        for case in cases[:2]:
            output = subprocess.check_output(
                [
                    *command,
                    weights,
                    "--ask",
                    args.encoder.resolve(),
                    args.decoder.resolve(),
                    args.bundle / "prompts.json",
                    "triviaqa",
                    case["question"],
                    *case["documents"],
                ]
            )
            result = json.loads(output)
            assert result["prompt_ids"] == case["gemma"]["prompt_ids"], result
            assert result["generated_ids"][-1] == 106, result
            assert result["answer"] == case["expected"], result
            print(case["title"], result["answer"], flush=True)
    if args.head:
        config = json.loads((args.head / "span.json").read_text())
        dual = config["schema"] == "antfly.gemmarilla.span-window.dual16.v2"
        fixture = json.loads(
            path.with_name("dual.json" if dual else "evidence.json").read_text()
        )
        assert fixture["head_sha256"] == config["weights_sha256"]

        def ask(mode, case):
            return json.loads(
                subprocess.check_output(
                    [
                        *command,
                        weights,
                        mode,
                        args.encoder.resolve(),
                        args.head.resolve(),
                        args.decoder.resolve(),
                        args.bundle / "prompts.json",
                        "triviaqa",
                        case["question"],
                        *case["documents"],
                    ]
                )
            )

        for i in (2, 3, 4):
            case = cases[i]
            verify_evidence(case, fixture["cases"][i], ask("--ask-copy", case))
            print("Verified span gate", case["title"], flush=True)
        missing = {
            "question": "Where was the annual research retreat held?",
            "documents": cases[2]["documents"][:1],
        }
        closed = ask("--ask-required", missing if dual else cases[2])
        assert not closed["evidence"]["open"]
        assert closed["answer"] == "UNKNOWN"
        assert closed["prompt_ids"] == closed["generated_ids"] == []
        if dual:
            assert ask("--ask-required", cases[4])["answer"] == cases[4]["expected"]
            if (args.head / "gain.json").is_file():
                for case in cases[2:4]:
                    gained = ask("--ask-gain", case)
                    assert gained["evidence"]["expected_gain"] > 0
                    assert (
                        gained["evidence"]["open"]
                        and gained["answer"] == case["expected"]
                    )
        else:
            assert ask("--ask-window", cases[2])["answer"] == cases[2]["expected"]


if __name__ == "__main__":
    main()
