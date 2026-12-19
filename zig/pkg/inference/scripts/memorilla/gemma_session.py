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

"""Exercise the offline JSONL runner against synthetic questions, including request isolation."""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path


def request(proc, line):
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    reply = proc.stdout.readline()
    if not reply:
        raise RuntimeError(f"Gemmarilla process closed with status {proc.poll()}")
    return json.loads(reply)


def measure(cmd, mode, cases, repeat):
    timings = []
    answers = {}
    started = time.perf_counter()
    with subprocess.Popen(
        [*cmd, "--serve", *mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            for index in [2, 3, 2, 0, 1, 4, 5] + [2, 3] * repeat:
                c = cases[index]
                row = {k: c[k] for k in ("question", "documents")}
                t = time.perf_counter()
                result = request(proc, json.dumps(row))
                now = time.perf_counter()
                if "error" in result:
                    raise RuntimeError(result)
                if not answers:
                    print(
                        json.dumps(
                            {
                                "first_answer_ms": round((now - started) * 1000, 2),
                                "answer": result["answer"],
                            }
                        ),
                        flush=True,
                    )
                    assert "error" in request(proc, "{")
                    assert request(proc, json.dumps({**row, "documents": []})) == {
                        "error": "MissingDocument"
                    }
                    assert request(
                        proc, json.dumps({**row, "question": "<|turn>"})
                    ) == {"error": "InvalidQuestion"}
                elif index in (2, 3):
                    timings.append(1000 * (now - t))
                if index in answers:
                    previous = answers[index]
                    for key in ("generated_ids", "prompt_ids", "answer"):
                        assert previous.get(key) == result.get(key), (
                            index,
                            previous,
                            result,
                        )
                answers[index] = result
                if "prompt_ids" in result:
                    assert result["prompt_ids"].count(258880) == (
                        0 if mode[0] == "--rag" else 16
                    )
                    assert result["generated_ids"][-1] in (1, 50, 106)
                if "evidence" in result and result["evidence"]["open"]:
                    e = result["evidence"]
                    assert e["window_text"] in c["documents"][e["document"]]
                    assert e["span_text"] in e["window_text"]
            if "--ask-copy" in mode or mode[0] == "--rag":
                # A mid-passage window starts with a real space. Decoding its
                # first token as sentence-initial used to reject this request.
                doc = (
                    "The committee discussed local events during the session. " * 6
                    + cases[2]["documents"][-1]
                    + " Other speakers arrived later." * 6
                )
                long_case = {"question": cases[2]["question"], "documents": [doc]}
                result = request(proc, json.dumps(long_case))
                assert "error" not in result, result
                if mode[0] == "--rag":
                    assert (
                        result["answer"] == "Berlin"
                        and 258880 not in result["prompt_ids"]
                    )
                elif result["evidence"]["open"]:
                    window = result["evidence"]
                    assert window["window_text"] in doc
                    if window["window_start"] > 0:
                        assert window["window_text"].startswith(" ")
            if mode[0] == "--extract-verified":
                negative = {
                    "question": "Where was the annual research retreat held?",
                    "documents": cases[2]["documents"][:1],
                }
                assert request(proc, json.dumps(negative))["answer"] == "UNKNOWN"
        finally:
            proc.stdin.close()
        assert proc.wait(timeout=90) == 0
    result = {
        "answers": [answers[i]["answer"] for i in range(len(cases))],
        "city_ms": timings,
        "median_city_ms": statistics.median(timings),
    }
    print(json.dumps(result), flush=True)
    return answers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument(
        "--exe", type=Path, default=Path("zig/zig-out/bin/antfly-gemmarilla")
    )
    p.add_argument("--encoder", type=Path)
    p.add_argument("--rag", action="store_true")
    p.add_argument("--head", type=Path)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--decoder", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if (
        (not args.rag and not args.encoder)
        or (args.rag and (args.head or not args.decoder))
        or bool(args.bundle) != bool(args.decoder)
        or (not args.bundle and not args.head)
        or args.repeat < 0
    ):
        p.error("provide a verified head, a bundle and decoder, or all three")
    cmd = [args.exe.resolve()] + (["--cuda"] if args.cuda else [])
    if args.rag:
        mode = ["--rag", args.decoder, args.bundle / "prompts.json", "triviaqa"]
    elif args.decoder:
        mode = [
            args.bundle / "model.safetensors",
            "--ask-copy" if args.head else "--ask",
            args.encoder,
        ]
        if args.head:
            mode.append(args.head)
        mode.extend([args.decoder, args.bundle / "prompts.json", "triviaqa"])
    else:
        mode = ["--extract-verified", args.encoder, args.head]
    path = Path(__file__).resolve().parents[2] / "web/memory/examples.json"
    cases = json.loads(path.read_text())["cases"]
    answers = measure(cmd, mode, cases, args.repeat)
    if args.output:
        args.output.write_text(json.dumps(answers, indent=2) + "\n")
    for i in (0, 1, 2, 3) if args.rag else (2, 3) if args.head else (0, 1):
        assert answers[i]["answer"] == cases[i]["expected"], answers[i]


if __name__ == "__main__":
    main()
