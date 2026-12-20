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

"""Regression checks for the Decider qualification fixtures and reload gates."""

import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import qualify_decider as qual


class QualificationTest(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)

    def prepare(self, teacher=None, rate=None, images=False):
        args = Namespace(
            model=self.root,
            output=self.root / "job",
            teacher=teacher,
            images=images,
            feature_batch_rows=None,
            method="lora",
            epochs=2,
            timing=False,
            learning_rate=rate,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            qual.prepare(args)
        return json.loads((args.output / "job.json").read_text())

    def test_routing_splits_and_fresh_output(self):
        job = self.prepare()
        train, evaluation = (
            qual.records(job[key]) for key in ("train_file", "eval_file")
        )
        self.assertEqual((len(train), len(evaluation)), (24, 12))
        self.assertTrue(
            {r["text"] for r in train}.isdisjoint(r["text"] for r in evaluation)
        )
        self.assertTrue(all(len(r["questions"]) == 1 for r in train + evaluation))
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_learning_rate_control(self):
        with self.assertRaisesRegex(ValueError, "learning rate"):
            self.prepare(rate=math.inf)
        self.assertEqual(self.prepare(rate=0.0001)["learning_rate"], 0.0001)

    def test_images_exercise_mixed_rows_two_images_and_multiple_markers(self):
        job = self.prepare(images=True)
        rows = qual.records(job["train_file"])
        self.assertEqual([len(row["questions"]) for row in rows], [2, 2, 2, 1])
        self.assertEqual(
            [len(row.get("image_paths", [])) for row in rows], [1, 0, 0, 2]
        )
        for row in rows + qual.records(job["eval_file"]):
            for path in row.get("image_paths", []):
                self.assertTrue((qual.FIXTURES / path).is_file())

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
        "publisher reference dependencies unavailable",
    )
    def test_capture_identity_includes_precision_and_image_bytes(self):
        from check_decider_publisher import identity, request

        job = self.prepare()
        for name in (
            "release-manifest.json",
            "config.json",
            "joint_config.json",
            "decision_config.json",
            "tokenizer.json",
            "readout.safetensors",
        ):
            (self.root / name).write_bytes(b"test")
        split = Path(job["train_file"])
        image = split.parent / "source.png"
        image.write_bytes(b"first")
        row = qual.records(split)[0]
        row["image_paths"] = [image.name]
        split.write_text(json.dumps(row))
        self.assertEqual(request(row, split)["images"], [str(image)])
        raw = identity(job)
        half = identity(job, "matched")
        quant = identity({**job, "method": "qlora"}, "matched")
        self.assertEqual(len({raw, half, quant}), 3)
        self.assertEqual(half, identity({**job, "method": "readout"}, "matched"))
        image.write_bytes(b"second")
        self.assertNotEqual(raw, identity(job))

    def test_teacher_materializes_default_kind_and_rebases_image_paths(self):
        rows = qual.records(qual.FIXTURES / "decider_images_train.jsonl")
        for row in rows:
            for question in row["questions"]:
                question.update(kind="choice", teacher_probs=[0.6, 0.4])
            if "image_paths" in row:
                row["image_paths"] = [
                    str((qual.FIXTURES / path).resolve()) for path in row["image_paths"]
                ]
        teacher = self.root / "teacher.jsonl"
        teacher.write_text("".join(json.dumps(r) + "\n" for r in rows))
        job = self.prepare(teacher, images=True)
        self.assertEqual(job["teacher_weight"], 0.4)
        self.assertEqual(Path(job["train_file"]), teacher)

    def test_teacher_must_preserve_option_order(self):
        rows = qual.records(qual.FIXTURES / "decider_train.jsonl")
        for row in rows:
            for q in row["questions"]:
                n = len(q["options"])
                q["teacher_probs"] = [1 / n] * n
        rows[0]["questions"][0]["options"].reverse()
        teacher = self.root / "teacher.jsonl"
        teacher.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "option order"):
            self.prepare(teacher)

    def test_rejects_invalid_probabilities(self):
        for probs in ([0.5], [0.1, 0.2], [math.nan, 1], [-0.1, 1.1]):
            with self.subTest(probs=probs), self.assertRaises(ValueError):
                qual.validate(probs, ["a", "b"])

    def test_comparison_catches_transient_gradient_change(self):
        job = self.prepare()
        paths = []
        for tag in ("before", "after"):
            run = self.root / tag
            run.mkdir()
            job["output_dir"] = str(run)
            path = run / "job.json"
            path.write_text(json.dumps(job))
            paths.append(path)
            (run / "report.json").write_text(
                json.dumps({"updates": 1, "step_nll": [0.45]})
            )
            for name in ("features", "initial", "step-1", "adapter_model"):
                (run / (name + ".safetensors")).write_bytes(b"identical")
        args = Namespace(before=paths[0], after=paths[1])
        with contextlib.redirect_stdout(io.StringIO()):
            qual.compare(args)
        for path, rows in zip(paths, (None, 1), strict=True):
            report_path = path.parent / "report.json"
            report = json.loads(report_path.read_text())
            report["joint"] = True
            if rows is not None:
                report["feature_batch_rows"] = rows
                job["feature_batch_rows"] = rows
                path.write_text(json.dumps(job))
            report_path.write_text(json.dumps(report))
        with contextlib.redirect_stdout(io.StringIO()):
            qual.compare(args)
        (self.root / "after/step-1.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "step-1"):
            qual.compare(args)

    def test_reload_rejects_swapped_errors_at_equal_nll(self):
        # Both versions have one correct answer and identical mean NLL.
        q = {"instruction": "Choose", "target": 0, "options": ["a", "b"]}
        path = self.root / "eval.jsonl"
        path.write_text(json.dumps({"text": "x", "questions": [q, q]}))
        report = {"final_eval": {"rows": 2, "correct": 1, "nll": -math.log(0.16) / 2}}
        (self.root / "report.json").write_text(json.dumps(report))
        job = {"eval_file": path, "output_dir": self.root}
        probs = [[0.8, 0.2], [0.2, 0.8]]
        scored = [
            {
                "text": "x",
                "questions": [dict(q, kind="choice", teacher_probs=p) for p in probs],
            }
        ]
        with (
            patch.object(qual, "expected_decisions", return_value=probs),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            qual.check_reload(job, scored)
            scored[0]["image_paths"] = ["unexpected.png"]
            with self.assertRaisesRegex(ValueError, "Image mismatch"):
                qual.check_reload(job, scored)
            del scored[0]["image_paths"]
            scored[0]["questions"].reverse()
            with self.assertRaisesRegex(ValueError, "differs"):
                qual.check_reload(job, scored)


if __name__ == "__main__":
    unittest.main()
