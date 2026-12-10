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

"""Exercise BF16 head materialization and label alignment without a CUDA checkpoint."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import finetune as ft
import numpy as np
import torch
from safetensors.torch import load_file, save_file


class HeadTrainingTest(unittest.TestCase):
    def test_cached_rows_use_their_own_next_token_labels(self):
        records = np.zeros(3, dtype=ft.ROW)
        records["hidden"][:, :2] = [[1, 2], [2, -1], [-1, 3]]
        records["label"] = [2, 0, 1]
        weight = torch.zeros(3, ft.WIDTH)
        weight[:, :2] = torch.tensor([[1, 0], [0, 1], [1, -1]])
        logits = torch.tensor([[1.0, 2.0, -1.0], [2.0, -1.0, 3.0], [-1.0, 3.0, -4.0]])
        expected = (logits.logsumexp(1) - torch.tensor([-1.0, 2.0, 3.0])).mean()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.bin"
            records.tofile(path)
            actual = ft.evaluate(
                ft.features(path),
                weight,
                torch.zeros(1, ft.WIDTH),
                torch.zeros(3, 1),
                batch_size=2,
            )
        self.assertAlmostEqual(actual, expected.item(), places=6)

    def test_merge_changes_only_the_head_and_preserves_source(self):
        with TemporaryDirectory() as tmp, patch.multiple(ft, WIDTH=2, VOCAB=3):
            base, adapter, out = [
                Path(tmp) / name for name in ("base", "adapter", "merged")
            ]
            for path in (base, adapter, out):
                path.mkdir()
            head = torch.arange(6).reshape(3, 2).bfloat16()
            packed = torch.tensor([2, 255, 16], dtype=torch.uint8)
            save_file({ft.HEAD: head, "packed": packed}, base / "one.safetensors")
            save_file({"other": packed}, base / "two.safetensors")
            index = {
                "weight_map": {
                    ft.HEAD: "one.safetensors",
                    "packed": "one.safetensors",
                    "other": "two.safetensors",
                }
            }
            (base / "model.safetensors.index.json").write_text(json.dumps(index))
            a = torch.tensor([[1.0, 2.0]])
            b = torch.tensor([[1.0], [-2.0], [3.0]])
            save_file({ft.A: a, ft.B: b}, adapter / "adapter_model.safetensors")
            (adapter / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "bias": "none",
                        "target_modules": ["lm_head"],
                        "lora_alpha": 1,
                        "r": 1,
                    }
                )
            )
            (adapter / "result.json").write_text(
                json.dumps({"base_head_sha256": ft.weight_identity(head)})
            )
            ft.merge(SimpleNamespace(model=base, adapter=adapter), out)
            merged = load_file(out / "one.safetensors")
            self.assertTrue(
                torch.equal(merged[ft.HEAD], (head.float() + b @ a).bfloat16())
            )
            self.assertTrue(torch.equal(merged["packed"], packed))
            self.assertTrue(
                torch.equal(load_file(base / "one.safetensors")[ft.HEAD], head)
            )
            self.assertEqual(
                (base / "two.safetensors").read_bytes(),
                (out / "two.safetensors").read_bytes(),
            )
            self.assertEqual(
                (base / "model.safetensors.index.json").read_bytes(),
                (out / "model.safetensors.index.json").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
