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

import math

import gemma_window_eval as evaluate
import gemma_window_rank as window
import pytest
import torch


def test_scores_match_literal_window_loop_and_export():
    torch.manual_seed(18)
    model = window.WindowRanker().eval()
    x = torch.randn(1, 2, 256, 1024)
    mean = torch.randn(1024)
    std = torch.rand(1024) + 0.5
    with torch.no_grad():
        model.first_bias.fill_(0.4)
        normalized = (x - mean) / std
        scores = model(normalized)
        raw = model.out(torch.nn.functional.gelu(model.project(normalized)))[0]
        expected = []
        for doc in range(2):
            for i in range(0, 225, 8):
                strip = raw[doc, i : i + 32]
                expected.append(
                    strip[:, 0].exp().sum().log()
                    + strip[:, 1].mean()
                    + (0.4 if doc == 0 else 0.0)
                )
        assert scores.shape == (1, 58)
        torch.testing.assert_close(scores[0], torch.stack(expected))
        torch.testing.assert_close(
            scores, model.export(mean, std)(x), atol=1e-5, rtol=1e-5
        )


def test_multiple_hits_and_unanswerable_pairs():
    logits = torch.zeros((2, 3), requires_grad=True)
    y = torch.tensor([[True, False, True], [False, False, False]])
    loss = window.objective(logits, y)
    assert loss.item() == pytest.approx((math.log(2) + math.log(4)) / 2)
    loss.backward()
    assert logits.grad[0, 0] < 0 and logits.grad[0, 2] < 0
    assert logits.grad[0, 1] > 0 and (logits.grad[1] > 0).all()


def test_windows_cannot_cross_document_boundaries():
    class Tok:
        @staticmethod
        def decode(ids):
            return " ".join(ids)

    docs = [["x"] * 255 + ["New"], ["York"] + ["x"] * 255]
    assert not any(window.labels(Tok, docs, "new york"))
    docs[1][-2:] = ["New", "York"]
    assert window.labels(Tok, docs, "new york") == [False] * 57 + [True]
    assert not window.contains("population 2350", "235")
    assert window.contains("The population was 2,350.", "2350")


def test_native_rank_and_exact_ids_are_checked():
    class Tok:
        @staticmethod
        def encode(s):
            return list(s)

        @staticmethod
        def decode(ids):
            return "".join(ids)

    docs = ["x" * 256, "z" * 256]
    ev = {
        "document": 1,
        "open": True,
        "window_start": 224,
        "window_ids": ["z"] * 32,
        "window_text": "z" * 32,
    }
    evaluate.verify_window(ev, docs, Tok)
    for edit in [
        {"document": 0},
        {"document": 2},
        {"window_start": 1},
        {"window_ids": ["x"] * 32},
        {"window_text": "y" * 32},
    ]:
        with pytest.raises(ValueError):
            evaluate.verify_window({**ev, **edit}, docs, Tok)


def test_blend_uses_only_complete_legal_spans():
    from gemma_window_blend import span_scores

    start, end = torch.zeros((2, 1, 513), dtype=torch.float64)
    start[0, 0] = end[0, 0] = 900  # null
    start[0, 256] = end[0, 257] = 100  # straddles passages
    start[0, 1] = end[0, 31] = 80  # 31 tokens
    scores = span_scores(start, end)
    assert scores.shape == (1, 58)
    assert scores.max() < 110
    for i in (0, 28, 29, 57):
        lo = 1 + (i // 29) * 256 + (i % 29) * 8
        legal = [
            start[0, j] + end[0, k]
            for j in range(lo, lo + 32)
            for k in range(j, min(lo + 32, j + 30))
        ]
        torch.testing.assert_close(scores[0, i], torch.stack(legal).logsumexp(0))


def test_calibration_chooses_smallest_winning_span_weight():
    import numpy as np
    from gemma_window_blend import calibrate

    # The first two windows are distractors for opposite heads. Only a
    # mixture moves the correct window ahead of both.
    a = np.tile([10.0, 0.0, 7.5], (10, 1))
    b = np.tile([0.0, 10.0, 7.5], (10, 1))
    labels = [[False, False, True]] * 10
    report = calibrate(a, b, labels)
    assert report["span_weight"] == 0.3
    assert report["heldout_hits"] == report["wins"] == 10
    assert report["fold_weights"] == [0.3] * 5
    assert calibrate(a, a, labels)["span_weight"] == 0
    a[2, 1] = np.nan
    with pytest.raises(ValueError, match="logits"):
        calibrate(a, b, labels)


def test_eval_binds_blend_to_models_and_training_sample(tmp_path):
    import json
    from types import SimpleNamespace

    for name in (
        "window.safetensors",
        "span-head.safetensors",
        "model.safetensors",
        "tokenizer.model",
    ):
        (tmp_path / name).write_text(name)

    def digest(name):
        return window.copy.digest(tmp_path / name)

    meta = {
        "schema": "antfly.gemmarilla.window-rank.v1",
        "sha256": digest("window.safetensors"),
        "encoder_sha256": digest("model.safetensors"),
        "tokenizer_sha256": digest("tokenizer.model"),
        "sample_sha256": "a" * 64,
    }
    (tmp_path / "window.json").write_text(json.dumps(meta))
    args = SimpleNamespace(model=tmp_path, encoder=tmp_path, head=tmp_path, blend=None)
    assert evaluate.load(args)[0]["mix"] == {}
    args.blend = tmp_path / "blend.json"
    config = {
        "window_sha256": meta["sha256"],
        "sample_sha256": meta["sample_sha256"],
        "head_sha256": digest("span-head.safetensors"),
        "span_weight": 0.3,
    }
    args.blend.write_text(json.dumps(config))
    assert evaluate.load(args)[0]["mix"]["span_weight"] == 0.3
    for field in config:
        args.blend.write_text(
            json.dumps({**config, field: 1.1 if field == "span_weight" else "b" * 64})
        )
        with pytest.raises(ValueError, match="invalid span mix"):
            evaluate.load(args)
