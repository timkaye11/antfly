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

"""CPU checks of the Gemma-specific token and feature layout."""

import json
from types import SimpleNamespace

import gemma_span_copy as g
import pytest
import torch


class CharTokenizer:
    # Keep IDs printable and offsets obvious. Use a separate space token
    # as Gemma does before numbers.
    @staticmethod
    def encode(text):
        return list(text.encode("ascii"))

    @staticmethod
    def decode(ids):
        return bytes(ids).decode("ascii")

    @staticmethod
    def piece_to_id(piece):
        assert piece == "▁"
        return 32

    @staticmethod
    def bos_id():
        return 2

    @staticmethod
    def eos_id():
        return 1

    @staticmethod
    def pad_id():
        return 0


tok = CharTokenizer()


def test_realign_repeated_digits_and_refuse_cross_document_gold():
    row = {
        "source": "drop",
        "name": "train-3",
        "documents": ["a 712", "34 712"],
        "answer": "712",
        "kind": "positive",
        "question": "What?",
        "span_source": [1, 2],
    }
    meta, (prefix, _) = g.prepare(tok, row)
    assert prefix == [2, *tok.encode("Question: What?\nPassage:\n")]
    assert meta["gold"] == [(2, 4), (8, 10)]
    assert g.prepare(tok, dict(row, answer="1234")) is None
    assert g.prepare(tok, dict(row, kind="negative"))[0]["gold"] == []
    assert g.prepare(tok, dict(row, documents=["x" * 513])) is None


def test_rank_mapping_gate_and_literal_window():
    docs = ["code 742", "code 741"]
    ids = [tok.encode(d) for d in reversed(docs)]
    start = torch.zeros(17)
    end = torch.zeros(17)
    start[6], end[8] = 3, 4
    # A higher-scoring pair crosses the document boundary.
    end[9] = 6
    record = g.evidence(tok, docs, [1, 0], ids, start, end, 7)
    assert record["open"] and record["span_text"] == "741"
    assert record["document"] == 1 and record["window_text"] == docs[1]
    assert record["window_ids"] == ids[0]
    assert record["token_start"] == 5 and record["token_end"] == 8
    start[0] = 1
    assert not g.evidence(tok, docs, [1, 0], ids, start, end, 7)["open"]
    with pytest.raises(ValueError, match="nonliteral"):
        g.evidence(tok, docs, [0, 1], ids, start, end, 7)
    end[0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        g.evidence(tok, docs, [1, 0], ids, start, end, 7)


def test_features_restore_document_order_without_special_or_question_tokens(
    monkeypatch,
):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)

    def model(input_ids, attention_mask):
        assert torch.equal(attention_mask, input_ids.ne(0).long())
        return SimpleNamespace(
            last_hidden_state=torch.nn.functional.one_hot(input_ids, 768)
        )

    rows = g.features(
        model, tok, [([2, 45], [[15, 16, 17], [11]]), ([2], [[13, 14]])], 2
    )
    assert rows.argmax(-1).tolist() == [15, 16, 17, 11, 13, 14]
    assert rows.dtype == torch.float16


def test_reject_corrupt_weights_before_loading(tmp_path):
    (tmp_path / "span.json").write_text(
        json.dumps({"schema": g.SCHEMA, "weights_sha256": "0" * 64})
    )
    (tmp_path / "span-head.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="mismatch"):
        g.load_head(tmp_path, tmp_path)
