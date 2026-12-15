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

"""Pooled EmbeddingGemma 2 vector store: official embedding math, batching
invariance, precompute (sharding, resume, verification), store reads,
reference vectors and their comparison. CPU only, tiny random encoder."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gemma_soft_memory
import gemma_vector_store as vs
import numpy as np
import pytest
import torch
from conftest import TINY_SPLITS, precompute_args
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


def embedder_for(assets, **kwargs):
    return vs.OfficialEmbedder.load(
        assets["encoder"], device="cpu", dtype=torch.float32, **kwargs
    )


# ----------------------------------------------------------------------------
# pure helpers


def test_fit_ids_keeps_bos_and_eos_and_truncates_like_the_hf_tokenizer():
    ids = [2, *range(10, 20), 1]
    assert vs.fit_ids(ids, 12, 1) == (ids, False)
    cut, overlong = vs.fit_ids(ids, 6, 1)
    assert overlong and cut == [2, 10, 11, 12, 13, 1] and len(cut) == 6
    with pytest.raises(ValueError):
        vs.fit_ids(ids, 6, 1, rule="error")
    with pytest.raises(ValueError):
        vs.fit_ids([2, 10, 11, 12], 3, 1)  # no trailing EOS to keep


def test_length_batches_bucket_longest_first_within_the_padded_budget():
    lengths = [5, 50, 7, 49, 3, 300, 8]
    batches = vs.length_batches(lengths, 100, 3)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    assert batches[0] == [5]  # an over-budget item gets a batch of its own
    for batch in batches:
        assert len(batch) <= 3
        longest = max(lengths[i] for i in batch)
        assert longest * len(batch) <= 100 or len(batch) == 1
        assert [lengths[i] for i in batch] == sorted(
            (lengths[i] for i in batch), reverse=True
        )
    assert batches == vs.length_batches(lengths, 100, 3)


def test_contiguous_ranges_cover_the_units_in_order_and_balance_cost():
    costs = [5, 1, 1, 1, 1, 1, 10, 1, 1, 2]
    for world in (1, 2, 3, 4, 16):
        ranges = vs.contiguous_ranges(costs, world)
        assert len(ranges) == world and ranges[0][0] == 0 and ranges[-1][1] == 10
        for (_, end), (start, _) in zip(ranges, ranges[1:]):
            assert end == start
    two = vs.contiguous_ranges(costs, 2)
    shares = [sum(costs[a:b]) for a, b in two]
    assert abs(shares[0] - shares[1]) <= 10


def test_prompts_are_antflys_official_retrieval_prefixes():
    assert vs.document_text(" Doc body ") == "title: none | text:  Doc body "
    assert vs.question_text("  Who? \n") == "task: search result | query: Who?"
    assert vs.MAX_TOKENS == 8192 and vs.EMBEDDING_DIM == 768


# ----------------------------------------------------------------------------
# embedding math


def test_official_embedding_is_the_projected_mean_of_final_norm_states(tiny_assets):
    from transformers import AutoModel

    embedder = embedder_for(tiny_assets)
    texts = ["Short text.", "A longer document " * 7, "Mixed CASE, digits 1234."]
    vectors, ids, flags, lengths, _ = embedder.embed_texts("document", texts)
    assert not any(flags) and lengths == [len(i) for i in ids]
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(
        model_file=str(tiny_assets["encoder"] / "tokenizer.model")
    )
    full = AutoModel.from_pretrained(
        tiny_assets["encoder"], local_files_only=True, dtype=torch.float32
    ).language_model
    for row, text in enumerate(texts):
        # Antfly's ids: BOS + SentencePiece(prompt + text) + EOS.
        encoded = [2, *processor.encode(vs.document_text(text)), 1]
        assert encoded == ids[row]
        tokens = torch.tensor([encoded])
        with torch.no_grad():
            # HF projects every token; sentence-transformers then means and
            # normalizes (prompt, BOS and EOS included).
            projected = full(
                input_ids=tokens, attention_mask=torch.ones_like(tokens)
            ).last_hidden_state[0]
        expected = F.normalize(projected.mean(dim=0), dim=-1)
        assert torch.allclose(vectors[row], expected, atol=2e-6)
        assert vectors[row].norm().item() == pytest.approx(1.0, abs=1e-5)


def test_embedding_does_not_depend_on_batch_composition(tiny_assets):
    embedder = embedder_for(tiny_assets)
    texts = [
        ("word " * n + f"end {n}.").strip() for n in (1, 3, 40, 2, 17, 90, 5, 33, 8)
    ]
    ids, _, _ = embedder.tokenize([vs.document_text(t) for t in texts])
    alone = torch.cat([embedder.forward_batch([x]) for x in ids])
    for budget, size in ((64, 2), (256, 4), (4096, 64)):
        batched, stats = embedder.embed_ids(ids, budget, size)
        assert (batched - alone).abs().max().item() < 1e-5
        assert stats["tokens"] == sum(len(x) for x in ids)
    order = [5, 0, 8, 3, 1, 7, 2, 6, 4]
    shuffled, _ = embedder.embed_ids([ids[i] for i in order], 512, 8)
    assert (shuffled - alone[order]).abs().max().item() < 1e-5


def test_overlong_inputs_are_truncated_and_flagged(tiny_assets):
    embedder = embedder_for(tiny_assets, max_tokens=16)
    vectors, ids, flags, lengths, _ = embedder.embed_texts(
        "document", ["tiny", "many words " * 20]
    )
    assert flags == [False, True] and len(ids[1]) == 16 and lengths[1] > 16
    assert ids[1][0] == 2 and ids[1][-1] == 1
    strict = embedder_for(tiny_assets, max_tokens=16, overlong="error")
    with pytest.raises(ValueError):
        strict.embed_texts("document", ["many words " * 20])
    assert torch.isfinite(vectors).all()


# ----------------------------------------------------------------------------
# precompute and store


def test_split_plan_owns_each_collection_in_its_first_row_group(tiny_assets):
    plan = vs.split_plan(tiny_assets["data"], "narrativeqa", "test")
    assert plan["rows"] == 12 and plan["collections"] == 3
    assert [len(u["owned"]) for u in plan["units"]] == [3, 0, 0]
    enwiki = vs.split_plan(tiny_assets["data"], "enwiki", "train")
    assert [len(u["owned"]) for u in enwiki["units"]] == [24, 24, 24]


def test_store_rows_are_the_official_vectors_of_each_row(tiny_assets, tiny_store):
    import pyarrow.parquet as pq

    store = vs.VectorStore(tiny_store)
    meta = json.loads((tiny_store / "store.json").read_text())
    assert meta["recipe"] == vs.RECIPE and len(meta["splits"]) == 3
    embedder = embedder_for(tiny_assets)
    for config, split in (("enwiki", "validation"), ("narrativeqa", "test")):
        table = pq.read_table(
            tiny_assets["data"] / "data" / config / f"{split}-00000-of-00001.parquet"
        ).to_pylist()
        vectors = store.split(config, split)
        manifest = vectors.manifest
        assert manifest["rows"] == len(table) == len(vectors)
        assert manifest["documents"] == sum(
            len(r["documents"]) for r in {r["collection_id"]: r for r in table}.values()
        )
        for row, record in enumerate(table):
            assert vectors.collection_id(row) == record["collection_id"]
            expected, *_ = embedder.embed_texts("document", record["documents"])
            got = torch.from_numpy(vectors.documents(row).astype(np.float32))
            assert got.shape == expected.shape
            assert (got - expected).abs().max().item() < 2e-3  # FP16 storage
            question, *_ = embedder.embed_texts("question", [record["question"]])
            got_q = torch.from_numpy(vectors.question(row).astype(np.float32))
            assert (got_q - question[0]).abs().max().item() < 2e-3
    # Rows of one collection share its stored documents.
    shared = store.split("narrativeqa", "test")
    assert np.array_equal(shared.documents(0), shared.documents(3))
    assert not np.array_equal(shared.question(0), shared.question(3))
    with pytest.raises(FileNotFoundError):
        store.split("enwiki", "test")
    identity = store.identity([("enwiki", "train"), ("enwiki", "validation")])
    assert identity["recipe"] == vs.RECIPE and len(identity["splits"]) == 2


def test_precompute_resumes_from_unit_markers_and_verify_catches_damage(
    tiny_assets, tiny_store, tmp_path
):
    store = tmp_path / "store"
    shutil.copytree(tiny_store, store)
    units = store / "enwiki" / "train" / "units"
    (units / "u00001.json").unlink()
    (units / "u00001.documents.f16").unlink()
    gemma_soft_memory.precompute(precompute_args(tiny_assets, store))
    for path in sorted(tiny_store.rglob("*")):
        if path.is_file() and path.suffix in (".f16", ".i64", ".i32"):
            twin = store / path.relative_to(tiny_store)
            assert twin.read_bytes() == path.read_bytes(), path
    verify = gemma_soft_memory.build_parser().parse_args(
        [
            "verify-store",
            "--data-root",
            str(tiny_assets["data"]),
            "--vector-store",
            str(store),
            "--splits",
            TINY_SPLITS,
        ]
    )
    assert gemma_soft_memory.verify_store(verify)
    before = vs.VectorStore(store).identity([("enwiki", "train")])
    gemma_soft_memory.precompute(precompute_args(tiny_assets, store, "--finalize-only"))
    assert vs.VectorStore(store).identity([("enwiki", "train")]) == before
    data = bytearray((units / "u00002.questions.f16").read_bytes())
    data[100] ^= 0x01
    (units / "u00002.questions.f16").write_bytes(bytes(data))
    with pytest.raises(ValueError):
        gemma_soft_memory.verify_store(verify)


def test_two_rank_precompute_writes_the_same_store(tiny_assets, tiny_store, tmp_path):
    store = tmp_path / "store"
    args = [
        "precompute",
        "--device",
        "cpu",
        "--encoder",
        str(tiny_assets["encoder"]),
        "--data-root",
        str(tiny_assets["data"]),
        "--vector-store",
        str(store),
        "--splits",
        TINY_SPLITS,
        "--batch-tokens",
        "2048",
        "--max-batch",
        "16",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"}
    torchrun = Path(sys.executable).with_name("torchrun")
    done = subprocess.run(
        [
            str(torchrun),
            "--standalone",
            "--nproc_per_node",
            "2",
            str(HERE / "gemma_soft_memory.py"),
            *args,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    # The ranks share stdout, so lines can interleave: match the ranges.
    found = re.findall(r'"unit_range": \[(\d+), (\d+)\]', done.stdout)
    ranges = sorted((int(a), int(b)) for a, b in found)
    assert len(ranges) == 2 and ranges[0][1] == ranges[1][0]
    for path in sorted(tiny_store.rglob("*")):
        if path.is_file() and path.suffix in (".f16", ".i64", ".i32"):
            assert (
                store / path.relative_to(tiny_store)
            ).read_bytes() == path.read_bytes()


def test_pooled_case_encoder_reads_the_rows_vectors(tiny_store):
    store = vs.VectorStore(tiny_store)
    encoder = gemma_soft_memory.PooledCaseEncoder(store, "cpu")
    split = store.split("narrativeqa", "test")
    rows = [
        {"config": "narrativeqa", "split": "test", "row": 1, "collection_id": 101},
        {"config": "enwiki", "split": "validation", "row": 0, "collection_id": 10_000},
    ]
    encoded = encoder.encode(rows)
    first = torch.from_numpy(split.documents(1).astype(np.float32))
    assert torch.equal(encoded["docs"][0, : len(first)], first)
    assert encoded["mask"][0, : len(first)].logical_not().all()
    second = store.split("enwiki", "validation").documents(0)
    assert encoded["mask"][1].logical_not().sum().item() == len(second)
    assert torch.equal(
        encoded["queries"][0], torch.from_numpy(split.question(1).astype(np.float32))
    )
    assert encoded["queries"].shape == (2, 768) and encoded["types"] is None
    assert encoded["stats"][0]["pooled_rows"] == len(first)
    with pytest.raises(ValueError):
        encoder.encode([{**rows[0], "collection_id": 999}])
    with pytest.raises(ValueError):
        encoder.encode(rows, grad=True)


def test_subset_keeps_columns_and_collections(tiny_assets, tmp_path):
    import pyarrow.parquet as pq

    written = vs.write_subset(
        tiny_assets["data"],
        tmp_path,
        [("enwiki", "train", 10), ("narrativeqa", "test", None)],
        seed=3,
    )
    assert [w["rows"] for w in written] == [10, 12]
    table = pq.read_table(tmp_path / "data/enwiki/train-00000-of-00001.parquet")
    source = pq.read_table(
        tiny_assets["data"] / "data/enwiki/train-00000-of-00001.parquet"
    ).to_pylist()
    by_id = {r["collection_id"]: r for r in source}
    rows = table.to_pylist()
    assert [r["collection_id"] for r in rows] == sorted(
        r["collection_id"] for r in rows
    )
    assert all(by_id[r["collection_id"]] == r for r in rows)
    again = vs.write_subset(
        tiny_assets["data"], tmp_path / "b", [("enwiki", "train", 10)], 3
    )
    assert (
        again[0]["rows"] == 10
        and pq.read_table(
            tmp_path / "b/data/enwiki/train-00000-of-00001.parquet"
        ).to_pylist()
        == rows
    )


# ----------------------------------------------------------------------------
# reference vectors


def test_reference_vectors_round_trip_and_compare(tiny_assets, tiny_store, tmp_path):
    cases = vs.select_reference_cases(
        tiny_assets["data"],
        [("enwiki", "validation"), ("narrativeqa", "test")],
        documents=6,
        questions=4,
        seed=5,
        overlong_sources=[("enwiki", "train")],
        overlong_chars=230,
    )
    kinds = [c["kind"] for c in cases]
    assert kinds.count("question") == 4 and kinds.count("document") >= 6
    assert any(c["length_bucket"] == "overlong-candidate" for c in cases)
    again = vs.select_reference_cases(
        tiny_assets["data"],
        [("enwiki", "validation"), ("narrativeqa", "test")],
        documents=6,
        questions=4,
        seed=5,
        overlong_sources=[("enwiki", "train")],
        overlong_chars=230,
    )
    assert [c["text"] for c in again] == [c["text"] for c in cases]
    embedder = embedder_for(tiny_assets, max_tokens=48)
    manifest = vs.write_reference(
        embedder, cases, tmp_path / "ref", vs.encoder_identity(tiny_assets["encoder"])
    )
    stored = vs.read_cases(tmp_path / "ref")
    assert manifest["cases"] == len(stored) == len(cases) and manifest["overlong"] >= 1
    assert manifest["tokenizer"]["kind"] == vs.TOKENIZER_KIND
    reference = vs.read_vectors(tmp_path / "ref" / "vectors.f32", len(stored))
    assert stored[0]["task_type"] in (vs.DOCUMENT_TASK, vs.QUERY_TASK)
    assert all(
        c["antfly_expected"] == ("reject" if c["overlong"] else "vector")
        for c in stored
    )
    same = vs.compare_vectors(stored, reference, reference.copy())
    assert same["passed"] and same["min"] == pytest.approx(1.0, abs=1e-6)
    # Antfly rejects the overlong inputs: NaN rows there are expected.
    rejected = reference.copy()
    overlong = [i for i, c in enumerate(stored) if c["overlong"]]
    rejected[overlong] = np.nan
    report = vs.compare_vectors(stored, reference, rejected)
    assert report["passed"] and report["rejected_as_expected"] == overlong
    missing = rejected.copy()
    normal = next(i for i, c in enumerate(stored) if not c["overlong"])
    missing[normal] = np.nan
    assert not vs.compare_vectors(stored, reference, missing)["passed"]
    noisy = reference + np.random.default_rng(0).normal(
        0, 0.05, reference.shape
    ).astype(np.float32)
    report = vs.compare_vectors(stored, reference, noisy)
    assert not report["passed"] and report["min"] < 0.999 and len(report["worst"]) > 0
    # The store's own rows for the same cases (computed at 8192 tokens).
    full = embedder_for(tiny_assets)
    vs.write_reference(
        full, vs.read_cases(tmp_path / "ref"), tmp_path / "ref8k", {"path": "tiny"}
    )
    cases8k = vs.read_cases(tmp_path / "ref8k")
    rows = vs.store_case_vectors(vs.VectorStore(tiny_store), cases8k)
    ref8k = vs.read_vectors(tmp_path / "ref8k" / "vectors.f32", len(cases8k))
    report = vs.compare_vectors(cases8k, ref8k, rows)
    assert report["passed"] and report["compared"] == len(cases8k)
    assert report["min"] > 0.9999  # FP16 storage only
    # The command records the reference's tokenizer and refuses to compare a
    # store with a reference tokenized another way.
    args = argparse.Namespace(
        reference=tmp_path / "ref8k",
        other=None,
        store=tiny_store,
        antfly_url=None,
        model=None,
        http_batch=16,
        threshold=0.999,
        output=None,
    )
    report = gemma_soft_memory.compare_vectors_command(args)
    assert report["reference_tokenizer"]["kind"] == vs.TOKENIZER_KIND
    manifest_path = tmp_path / "ref8k" / "manifest.json"
    stale = json.loads(manifest_path.read_text())
    del stale["tokenizer"]
    manifest_path.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="tokenizer"):
        gemma_soft_memory.compare_vectors_command(args)


# ----------------------------------------------------------------------------
# Antfly's SentencePiece tokenization


def local_tokenizer_model():
    path = gemma_soft_memory.DEFAULT_ASSETS["encoder"] / vs.TOKENIZER_FILE
    if not path.exists():
        pytest.skip("the local EmbeddingGemma 2 tokenizer.model is not on this machine")
    return path


def test_sentencepiece_matches_user_defined_pieces_whole_unlike_tokenizer_json():
    tokenizer = vs.AntflyTokenizer(local_tokenizer_model())
    text = "title: none | text: <b>Bold</b> said" + " " * 40 + "then\n\n\n\tgo </td>"
    pieces = tokenizer.pieces(text)
    for whole in ("<b>", "</b>", "</td>", "\n\n\n", "\t"):
        assert whole in pieces, (whole, pieces)
    runs = [p for p in pieces if set(p) == {"\u2581"}]
    assert max(len(p) for p in runs) >= 31  # a long run of spaces is one piece
    ids = tokenizer.encode([text])[0]
    assert ids[0] == tokenizer.bos == 2 and ids[-1] == tokenizer.eos == 1
    assert ids[1:-1] == tokenizer.processor.encode(text)
    assert tokenizer.identity() == {
        "kind": vs.TOKENIZER_KIND,
        "file": "tokenizer.model",
        "sha256": vs.sha256_file(tokenizer.path),
    }
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(tokenizer.path.parent, local_files_only=True)
    assert hf(text, add_special_tokens=True)["input_ids"] != ids  # the reason


def test_stores_built_with_another_tokenizer_are_refused(
    tiny_assets, tiny_store, tmp_path
):
    store = tmp_path / "store"
    shutil.copytree(tiny_store, store)
    manifest_path = store / "enwiki" / "validation" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["tokenizer"]["kind"] == vs.TOKENIZER_KIND
    expected = vs.sha256_file(tiny_assets["encoder"] / "tokenizer.model")
    assert manifest["tokenizer"]["sha256"] == expected
    assert (
        json.loads((store / "store.json").read_text())["tokenizer"]["sha256"]
        == expected
    )
    assert (
        vs.VectorStore(store).identity([("enwiki", "validation")])["tokenizer"]["kind"]
        == vs.TOKENIZER_KIND
    )
    targets = [("enwiki", "validation")]
    assert vs.verify_targets(store, targets, tokenizer_sha256=expected)
    with pytest.raises(ValueError):
        vs.verify_targets(store, targets, tokenizer_sha256="0" * 64)
    manifest["tokenizer"] = {"kind": "hf-tokenizer.json", "sha256": "x"}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="tokenizer"):
        vs.VectorStore(store).split("enwiki", "validation")
    with pytest.raises(ValueError, match="tokenizer"):
        vs.verify_targets(store, targets)
    del manifest["tokenizer"]  # a store written before the switch
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="tokenizer"):
        vs.VectorStore(store).split("enwiki", "validation")


def test_a_failed_http_batch_is_recorded_and_the_rest_continue(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    cases = [{"kind": "document", "text": f"doc {i}"} for i in range(3)] + [
        {"kind": "question", "text": "q?"}
    ]
    calls = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=0):
        body = json.loads(request.data)
        calls.append(body)
        if body["task_type"] == vs.DOCUMENT_TASK and len(calls) == 1:
            raise urllib.error.HTTPError(
                request.full_url, 503, "busy", {}, io.BytesIO(b"overloaded")
            )
        data = [
            {"index": i, "embedding": [1.0] + [0.0] * 767}
            for i in range(len(body["input"]))
        ]
        return Response(json.dumps({"data": data}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    other, errors = vs.fetch_antfly("http://antfly.invalid/ai/v1", "m", cases, batch=2)
    assert len(calls) == 3  # 2 document batches + 1 question batch
    assert set(errors) == {0, 1} and errors[0]["status"] == 503
    assert errors[0]["body"] == "overloaded"
    assert np.isnan(other[0]).all() and np.isnan(other[1]).all()
    assert other[2][0] == 1.0 and other[3][0] == 1.0
