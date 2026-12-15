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

"""Pooled EmbeddingGemma 2 vector store for ``gemma_soft_memory.py``.

One 768-wide FP16 vector per Memorilla-Data document and per question,
computed exactly as Antfly's EmbeddingGemma 2 embedder computes it
(``zig/pkg/inference/src/models/embedding_gemma2.zig``, the grouped pipeline
and ``server/model_manager.zig``):

- text = the official task prompt + the text, concatenated without a
  separator: ``"title: none | text: " + document`` (``RETRIEVAL_DOCUMENT``)
  and ``"task: search result | query: " + question.strip()``
  (``RETRIEVAL_QUERY``); documents are used verbatim (upstream Memorilla
  embeds ``str(doc)``, questions ``str(question).strip()``);
- tokens = ``[BOS] + SentencePiece(tokenizer.model).encode(prompt + text) +
  [EOS]``, as Antfly tokenizes Gemma models (``AntflyTokenizer``; HF
  tokenizer.json splits the model's user-defined pieces such as ``<b>`` and
  runs of spaces differently, so it is not used). Antfly's limit is 8192
  tokens INCLUDING prompt, BOS and EOS and it REJECTS longer input
  (``reject_truncation``/``strict_max_length``; the OpenAPI text: "Overflow is
  rejected without truncation"). The store must hold a vector for every
  document, so an overlong document is truncated (BOS + the first 8190
  content tokens + EOS) and listed in the manifest (``--overlong error``
  refuses instead). Manifests, ``store.json`` and unit markers record the
  tokenizer (kind and sha256 of tokenizer.model); readers refuse others;
- vector = mean of the final RMS-normalized 512-wide states over the
  attention mask (prompt, BOS and EOS included), then the 512->768
  ``embedding_projection`` (no bias), then L2 normalization in FP32, all 768
  dimensions kept, stored as little-endian FP16. (HF projects every token and
  sentence-transformers then means; the mean commutes with the bias-free
  projection, Antfly means first, and so does this module.)

Store layout (``SCHEMA``), one directory per ``<config>/<split>``:

- ``units/uNNNNN.{documents.f16,questions.f16,collections.i64,json}``: one
  unit per parquet row group (in sorted shard order). ``documents`` holds the
  vectors [n, 768] of the collections FIRST seen in that row group (rows of a
  collection share its documents, as upstream: "each collection is embedded
  once, from the first row that carries it"), collection after collection in
  row order, each collection's documents in their original order;
  ``collections`` holds int64 [c, 2] ``(collection_id, document_count)`` in
  the same order; ``questions`` holds one vector per row of the row group.
  The JSON marker is written last and makes the unit complete (resume skips
  it); it carries every file's sha256 and the unit's throughput.
- ``collections.i64``: int64 [C, 4] ``(collection_id ascending, unit,
  start row in the unit's documents file, document count)``.
- ``row_collection.i32``: int32 [R] row -> position in ``collections.i64``.
- ``manifest.json``: counts, shapes, dtypes, sha256 of every file, the
  encoder weights' sha256, the recipe strings and the overlong list.

``store.json`` at the root lists the finalized splits with their manifest
sha256. Random access from ``(config, split, row)``: ``row_collection[row]``
-> ``collections.i64`` row -> ``(unit, start, count)`` -> memory-mapped slice
of the unit's documents file; the question is row ``row - unit.row_start`` of
the unit's questions file.
"""

from __future__ import annotations

import bisect
import datetime
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

SCHEMA = "antfly.memorilla.gemma-pooled-vectors.v1"
REFERENCE_SCHEMA = "antfly.memorilla.gemma-pooled-reference-vectors.v1"
RECIPE = (
    "embeddinggemma2-official-prompt-sentencepiece-mean-final-norm-over-mask"
    "-project-768-l2-fp16-v2"
)
# Antfly's Gemma tokenization (server/model_manager.zig tokenizerGemmaCompat,
# tokenizerKindWithArtifacts: any model directory whose path contains
# "gemma"): SentencePiece over ``tokenizer.model``, whose 6,410 user-defined
# pieces (HTML tags, runs of spaces, tabs and newlines) match whole, wrapped
# as BOS + encode(prompt + text) + EOS. HF ``tokenizer.json`` splits those
# pieces differently (9 of 101 reference documents moved to cosine 0.958).
TOKENIZER_KIND = "sentencepiece-tokenizer.model-bos-encode-eos-v1"
TOKENIZER_FILE = "tokenizer.model"
DOCUMENT_PROMPT = "title: none | text: "
QUERY_PROMPT = "task: search result | query: "
DOCUMENT_TASK, QUERY_TASK = "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"
PROMPTS = {"document": DOCUMENT_PROMPT, "question": QUERY_PROMPT}
TASKS = {"document": DOCUMENT_TASK, "question": QUERY_TASK}
MAX_TOKENS = 8192  # Antfly maxTextSequenceLength() for embedding_gemma2
EMBEDDING_DIM = 768
ENCODER_HIDDEN = 512
ENCODER_REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
ENCODER_WEIGHTS_SHA256 = (
    "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"
)
OVERLONG_RULES = ("truncate", "error")
TRUNCATION_RULE = (
    "hf-tokenizer-truncation-bos-first-8190-content-tokens-eos;"
    " antfly-rejects-these-inputs"
)
TEXT_RULE = "document-verbatim-question-stripped-prompt-concatenated-v1"
POOLING_RULE = "mean-final-norm-512-over-attention-mask-incl-prompt-bos-eos-then-project-768-then-l2-fp32-v1"
UNIT_RULE = "one-unit-per-parquet-row-group-collections-owned-by-first-row-v1"
SHARD_NAME = re.compile(r"-(\d+)-of-(\d+)\.parquet$")
ROW_DTYPE = "<f2"
COLLECTION_FIELDS = ("collection_id", "unit", "start", "count")


def now():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path, block=1 << 24):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def write_array(path, array, dtype):
    """Little-endian raw array, written to ``.partial`` then renamed ->
    ``{"sha256", "bytes", "shape", "dtype"}``."""
    path = Path(path)
    data = np.ascontiguousarray(np.asarray(array).astype(dtype, copy=False))
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        data.tofile(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return {
        "sha256": sha256_file(path),
        "bytes": int(data.nbytes),
        "shape": list(data.shape),
        "dtype": np.dtype(dtype).str,
    }


# ----------------------------------------------------------------------------
# parquet splits


def split_files(root, config, split):
    """Sorted parquet shards of ``data/<config>/<split>-*.parquet``."""
    return sorted((Path(root) / "data" / config).glob(f"{split}-*.parquet"))


def split_complete(files):
    """Whether ``<split>-XXXXX-of-YYYYY.parquet`` shards cover every index
    (upstream ``data.split_complete``); unnamed files count as complete."""
    shards = [m for f in files if (m := SHARD_NAME.search(f.name))]
    if not shards:
        return bool(files)
    totals = {int(m.group(2)) for m in shards}
    return len(totals) == 1 and {int(m.group(1)) for m in shards} == set(
        range(totals.pop())
    )


def available_splits(root):
    """Every complete ``(config, split)`` under ``root/data`` (sorted)."""
    found = []
    base = Path(root) / "data"
    for directory in sorted(p for p in base.iterdir() if p.is_dir()):
        names = sorted({f.name.split("-")[0] for f in directory.glob("*.parquet")})
        for split in names:
            if split_complete(split_files(root, directory.name, split)):
                found.append((directory.name, split))
    return found


def split_units(root, config, split):
    """Row groups of one split in shard order -> unit dicts (metadata only):
    ``path``, ``group``, ``row_start``, ``rows`` and ``document_bytes`` (the
    uncompressed size of the documents column chunk)."""
    import pyarrow.parquet as pq

    files = split_files(root, config, split)
    if not files or not split_complete(files):
        raise FileNotFoundError(f"{config}/{split} is missing or incomplete")
    units, start = [], 0
    for path in files:
        metadata = pq.ParquetFile(path).metadata
        names = [metadata.schema.column(i).path for i in range(metadata.num_columns)]
        columns = [i for i, n in enumerate(names) if n.split(".")[0] == "documents"]
        for group in range(metadata.num_row_groups):
            rows = metadata.row_group(group).num_rows
            if not rows:
                continue
            size = sum(
                metadata.row_group(group).column(i).total_uncompressed_size
                for i in columns
            )
            units.append(
                {
                    "path": str(path),
                    "group": group,
                    "row_start": start,
                    "rows": rows,
                    "document_bytes": int(size),
                }
            )
            start += rows
    return units


def read_group(path, group, columns):
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).read_row_group(group, columns=list(columns))


def split_plan(root, config, split):
    """Units of a split plus each unit's OWNED rows: the rows (local indices,
    row order) whose collection is first seen there. Reads only the
    ``collection_id`` column. -> ``{"config", "split", "rows", "collections",
    "units"}`` where every unit gains ``owned`` (list) and ``cost``."""
    units = split_units(root, config, split)
    seen = set()
    for index, unit in enumerate(units):
        table = read_group(unit["path"], unit["group"], ["collection_id"])
        ids = table.column("collection_id").to_numpy()
        if len(ids) != unit["rows"]:
            raise ValueError("row group size differs from its metadata")
        owned = []
        for local, cid in enumerate(ids.tolist()):
            if cid not in seen:
                seen.add(cid)
                owned.append(local)
        unit["index"] = index
        unit["owned"] = owned
        # Documents dominate: the row group's document bytes scaled to the
        # rows it owns (rows of one collection carry identical documents).
        unit["cost"] = (
            unit["document_bytes"] * len(owned) / unit["rows"] + 64 * unit["rows"]
        )
    return {
        "config": config,
        "split": split,
        "rows": sum(u["rows"] for u in units),
        "collections": len(seen),
        "units": units,
    }


def contiguous_ranges(costs, world):
    """Balanced contiguous partition of ``costs`` into ``world`` ranges: unit
    ``i`` goes to the rank whose share of the total contains the midpoint of
    its cumulative cost. -> list of ``(start, end)`` per rank."""
    if world < 1:
        raise ValueError("world size must be positive")
    total = float(sum(costs))
    owners, running = [], 0.0
    for cost in costs:
        middle = running + cost / 2
        running += cost
        owner = min(world - 1, int(world * middle / total)) if total > 0 else 0
        owners.append(owner)
    ranges = []
    for rank in range(world):
        members = [i for i, o in enumerate(owners) if o == rank]
        start = members[0] if members else (ranges[-1][1] if ranges else 0)
        ranges.append((start, members[-1] + 1 if members else start))
    return ranges


# ----------------------------------------------------------------------------
# texts, tokens, batching


def document_text(text):
    return DOCUMENT_PROMPT + str(text)


def question_text(text):
    return QUERY_PROMPT + str(text).strip()


def render_text(kind, text):
    return document_text(text) if kind == "document" else question_text(text)


def fit_ids(ids, limit, eos_id, rule="truncate"):
    """Ids with ``<bos> ... <eos>`` -> ``(ids, overlong)``. Within ``limit``
    the ids are kept; longer ones are cut to BOS + the first ``limit - 2``
    content ids + EOS (``truncate``) or refused (``error``)."""
    ids = list(ids)
    if len(ids) <= limit:
        return ids, False
    if rule == "error":
        raise ValueError(f"input of {len(ids)} tokens exceeds the {limit}-token limit")
    if rule != "truncate" or limit < 3 or ids[-1] != eos_id:
        raise ValueError("cannot truncate: unknown rule or missing trailing EOS")
    return ids[: limit - 1] + [eos_id], True


def length_batches(lengths, max_tokens, max_batch):
    """Indices grouped into batches by descending length (ties by index) so
    that ``longest * size <= max_tokens`` (a single overlong item still gets
    its own batch) and ``size <= max_batch``. Deterministic."""
    order = sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i))
    batches, current, longest = [], [], 0
    for index in order:
        length = int(lengths[index])
        wider = max(longest, length)
        if current and (
            wider * (len(current) + 1) > max_tokens or len(current) >= max_batch
        ):
            batches.append(current)
            current, wider = [], length
        current.append(index)
        longest = wider
    if current:
        batches.append(current)
    return batches


class AntflyTokenizer:
    """Antfly's Gemma tokenization (``TOKENIZER_KIND``): SentencePiece over
    ``tokenizer.model`` (identity normalization apart from spaces -> U+2581,
    no dummy prefix, byte fallback, user-defined pieces matched whole) ->
    ``[BOS] + encode(text) + [EOS]`` per text."""

    def __init__(self, model_file, threads=-1):
        import sentencepiece as spm

        self.path = Path(model_file)
        self.processor = spm.SentencePieceProcessor(model_file=str(self.path))
        self.bos, self.eos = self.processor.bos_id(), self.processor.eos_id()
        self.pad = max(self.processor.pad_id(), 0)
        if self.bos < 0 or self.eos < 0:
            raise ValueError("tokenizer.model has no BOS or EOS")
        self.threads = int(threads)
        self.sha256 = sha256_file(self.path)

    def encode(self, texts):
        """Texts -> id lists with BOS and EOS."""
        texts = list(texts)
        if not texts:
            return []
        pieces = self.processor.encode(texts, num_threads=self.threads)
        return [[self.bos, *ids, self.eos] for ids in pieces]

    def pieces(self, text):
        return self.processor.encode(text, out_type=str)

    def identity(self):
        return {"kind": TOKENIZER_KIND, "file": TOKENIZER_FILE, "sha256": self.sha256}


def tokenizer_identity(encoder_dir):
    """``{"kind", "file", "sha256"}`` of an encoder directory's tokenizer.model."""
    path = Path(encoder_dir) / TOKENIZER_FILE
    return {"kind": TOKENIZER_KIND, "file": TOKENIZER_FILE, "sha256": sha256_file(path)}


def check_tokenizer(manifest, where, expected_sha256=None):
    """Refuse vectors computed with another tokenizer (a store or reference
    set written before the SentencePiece switch records none)."""
    recorded = manifest.get("tokenizer") or {}
    if recorded.get("kind") != TOKENIZER_KIND:
        raise ValueError(
            f"{where} was built with tokenizer {recorded.get('kind')!r}, not"
            f" {TOKENIZER_KIND!r} (Antfly's SentencePiece tokenization); rebuild it"
        )
    if expected_sha256 is not None and recorded.get("sha256") != expected_sha256:
        raise ValueError(f"{where} was built with another tokenizer.model")
    return recorded


class OfficialEmbedder:
    """Antfly's EmbeddingGemma 2 text embedding on top of the HF text model.

    ``text_model`` is the ``EmbeddingGemma2TextModel``; its
    ``embedding_projection`` is copied out (FP32) and replaced by an identity
    so ``last_hidden_state`` is the final-norm output (512). ``tokenizer`` is
    an ``AntflyTokenizer`` (SentencePiece, as Antfly tokenizes)."""

    def __init__(
        self,
        text_model,
        tokenizer,
        device="cpu",
        max_tokens=MAX_TOKENS,
        overlong="truncate",
    ):
        from torch import nn

        if overlong not in OVERLONG_RULES:
            raise ValueError(f"overlong rule must be one of {OVERLONG_RULES}")
        projection = text_model.embedding_projection
        if isinstance(projection, nn.Identity):
            raise ValueError("text model already lost its projection")
        if projection.bias is not None:
            raise ValueError("the embedding projection must be bias-free")
        self.device = torch.device(device)
        self.weight = projection.weight.detach().float().to(self.device).clone()
        if self.weight.shape[0] != EMBEDDING_DIM:
            raise ValueError("the embedding projection is not 768 wide")
        text_model.embedding_projection = nn.Identity()
        self.text_model = text_model.to(self.device).eval().requires_grad_(False)
        self.dtype = next(text_model.parameters()).dtype
        if not isinstance(tokenizer, AntflyTokenizer):
            raise TypeError(
                "the embedder tokenizes with AntflyTokenizer (SentencePiece)"
            )
        self.tokenizer = tokenizer
        self.max_tokens, self.overlong = int(max_tokens), overlong
        self.bos, self.eos, self.pad = tokenizer.bos, tokenizer.eos, tokenizer.pad
        probe = tokenizer.encode(["probe"])[0]
        if probe[0] != self.bos or probe[-1] != self.eos or len(probe) < 3:
            raise ValueError("encoder tokenizer does not wrap <bos> ids <eos>")

    @classmethod
    def load(cls, encoder_dir, device="cpu", dtype=None, **kwargs):
        from transformers import AutoModel

        device = torch.device(device)
        if dtype is None:
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        tokenizer = AntflyTokenizer(Path(encoder_dir) / TOKENIZER_FILE)
        model = AutoModel.from_pretrained(
            encoder_dir, local_files_only=True, dtype=dtype
        )
        text_model = model.language_model
        del model
        return cls(text_model, tokenizer, device=device, **kwargs)

    def tokenize(self, texts):
        """Rendered texts -> ``(ids lists with BOS/EOS, overlong flags,
        untruncated lengths)``."""
        texts = list(texts)
        if not texts:
            return [], [], []
        raw = self.tokenizer.encode(texts)
        fitted, flags, lengths = [], [], []
        for ids in raw:
            kept, overlong = fit_ids(ids, self.max_tokens, self.eos, self.overlong)
            fitted.append(kept)
            flags.append(overlong)
            lengths.append(len(ids))
        return fitted, flags, lengths

    @torch.inference_mode()
    def forward_batch(self, id_lists):
        """One right-padded batch -> FP32 unit vectors [n, 768] on CPU."""
        longest = max(len(ids) for ids in id_lists)
        ids = torch.full((len(id_lists), longest), self.pad, dtype=torch.long)
        mask = torch.zeros((len(id_lists), longest), dtype=torch.long)
        for row, values in enumerate(id_lists):
            ids[row, : len(values)] = torch.tensor(values, dtype=torch.long)
            mask[row, : len(values)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        hidden = self.text_model(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = mask.to(torch.float32)
        pooled = (hidden.float() * weights[..., None]).sum(dim=1) / weights.sum(
            dim=1, keepdim=True
        )
        projected = pooled @ self.weight.T
        vectors = F.normalize(projected, p=2, dim=-1)
        if not torch.isfinite(vectors).all():
            raise ValueError("encoder produced a nonfinite embedding")
        return vectors.cpu()

    def embed_ids(self, id_lists, batch_tokens, max_batch):
        """Vectors in input order (length-bucketed batches) and counters."""
        vectors = torch.zeros((len(id_lists), EMBEDDING_DIM), dtype=torch.float32)
        stats = {"items": len(id_lists), "tokens": 0, "padded_tokens": 0, "batches": 0}
        lengths = [len(ids) for ids in id_lists]
        for batch in length_batches(lengths, batch_tokens, max_batch):
            vectors[batch] = self.forward_batch([id_lists[i] for i in batch])
            stats["batches"] += 1
            stats["tokens"] += sum(lengths[i] for i in batch)
            stats["padded_tokens"] += max(lengths[i] for i in batch) * len(batch)
        return vectors, stats

    def embed_texts(self, kind, texts, batch_tokens=16384, max_batch=64):
        """Raw texts of one kind -> ``(vectors [n, 768] FP32, ids, overlong
        flags, untruncated lengths, stats)``."""
        rendered = [render_text(kind, t) for t in texts]
        ids, flags, lengths = self.tokenize(rendered)
        vectors, stats = self.embed_ids(ids, batch_tokens, max_batch)
        return vectors, ids, flags, lengths, stats


def weights_sha256(directory):
    files = sorted(Path(directory).glob("*.safetensors"))
    if not files:
        raise ValueError(f"no safetensors weights in {directory}")
    return {path.name: sha256_file(path) for path in files}


def encoder_identity(directory):
    directory = Path(directory)
    digests = weights_sha256(directory)
    receipt = directory / "embeddinggemma2_receipt.json"
    revision = None
    if receipt.exists():
        revision = json.loads(receipt.read_text()).get("revision")
    pinned = digests.get("model.safetensors") == ENCODER_WEIGHTS_SHA256
    return {
        "path": str(directory),
        "weights_sha256": digests,
        "tokenizer": tokenizer_identity(directory),
        "receipt_revision": revision,
        "pinned_revision": ENCODER_REVISION,
        "matches_pinned_weights": pinned,
    }


# ----------------------------------------------------------------------------
# precompute


def unit_name(index):
    return f"u{int(index):05d}"


def unit_marker(directory, index):
    return Path(directory) / "units" / f"{unit_name(index)}.json"


CHUNK_DOCUMENTS = 65536


def encode_unit(
    embedder,
    plan,
    unit,
    directory,
    batch_tokens,
    max_batch,
    log=None,
    chunk_docs=CHUNK_DOCUMENTS,
):
    """Embed one unit's owned documents and every question of its rows and
    write its files (marker last) -> the marker dict."""
    started = time.monotonic()
    table = read_group(
        unit["path"], unit["group"], ["collection_id", "question", "documents"]
    )
    ids = table.column("collection_id").to_pylist()
    questions = [str(q) for q in table.column("question").to_pylist()]
    owned = unit["owned"]
    owned_docs = table.column("documents").take(owned).to_pylist() if owned else []
    collections, documents = [], []
    seen = set()
    for local, texts in zip(owned, owned_docs):
        texts = texts or []
        if not texts:
            raise ValueError(
                f"{plan['config']}/{plan['split']} collection {ids[local]} has no documents"
            )
        if ids[local] in seen:
            raise ValueError("a collection is owned twice inside one unit")
        seen.add(ids[local])
        collections.append((int(ids[local]), len(texts)))
        documents.extend(str(t) for t in texts)
    # Questions: one vector per row; identical texts are embedded once.
    rendered = [question_text(q) for q in questions]
    unique = list(dict.fromkeys(rendered))
    position = {text: i for i, text in enumerate(unique)}
    # Documents in fixed chunks (bounded host memory for the 1M-document
    # factkg units): tokenize, length-bucket, embed, store FP16.
    doc_rows = np.zeros((len(documents), EMBEDDING_DIM), dtype=ROW_DTYPE)
    doc_flags, doc_lengths = [], []
    doc_stats = {"tokens": 0, "padded_tokens": 0, "batches": 0}
    tokenize_seconds = 0.0
    for start in range(0, len(documents), chunk_docs):
        piece = documents[start : start + chunk_docs]
        began = time.monotonic()
        ids, flags, lengths = embedder.tokenize([document_text(t) for t in piece])
        tokenize_seconds += time.monotonic() - began
        vectors, stats = embedder.embed_ids(ids, batch_tokens, max_batch)
        doc_rows[start : start + len(piece)] = vectors.numpy().astype(ROW_DTYPE)
        doc_flags.extend(flags)
        doc_lengths.extend(lengths)
        for key in doc_stats:
            doc_stats[key] += stats[key]
        del ids, vectors
    began = time.monotonic()
    question_ids, question_flags, question_lengths = embedder.tokenize(unique)
    tokenize_seconds += time.monotonic() - began
    q_vectors, q_stats = embedder.embed_ids(question_ids, batch_tokens, max_batch)
    q_rows = q_vectors[[position[t] for t in rendered]]
    encoded = time.monotonic()
    units_dir = Path(directory) / "units"
    units_dir.mkdir(parents=True, exist_ok=True)
    name = unit_name(unit["index"])
    files = {
        "documents": write_array(
            units_dir / f"{name}.documents.f16", doc_rows, ROW_DTYPE
        ),
        "questions": write_array(
            units_dir / f"{name}.questions.f16", q_rows.numpy(), ROW_DTYPE
        ),
        "collections": write_array(
            units_dir / f"{name}.collections.i64",
            np.array(collections, dtype=np.int64).reshape(-1, 2),
            "<i8",
        ),
    }
    overlong, offset = [], 0
    for cid, count in collections:
        for k in range(count):
            if doc_flags[offset + k]:
                overlong.append(
                    {
                        "collection_id": cid,
                        "document": k,
                        "tokens": doc_lengths[offset + k],
                    }
                )
        offset += count
    overlong_questions = [
        {"row": unit["row_start"] + local, "tokens": question_lengths[position[text]]}
        for local, text in enumerate(rendered)
        if question_flags[position[text]]
    ]
    seconds = time.monotonic() - started
    tokens = doc_stats["tokens"] + q_stats["tokens"]
    marker = {
        "schema": SCHEMA,
        "unit": unit["index"],
        "source": {"path": Path(unit["path"]).name, "row_group": unit["group"]},
        "row_start": unit["row_start"],
        "rows": unit["rows"],
        "documents": len(documents),
        "collections": len(collections),
        "questions_unique": len(unique),
        "files": files,
        "tokenizer": embedder.tokenizer.identity(),
        "overlong": overlong,
        "overlong_questions": overlong_questions,
        "document_tokens": doc_stats["tokens"],
        "document_padded_tokens": doc_stats["padded_tokens"],
        "question_tokens": q_stats["tokens"],
        "seconds": round(seconds, 3),
        "tokenize_seconds": round(tokenize_seconds, 3),
        "chunk_documents": int(chunk_docs),
        "docs_per_second": round(len(documents) / max(seconds, 1e-9), 1),
        "tokens_per_second": round(tokens / max(seconds, 1e-9), 1),
        "encoder_tokens_per_second": round(
            tokens / max(encoded - started - tokenize_seconds, 1e-9), 1
        ),
    }
    write_json(unit_marker(directory, unit["index"]), marker)
    if log is not None:
        log(
            "unit",
            config=plan["config"],
            split=plan["split"],
            **{
                k: v
                for k, v in marker.items()
                if k
                not in (
                    "files",
                    "overlong",
                    "overlong_questions",
                    "schema",
                    "tokenizer",
                )
            },
            overlong=len(overlong),
            overlong_questions=len(overlong_questions),
        )
    return marker


def unit_complete(directory, unit, verify=False, tokenizer_sha256=None):
    marker = unit_marker(directory, unit["index"])
    if not marker.exists():
        return False
    data = json.loads(marker.read_text())
    if data.get("schema") != SCHEMA or data["rows"] != unit["rows"]:
        raise ValueError(f"{marker} does not belong to this split's unit")
    check_tokenizer(data, str(marker), tokenizer_sha256)
    if verify:
        for kind, entry in data["files"].items():
            path = marker.parent / f"{unit_name(unit['index'])}.{kind}.{suffix(kind)}"
            if sha256_file(path) != entry["sha256"]:
                raise ValueError(f"{path} differs from its marker digest")
    return True


def suffix(kind):
    return "i64" if kind == "collections" else "f16"


def finalize_split(root, store, config, split, encoder, settings):
    """Index files and manifest of one split whose units are all complete."""
    directory = Path(store) / config / split
    plan_units = split_units(root, config, split)
    markers = []
    for index, unit in enumerate(plan_units):
        unit["index"] = index
        path = unit_marker(directory, index)
        if not path.exists():
            raise FileNotFoundError(f"{config}/{split} unit {index} is not complete")
        marker = json.loads(path.read_text())
        if marker["rows"] != unit["rows"] or marker["row_start"] != unit["row_start"]:
            raise ValueError(f"{path} disagrees with the parquet row groups")
        check_tokenizer(marker, str(path), encoder["tokenizer"]["sha256"])
        markers.append(marker)
    table = []
    for marker in markers:
        name = unit_name(marker["unit"])
        pairs = np.fromfile(
            directory / "units" / f"{name}.collections.i64", dtype="<i8"
        ).reshape(-1, 2)
        start = 0
        for cid, count in pairs.tolist():
            table.append((cid, marker["unit"], start, count))
            start += count
        if start != marker["documents"]:
            raise ValueError(f"{name} collection counts disagree with its documents")
    table.sort(key=lambda r: r[0])
    collections = np.array(table, dtype=np.int64).reshape(-1, 4)
    ids = collections[:, 0]
    if len(ids) > 1 and not bool((ids[1:] > ids[:-1]).all()):
        raise ValueError("a collection id is owned by two units")
    rows = []
    for unit in plan_units:
        column = read_group(unit["path"], unit["group"], ["collection_id"])
        rows.append(column.column("collection_id").to_numpy())
    row_ids = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    positions = np.searchsorted(ids, row_ids)
    if len(row_ids) and (
        bool((positions >= len(ids)).any()) or bool((ids[positions] != row_ids).any())
    ):
        raise ValueError("a row's collection has no stored documents")
    files = {
        "collections.i64": write_array(
            directory / "collections.i64", collections, "<i8"
        ),
        "row_collection.i32": write_array(
            directory / "row_collection.i32", positions.astype(np.int32), "<i4"
        ),
    }
    units = []
    for marker in markers:
        name = unit_name(marker["unit"])
        for kind, entry in marker["files"].items():
            files[f"units/{name}.{kind}.{suffix(kind)}"] = entry
        units.append(
            {
                "unit": marker["unit"],
                "source": marker["source"],
                "row_start": marker["row_start"],
                "rows": marker["rows"],
                "documents": marker["documents"],
                "collections": marker["collections"],
            }
        )
    documents = int(collections[:, 3].sum()) if len(collections) else 0
    overlong = [
        {"unit": m["unit"], **entry} for m in markers for entry in m["overlong"]
    ]
    overlong_questions = [
        {"unit": m["unit"], **entry}
        for m in markers
        for entry in m.get("overlong_questions", [])
    ]
    manifest = {
        "schema": SCHEMA,
        "config": config,
        "split": split,
        "recipe": RECIPE,
        "text_rule": TEXT_RULE,
        "pooling_rule": POOLING_RULE,
        "unit_rule": UNIT_RULE,
        "document_prompt": DOCUMENT_PROMPT,
        "question_prompt": QUERY_PROMPT,
        "max_tokens": settings["max_tokens"],
        "overlong_rule": settings["overlong"],
        "truncation_rule": TRUNCATION_RULE,
        "dimensions": EMBEDDING_DIM,
        "vector_dtype": np.dtype(ROW_DTYPE).str,
        "rows": int(len(row_ids)),
        "collections": int(len(collections)),
        "documents": documents,
        "collection_fields": list(COLLECTION_FIELDS),
        "encoder": encoder,
        "tokenizer": encoder["tokenizer"],
        "compute_dtype": settings["dtype"],
        "units": units,
        "overlong": overlong,
        "overlong_questions": overlong_questions,
        "document_tokens": sum(m["document_tokens"] for m in markers),
        "question_tokens": sum(m["question_tokens"] for m in markers),
        "files": files,
        "finalized": now(),
    }
    # Training resume and evaluation pin the manifest bytes. Rebuilding an
    # unchanged index must not invalidate them just because time has passed.
    path = directory / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous == {**manifest, "finalized": previous.get("finalized")}:
            return previous
    write_json(path, manifest)
    return manifest


def update_store_json(store, manifests, encoder):
    """Merge finalized splits into ``store.json``."""
    path = Path(store) / "store.json"
    current = json.loads(path.read_text()) if path.exists() else {}
    if current and current.get("recipe") != RECIPE:
        raise ValueError("store.json was written with another recipe")
    if current:
        check_tokenizer(current, str(path), encoder["tokenizer"]["sha256"])
    splits = {(s["config"], s["split"]): s for s in current.get("splits", [])}
    for manifest in manifests:
        key = (manifest["config"], manifest["split"])
        splits[key] = {
            "config": key[0],
            "split": key[1],
            "rows": manifest["rows"],
            "collections": manifest["collections"],
            "documents": manifest["documents"],
            "manifest_sha256": sha256_file(
                Path(store) / key[0] / key[1] / "manifest.json"
            ),
        }
    ordered = [splits[k] for k in sorted(splits)]
    value = {
        "schema": SCHEMA,
        "recipe": RECIPE,
        "dimensions": EMBEDDING_DIM,
        "vector_dtype": np.dtype(ROW_DTYPE).str,
        "encoder_weights_sha256": encoder["weights_sha256"],
        "tokenizer": encoder["tokenizer"],
        "splits": ordered,
        "documents": sum(s["documents"] for s in ordered),
        "questions": sum(s["rows"] for s in ordered),
        "vector_bytes": EMBEDDING_DIM
        * 2
        * sum(s["documents"] + s["rows"] for s in ordered),
        "updated": now(),
    }
    write_json(path, value)
    return value


# ----------------------------------------------------------------------------
# reading


class SplitVectors:
    """Memory-mapped vectors of one finalized split."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("schema") != SCHEMA:
            raise ValueError(f"{self.directory} is not a pooled vector store split")
        self.tokenizer = check_tokenizer(self.manifest, str(self.directory))
        self.collections = np.fromfile(
            self.directory / "collections.i64", dtype="<i8"
        ).reshape(-1, 4)
        self.row_collection = np.fromfile(
            self.directory / "row_collection.i32", dtype="<i4"
        )
        if len(self.row_collection) != self.manifest["rows"]:
            raise ValueError(f"{self.directory} row index disagrees with its manifest")
        self.units = self.manifest["units"]
        self.row_starts = [u["row_start"] for u in self.units]
        self.maps = {}
        self.width = int(self.manifest["dimensions"])

    def __len__(self):
        return int(self.manifest["rows"])

    def _map(self, unit, kind):
        key = (unit, kind)
        if key not in self.maps:
            entry = self.units[unit]
            rows = entry["documents"] if kind == "documents" else entry["rows"]
            path = self.directory / "units" / f"{unit_name(unit)}.{kind}.f16"
            self.maps[key] = (
                np.memmap(path, dtype=ROW_DTYPE, mode="r", shape=(rows, self.width))
                if rows
                else np.zeros((0, self.width), dtype=ROW_DTYPE)
            )
        return self.maps[key]

    def collection_id(self, row):
        return int(self.collections[self.row_collection[row], 0])

    def documents(self, row):
        """FP16 document vectors [n, 768] of the row's collection (a copy)."""
        if not 0 <= row < len(self):
            raise IndexError("row outside the split")
        _, unit, start, count = self.collections[self.row_collection[row]].tolist()
        return np.array(self._map(unit, "documents")[start : start + count])

    def question(self, row):
        """FP16 question vector [768] of the row (a copy)."""
        if not 0 <= row < len(self):
            raise IndexError("row outside the split")
        unit = bisect.bisect_right(self.row_starts, row) - 1
        return np.array(self._map(unit, "questions")[row - self.row_starts[unit]])


class VectorStore:
    """A store root: ``split(config, split)`` -> cached ``SplitVectors``."""

    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"vector store {self.root} does not exist")
        self.splits = {}

    def split(self, config, split):
        key = (config, split)
        if key not in self.splits:
            directory = self.root / config / split
            if not (directory / "manifest.json").exists():
                raise FileNotFoundError(
                    f"{config}/{split} is not finalized in the vector store {self.root}"
                )
            self.splits[key] = SplitVectors(directory)
        return self.splits[key]

    def identity(self, keys):
        """Protocol entry for the splits a run reads: recipe, encoder digest
        and every split manifest's sha256 (the store path is reported apart)."""
        entries, recipes, encoders, tokenizers = [], set(), set(), set()
        for config, split in keys:
            vectors = self.split(config, split)
            manifest = vectors.manifest
            recipes.add(manifest["recipe"])
            tokenizers.add(json.dumps(manifest["tokenizer"], sort_keys=True))
            encoders.add(
                json.dumps(manifest["encoder"]["weights_sha256"], sort_keys=True)
            )
            entries.append(
                {
                    "config": config,
                    "split": split,
                    "rows": manifest["rows"],
                    "documents": manifest["documents"],
                    "manifest_sha256": sha256_file(vectors.directory / "manifest.json"),
                }
            )
        if len(recipes) > 1 or len(encoders) > 1 or len(tokenizers) > 1:
            raise ValueError(
                "the splits were computed with different recipes, encoders or"
                " tokenizers"
            )
        return {
            "schema": SCHEMA,
            "recipe": recipes.pop() if recipes else RECIPE,
            "encoder_weights_sha256": json.loads(encoders.pop()) if encoders else None,
            "tokenizer": json.loads(tokenizers.pop()) if tokenizers else None,
            "splits": entries,
        }


# ----------------------------------------------------------------------------
# reference vectors (Phase 0 check against Antfly's embedder)


def _first_rows(table):
    """Local indices of the first row of each collection in a table."""
    seen, first = set(), []
    for local, cid in enumerate(table.column("collection_id").to_pylist()):
        if cid not in seen:
            seen.add(cid)
            first.append(local)
    return first


def select_reference_cases(
    root,
    sources,
    documents=100,
    questions=50,
    seed=20261202,
    overlong_sources=(("narrativeqa", "train"),),
    overlong_chars=20000,
):
    """Seeded selection of real documents and questions.

    Per ``(config, split)`` source a seeded row group is read and its
    collections' documents are bucketed by character length (short < 300,
    medium < 2000, long >= 2000); the document quota is spread over the
    sources and over the three buckets, and the question quota over the
    sources (rows of the same row groups). Every document of
    ``overlong_sources`` longer than ``overlong_chars`` characters (an Antfly
    rejection candidate) is added. -> case dicts (text verbatim)."""
    rng = random.Random(int(seed))
    cases = []
    per_doc = max(1, math.ceil(documents / len(sources)))
    per_question = max(1, math.ceil(questions / len(sources)))
    for config, split in sources:
        units = split_units(root, config, split)
        unit = units[rng.randrange(len(units))]
        table = read_group(
            unit["path"], unit["group"], ["collection_id", "question", "documents"]
        )
        first = _first_rows(table)
        buckets = {"short": [], "medium": [], "long": []}
        for local in first:
            texts = table.column("documents")[local].as_py() or []
            for k, text in enumerate(texts):
                size = len(text)
                kind = "short" if size < 300 else "medium" if size < 2000 else "long"
                buckets[kind].append((local, k, text))
        chosen, names = [], ["long", "medium", "short"]
        quota = {name: per_doc // 3 for name in names}
        quota["short"] += per_doc - sum(quota.values())
        spare = 0
        for name in names:
            pool = buckets[name]
            take = min(len(pool), quota[name] + spare)
            spare = quota[name] + spare - take
            chosen.extend(rng.sample(pool, take))
        ids = table.column("collection_id").to_pylist()
        for local, k, text in chosen:
            cases.append(
                {
                    "kind": "document",
                    "config": config,
                    "split": split,
                    "row": unit["row_start"] + local,
                    "collection_id": int(ids[local]),
                    "document_index": k,
                    "text": str(text),
                    "length_bucket": "short"
                    if len(text) < 300
                    else "medium"
                    if len(text) < 2000
                    else "long",
                }
            )
        rows = rng.sample(range(table.num_rows), min(per_question, table.num_rows))
        texts = table.column("question").to_pylist()
        for local in sorted(rows):
            cases.append(
                {
                    "kind": "question",
                    "config": config,
                    "split": split,
                    "row": unit["row_start"] + local,
                    "collection_id": int(ids[local]),
                    "document_index": None,
                    "text": str(texts[local]).strip(),
                    "length_bucket": None,
                }
            )
    docs = [c for c in cases if c["kind"] == "document"][:documents]
    quests = [c for c in cases if c["kind"] == "question"][:questions]
    for config, split in overlong_sources:
        for unit in split_units(root, config, split):
            table = read_group(
                unit["path"], unit["group"], ["collection_id", "documents"]
            )
            ids = table.column("collection_id").to_pylist()
            for local in _first_rows(table):
                for k, text in enumerate(
                    table.column("documents")[local].as_py() or []
                ):
                    if len(text) > overlong_chars:
                        docs.append(
                            {
                                "kind": "document",
                                "config": config,
                                "split": split,
                                "row": unit["row_start"] + local,
                                "collection_id": int(ids[local]),
                                "document_index": k,
                                "text": str(text),
                                "length_bucket": "overlong-candidate",
                            }
                        )
    return docs + quests


def write_reference(embedder, cases, output, encoder, batch_tokens=16384, log=None):
    """Python vectors for the cases (case order) -> manifest. Writes
    ``cases.jsonl``, ``vectors.f32`` (little-endian F32 [N, 768]) and
    ``manifest.json``."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    vectors = torch.zeros((len(cases), EMBEDDING_DIM), dtype=torch.float32)
    started = time.monotonic()
    for kind in ("document", "question"):
        chosen = [i for i, c in enumerate(cases) if c["kind"] == kind]
        if not chosen:
            continue
        result, ids, flags, lengths, stats = embedder.embed_texts(
            kind, [cases[i]["text"] for i in chosen], batch_tokens, 16
        )
        vectors[chosen] = result
        for i, token_ids, overlong, length in zip(chosen, ids, flags, lengths):
            cases[i].update(
                tokens=length,
                tokens_embedded=len(token_ids),
                overlong=bool(overlong),
                antfly_expected="reject" if overlong else "vector",
            )
        if log is not None:
            log("reference-embedded", kind=kind, **stats)
    seconds = time.monotonic() - started
    lines = []
    for index, case in enumerate(cases):
        kind = case["kind"]
        case.update(
            index=index,
            task_type=TASKS[kind],
            prompt=PROMPTS[kind],
            chars=len(case["text"]),
            text_sha256=hashlib.sha256(case["text"].encode("utf-8")).hexdigest(),
        )
        lines.append(json.dumps(case, ensure_ascii=False, sort_keys=True))
    (output / "cases.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = {
        "vectors.f32": write_array(output / "vectors.f32", vectors.numpy(), "<f4"),
        "cases.jsonl": {"sha256": sha256_file(output / "cases.jsonl")},
    }
    manifest = {
        "schema": REFERENCE_SCHEMA,
        "recipe": RECIPE,
        "tokenizer": embedder.tokenizer.identity(),
        "text_rule": TEXT_RULE,
        "pooling_rule": POOLING_RULE,
        "max_tokens": embedder.max_tokens,
        "overlong_rule": embedder.overlong,
        "truncation_rule": TRUNCATION_RULE,
        "cases": len(cases),
        "documents": sum(c["kind"] == "document" for c in cases),
        "questions": sum(c["kind"] == "question" for c in cases),
        "overlong": sum(bool(c.get("overlong")) for c in cases),
        "device": str(embedder.device),
        "compute_dtype": str(embedder.dtype).replace("torch.", ""),
        "encoder": encoder,
        "seconds": round(seconds, 1),
        "files": files,
        "created": now(),
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def store_case_vectors(store, cases):
    """The vector store's own FP16 rows for reference cases (case order, as
    F32; NaN rows where the store lacks the split): a document case reads
    document ``document_index`` of its row's collection, a question case its
    row's question vector. Checks that the store's collection id matches."""
    out = np.full((len(cases), EMBEDDING_DIM), np.nan, dtype=np.float32)
    for index, case in enumerate(cases):
        try:
            vectors = store.split(case["config"], case["split"])
        except FileNotFoundError:
            continue
        row = int(case["row"])
        if vectors.collection_id(row) != int(case["collection_id"]):
            raise ValueError(f"case {index}: the store row holds another collection")
        if case["kind"] == "document":
            out[index] = vectors.documents(row)[int(case["document_index"])]
        else:
            out[index] = vectors.question(row)
    return out


def write_subset(source, target, specs, seed=23, group_rows=1024):
    """Seeded row samples of Memorilla-Data splits (``specs`` = ``[(config,
    split, rows)]``; ``rows`` None = all) written as one-shard parquet splits
    under ``target`` (same columns, collection ids kept; rows in their
    original order). For throughput probes and GPU equivalence runs that
    need a small store. -> list of ``{config, split, rows, source_rows}``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    written = []
    for config, split, rows in specs:
        units = split_units(source, config, split)
        total = sum(u["rows"] for u in units)
        rng = random.Random(f"{seed}:{config}:{split}")
        chosen = (
            list(range(total))
            if rows is None or rows >= total
            else sorted(rng.sample(range(total), int(rows)))
        )
        tables, cursor = [], 0
        for unit in units:
            local = []
            while (
                cursor < len(chosen)
                and chosen[cursor] < unit["row_start"] + unit["rows"]
            ):
                local.append(chosen[cursor] - unit["row_start"])
                cursor += 1
            if local:
                table = pq.ParquetFile(unit["path"]).read_row_group(unit["group"])
                tables.append(table.take(local))
        directory = Path(target) / "data" / config
        directory.mkdir(parents=True, exist_ok=True)
        table = pa.concat_tables(tables) if tables else None
        if table is None:
            raise ValueError(f"{config}/{split}: no rows selected")
        pq.write_table(
            table,
            directory / f"{split}-00000-of-00001.parquet",
            row_group_size=int(group_rows),
        )
        written.append(
            {
                "config": config,
                "split": split,
                "rows": table.num_rows,
                "source_rows": total,
            }
        )
    return written


def read_cases(directory):
    lines = (Path(directory) / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def read_vectors(path, count):
    data = np.fromfile(path, dtype="<f4")
    if data.size != count * EMBEDDING_DIM:
        raise ValueError(f"{path} does not hold {count} x {EMBEDDING_DIM} F32 values")
    return data.reshape(count, EMBEDDING_DIM)


def fetch_antfly(url, model, cases, batch=16, timeout=600):
    """Embeddings from an Antfly inference server (``POST {url}/embeddings``
    under the ``/ai/v1`` base, OpenAI shape plus ``task_type`` and
    ``error_policy: per_item``) in case order; rejected items are NaN rows.
    Never called by tests or by default."""
    import urllib.error
    import urllib.request

    out = np.full((len(cases), EMBEDDING_DIM), np.nan, dtype=np.float32)
    errors = {}
    endpoint = url.rstrip("/") + "/embeddings"
    for kind in ("document", "question"):
        chosen = [i for i, c in enumerate(cases) if c["kind"] == kind]
        for start in range(0, len(chosen), batch):
            piece = chosen[start : start + batch]
            body = {
                "model": model,
                "input": [cases[i]["text"] for i in piece],
                "task_type": TASKS[kind],
                "dimensions": EMBEDDING_DIM,
                "encoding_format": "float",
                "error_policy": "per_item",
            }
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                    payload = json.loads(response.read().decode("utf-8"))
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                # One failed batch is recorded (its rows stay NaN) and the
                # comparison continues with the other batches.
                detail = {
                    "batch_error": type(exc).__name__,
                    "status": getattr(exc, "code", None),
                    "message": str(getattr(exc, "reason", exc))[:300],
                }
                if isinstance(exc, urllib.error.HTTPError):
                    try:
                        detail["body"] = exc.read().decode("utf-8", "replace")[:500]
                    except OSError:
                        pass
                for index in piece:
                    errors[index] = detail
                continue
            for item in payload.get("data", []):
                out[piece[int(item["index"])]] = np.asarray(
                    item["embedding"], np.float32
                )
            for item in payload.get("errors", []) or []:
                errors[piece[int(item["index"])]] = item
    return out, errors


def compare_vectors(cases, reference, other, threshold=0.999, worst=10):
    """Cosine of every case whose other-side row is a vector (non-NaN,
    nonzero) -> report with pass/fail. Expected rejections (overlong) are
    reported apart and pass when the other side has no vector for them."""
    rows, rejected, missing = [], [], []
    for index, case in enumerate(cases):
        vector = other[index]
        absent = not np.isfinite(vector).all() or not np.any(vector)
        expected_reject = case.get("antfly_expected") == "reject"
        if absent:
            (rejected if expected_reject else missing).append(index)
            continue
        a = reference[index].astype(np.float64)
        b = vector.astype(np.float64)
        cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        rows.append(
            {
                "index": index,
                "kind": case["kind"],
                "config": case["config"],
                "split": case["split"],
                "chars": case.get("chars"),
                "tokens": case.get("tokens"),
                "overlong": bool(case.get("overlong")),
                "cosine": round(cosine, 7),
            }
        )
    scored = [r for r in rows if not r["overlong"]]
    cosines = [r["cosine"] for r in scored]
    overlong_scored = [r for r in rows if r["overlong"]]
    passed = bool(scored) and min(cosines) > threshold and not missing
    by_kind = {}
    for kind in ("document", "question"):
        values = [r["cosine"] for r in scored if r["kind"] == kind]
        if values:
            by_kind[kind] = {
                "count": len(values),
                "min": min(values),
                "mean": round(sum(values) / len(values), 7),
            }
    return {
        "threshold": threshold,
        "passed": passed,
        "compared": len(scored),
        "min": min(cosines) if cosines else None,
        "mean": round(sum(cosines) / len(cosines), 7) if cosines else None,
        "by_kind": by_kind,
        "worst": sorted(scored, key=lambda r: r["cosine"])[:worst],
        "missing_unexpectedly": missing,
        "rejected_as_expected": rejected,
        "overlong_with_vector": overlong_scored,
    }


def log_event(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


# ----------------------------------------------------------------------------
# precompute driver


def launch_environment():
    """``(rank, world, local_rank)`` from the torchrun environment."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", str(rank)))
    if not 0 <= rank < world:
        raise ValueError("RANK must lie inside WORLD_SIZE")
    return rank, world, local


def count_documents(root, plan):
    """Exact document count of a split's owned collections (reads the
    documents column)."""
    import pyarrow.compute as pc

    total = 0
    for unit in plan["units"]:
        if not unit["owned"]:
            continue
        table = read_group(unit["path"], unit["group"], ["documents"])
        lengths = pc.list_value_length(table.column("documents").take(unit["owned"]))
        total += int(pc.sum(lengths.fill_null(0)).as_py() or 0)
    return total


def plan_report(root, targets, count_docs=False, log=log_event):
    """Rows, collections, units and (optionally exact) documents per split
    plus the store size estimate."""
    report, totals = [], {"rows": 0, "collections": 0, "documents": 0}
    for config, split in targets:
        plan = split_plan(root, config, split)
        entry = {
            "config": config,
            "split": split,
            "rows": plan["rows"],
            "collections": plan["collections"],
            "units": len(plan["units"]),
            "document_bytes_uncompressed": sum(
                int(u["document_bytes"] * len(u["owned"]) / u["rows"])
                for u in plan["units"]
            ),
        }
        if count_docs:
            entry["documents"] = count_documents(root, plan)
            totals["documents"] += entry["documents"]
        totals["rows"] += entry["rows"]
        totals["collections"] += entry["collections"]
        report.append(entry)
        log("plan-split", **entry)
    summary = {"splits": len(report), **totals}
    if count_docs:
        vectors = totals["documents"] + totals["rows"]
        summary.update(
            vectors=vectors,
            store_bytes=vectors * EMBEDDING_DIM * 2,
            store_gb=round(vectors * EMBEDDING_DIM * 2 / 1e9, 2),
        )
    log("plan", **summary)
    return report, summary


def run_precompute(args, targets, log=log_event):
    """Embed every target split's units (this rank's contiguous range), then
    (rank 0, after a gloo barrier) finalize the splits and ``store.json``."""
    import torch.distributed as dist

    rank, world, local = launch_environment()
    store = Path(args.vector_store)
    store.mkdir(parents=True, exist_ok=True)
    settings = {"max_tokens": int(args.max_tokens), "overlong": args.overlong}
    tokenizer_sha = tokenizer_identity(args.encoder)["sha256"]
    if args.finalize_only:
        if rank == 0:
            return finalize_targets(args, targets, settings, log)
        return None
    if world > 1 and not dist.is_initialized():
        # gloo only coordinates the final barrier: a long timeout lets the
        # ranks finish unevenly without tripping it.
        dist.init_process_group(
            "gloo", timeout=datetime.timedelta(hours=float(args.barrier_hours))
        )
    if args.device == "cuda":
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    dtype = {
        "auto": None,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    plans = [split_plan(args.data_root, c, s) for c, s in targets]
    work = [(p, u) for p in plans for u in p["units"]]
    if args.limit_units is not None:
        work = work[: int(args.limit_units)]
    ranges = contiguous_ranges([u["cost"] for _, u in work], world)
    start, end = ranges[rank]
    mine = work[start:end]
    settings["dtype"] = str(
        dtype or ("bfloat16" if device.type == "cuda" else "float32")
    )
    settings["dtype"] = settings["dtype"].replace("torch.", "")
    log(
        "precompute-start",
        rank=rank,
        world=world,
        device=str(device),
        dtype=settings["dtype"],
        splits=len(plans),
        units_total=len(work),
        units_mine=len(mine),
        unit_range=[start, end],
        cost_share=round(
            sum(u["cost"] for _, u in mine) / max(sum(u["cost"] for _, u in work), 1),
            4,
        ),
    )
    embedder = None
    total_cost = sum(u["cost"] for _, u in mine) or 1.0
    done_cost, fresh_cost = 0.0, 0.0
    counters = {"documents": 0, "tokens": 0, "seconds": 0.0, "units": 0, "skipped": 0}
    began = time.monotonic()
    for plan, unit in mine:
        directory = store / plan["config"] / plan["split"]
        if unit_complete(directory, unit, args.verify, tokenizer_sha):
            counters["skipped"] += 1
            done_cost += unit["cost"]
            continue
        if embedder is None:
            embedder = OfficialEmbedder.load(
                args.encoder,
                device=device,
                dtype=dtype,
                max_tokens=args.max_tokens,
                overlong=args.overlong,
            )
        marker = encode_unit(
            embedder, plan, unit, directory, args.batch_tokens, args.max_batch, log
        )
        counters["documents"] += marker["documents"]
        counters["tokens"] += marker["document_tokens"] + marker["question_tokens"]
        counters["seconds"] += marker["seconds"]
        counters["units"] += 1
        done_cost += unit["cost"]
        fresh_cost += unit["cost"]
        elapsed = time.monotonic() - began
        log(
            "precompute-progress",
            rank=rank,
            done=round(done_cost / total_cost, 4),
            docs_per_second=round(counters["documents"] / max(elapsed, 1e-9), 1),
            tokens_per_second=round(counters["tokens"] / max(elapsed, 1e-9), 1),
            eta_seconds=round(
                elapsed * (total_cost - done_cost) / max(fresh_cost, 1e-9)
            ),
        )
    counters["seconds"] = round(counters["seconds"], 3)
    log("precompute-rank-done", rank=rank, **counters)
    if world > 1:
        dist.barrier()
    result = None
    if rank == 0 and args.limit_units is None:
        result = finalize_targets(args, targets, settings, log)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return result


def finalize_targets(args, targets, settings, log=log_event):
    settings = dict(settings)
    settings.setdefault("dtype", "unknown")
    encoder = encoder_identity(args.encoder)
    manifests = []
    for config, split in targets:
        directory = Path(args.vector_store) / config / split
        # Keep the compute dtype the units recorded when re-finalizing.
        previous = directory / "manifest.json"
        split_settings = dict(settings)
        if settings["dtype"] == "unknown" and previous.exists():
            split_settings["dtype"] = json.loads(previous.read_text()).get(
                "compute_dtype"
            )
        manifest = finalize_split(
            args.data_root, args.vector_store, config, split, encoder, split_settings
        )
        manifests.append(manifest)
        log(
            "finalized",
            config=config,
            split=split,
            rows=manifest["rows"],
            collections=manifest["collections"],
            documents=manifest["documents"],
            overlong=len(manifest["overlong"]),
        )
    store_json = update_store_json(args.vector_store, manifests, encoder)
    log(
        "store",
        splits=len(store_json["splits"]),
        documents=store_json["documents"],
        questions=store_json["questions"],
        vector_bytes=store_json["vector_bytes"],
        encoder_matches_pinned=encoder["matches_pinned_weights"],
    )
    return store_json


def verify_targets(store, targets, log=log_event, tokenizer_sha256=None):
    """Re-hash every file of the finalized target splits; refuse splits
    built with another tokenizer (``TOKENIZER_KIND``, and the encoder's
    tokenizer.model when its digest is given)."""
    bad = []
    store_json = Path(store) / "store.json"
    if store_json.exists():
        check_tokenizer(
            json.loads(store_json.read_text()), str(store_json), tokenizer_sha256
        )
    for config, split in targets:
        directory = Path(store) / config / split
        manifest = json.loads((directory / "manifest.json").read_text())
        check_tokenizer(manifest, f"{config}/{split}", tokenizer_sha256)
        for name, entry in manifest["files"].items():
            if sha256_file(directory / name) != entry["sha256"]:
                bad.append(f"{config}/{split}/{name}")
        log("verified", config=config, split=split, files=len(manifest["files"]))
    if bad:
        raise ValueError(f"files differ from their manifest digests: {bad[:10]}")
    return True


if __name__ == "__main__":  # pragma: no cover - use gemma_soft_memory.py
    sys.exit("run the subcommands through gemma_soft_memory.py")
