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

"""Gemmarilla evaluation: the three arms on Memorilla's eight benchmarks,
restatement, the FactKG noise test, epoch selection and the Zig handoff.

Every arm uses the frozen Gemma 4 E4B decoder and the pinned upstream
``memorilla.benchmarks`` prompts and limits (``qwen_hybrid_eval.paper_protocol``):

- ``closed-book``: upstream ``evaluate_baselines`` with no documents (the
  benchmark's ``BaselineProtocol`` system prompt, suffix and budget);
- ``rag-5``: the same baseline prompt with the top 5 stored chunks (the
  paper's chunks: Memorilla-Data's documents) in the user turn, most similar
  first, ranked by cosine of the pooled EmbeddingGemma 2 store vectors to the
  row's stored question vector (upstream ranks with its Qwen vectors);
  prompts are front-truncated to 32,768 - budget - 32 tokens as upstream;
- ``soft``: upstream ``evaluate.py``: the benchmark's Memorilla system prompt
  + 16 memory rows from the reader selected for that benchmark, its suffix,
  ``max_length`` (right truncation, as upstream's collator) and budget;
- ``soft-noise``: ``soft`` with every stored document vector replaced by
  Gaussian noise of the same norm (``qwen_hybrid_eval.noise_documents``; the
  paper's FactKG sanity test).

``generate`` is greedy and batched on the GPU (left padding, KV cache, the
memory rows injected at the image placeholders); under torchrun every rank
takes a contiguous share of the rows and writes its own JSONL shard (resumable
by row name). ``score`` merges the shards and scores with the pinned upstream
``memorilla.metrics`` through ``qwen_hybrid_eval.score_arm`` (choice scoring of
PMv2, PV4 and FactKG with Qwen3-Embedding-4B, ``paper-choice-embed``'s rule
and table), per-row primary scores (``per_row_scores``) and paired bootstrap
95% intervals (``paired_bootstrap_ci``: 10,000 resamples, seed 23) for soft -
closed-book, soft - RAG-5 and soft-noise - soft, writes result.json and
result.md per benchmark and a summary with the pre-registered soundness
verdict. ``select-epochs`` picks each benchmark's reader, ``export`` writes the
handoff (readers, protocol, Zig reference rows).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import gemma_soft_memory as gsm
import gemma_vector_store as vs
import numpy as np
import qwen_hybrid_eval as q
import torch

SCHEMA = "antfly.memorilla.gemma-soft-eval.v1"
HANDOFF_SCHEMA = "antfly.memorilla.gemma-soft-handoff.v1"
ARMS = ("closed-book", "rag-5", "soft", "soft-noise")
MEMORY_ARMS = ("soft", "soft-noise")
TARGETS = (*gsm.STAGE3_CONFIGS, "enwiki")
# Full test splits (verified against Memorilla-Data: store-plan.jsonl).
EXPECTED_TEST_ROWS = {
    "triviaqa": 500,
    "pubmedqa": 100,
    "narrativeqa": 10_557,
    "factkg": 9_041,
    "pmv2": 5_000,
    "pv4": 4_237,
    "lamp4": 1_925,
    "lamp7": 1_500,
}
VALIDATION_ROWS = {
    "pv4": 1_755,
    "pmv2": 2_059,
    "factkg": 13_266,
    "triviaqa": 17_444,
    "narrativeqa": 3_461,
}
# The metric epoch selection maximizes (the paper's headline metric).
PRIMARY_METRIC = {
    "pmv2": "accuracy",
    "pv4": "accuracy",
    "factkg": "accuracy",
    "triviaqa": "exact_match",
    "narrativeqa": "rougeL",
    "pubmedqa": "accuracy",
    "lamp4": "rougeL",
    "lamp7": "rougeL",
    "enwiki": "rougeL",
}
SOUNDNESS_REQUIRED = ("triviaqa", "narrativeqa", "factkg")
SOUNDNESS_RULE = (
    "sound when soft beats closed-book with a paired-bootstrap 95% CI lower"
    " bound above 0 on TriviaQA, NarrativeQA and FactKG, and soft is not"
    " significantly below closed-book (CI upper bound >= 0) on any benchmark"
)
RAG_TOP_K = 5
NOISE_BASE = 23
RESTATEMENT_ROWS = 512
RESTATEMENT_SEED = 23
PERSONALIZED = {"pv4": "personalization-pv4", "pmv2": "personalization-pmv2"}
HANDOFF_CASES = 40


def emit(event, **fields):
    print(
        json.dumps({"event": event, **fields}, allow_nan=False, default=str), flush=True
    )


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gsm.save_json(path, value)


# ----------------------------------------------------------------------------
# upstream protocol


def pinned_benchmarks(upstream):
    """The pinned upstream ``memorilla.benchmarks`` (hash-checked)."""
    return pinned_metrics(upstream).upstream_benchmarks


_METRICS = {}


def pinned_metrics(upstream):
    key = str(upstream)
    if key not in _METRICS:
        _METRICS[key] = gsm.import_upstream_metrics(upstream)
    return _METRICS[key]


def target_protocol(target, upstream, max_new_tokens=None):
    """Upstream prompting, limits and scoring of one target (the eight
    registered benchmarks; enwiki = restatement: helpful prompt, 512 new
    tokens, ROUGE). ``max_new_tokens`` caps every arm's budget (smoke tests;
    upstream's ``--max_new_tokens`` override)."""
    protocol = q.paper_protocol(target, pinned_benchmarks(upstream))
    if max_new_tokens:
        protocol = dict(protocol, max_new_tokens=int(max_new_tokens))
        if protocol["baseline"]:
            protocol["baseline"] = dict(
                protocol["baseline"], max_new_tokens=int(max_new_tokens)
            )
    return protocol


def default_split(target):
    return "validation" if target == "enwiki" else "test"


# ----------------------------------------------------------------------------
# generation


@torch.no_grad()
def greedy_batch(trainer, prompts, max_new_tokens, memories=None):
    """Greedy continuations of left-padded prompts (token id lists) with a
    KV cache; with ``memories`` [B, K, W] the rows replace the placeholder
    embeddings (``inject_memory``, the pad token's per-layer identity).
    -> list of ``(generated ids, finish reason)``; ids end at the first EOS
    (kept) or at ``max_new_tokens``."""
    device = trainer.device
    decoder = trainer.models["decoder"]
    eos = set(trainer.eos_ids)
    longest = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), longest), trainer.pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), longest), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, longest - len(prompt) :] = torch.tensor(prompt, dtype=torch.long)
        mask[row, longest - len(prompt) :] = 1
    ids, mask = ids.to(device), mask.to(device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    with gsm.autocast(device):
        if memories is not None:
            memory_mask = (ids == gsm.PLACEHOLDER_ID) & mask.bool()
            embeds, per_layer = gsm.inject_memory(
                trainer.text, ids, memory_mask, memories, trainer.pad_id
            )
            out = decoder(
                inputs_embeds=embeds,
                per_layer_inputs=per_layer,
                attention_mask=mask,
                position_ids=positions,
                use_cache=True,
                logits_to_keep=1,
            )
        else:
            out = decoder(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                use_cache=True,
                logits_to_keep=1,
            )
    cache, last = out.past_key_values, positions[:, -1]
    generated = [[] for _ in prompts]
    finished = [False] * len(prompts)
    next_ids = out.logits[:, -1].float().argmax(-1)
    for step in range(max_new_tokens):
        for row, token in enumerate(next_ids.tolist()):
            if not finished[row]:
                generated[row].append(int(token))
                finished[row] = token in eos
        if all(finished) or step == max_new_tokens - 1:
            break
        mask = torch.cat([mask, mask.new_ones((len(prompts), 1))], dim=1)
        last = last + 1
        with gsm.autocast(device):
            out = decoder(
                input_ids=next_ids.unsqueeze(1),
                attention_mask=mask,
                position_ids=last.unsqueeze(1),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        cache = out.past_key_values
        next_ids = out.logits[:, -1].float().argmax(-1)
    return [
        (ids_, "eos" if ids_ and ids_[-1] in eos else "length") for ids_ in generated
    ]


class Evaluator:
    """The frozen decoder, the pooled store and a pooled reader whose weights
    are swapped per benchmark."""

    def __init__(self, args, device=None):
        self.args = args
        self.device = torch.device(device or args.device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            torch.backends.cuda.matmul.allow_tf32 = False
        self.store = vs.VectorStore(args.vector_store)
        spec = SimpleNamespace(
            encoder=args.decoder,  # unused: pooled streams load no encoder
            decoder=args.decoder,
            upstream_source=args.upstream_source,
            reader_streams="pooled",
            reader_dropout=0.0,
            rank=8,
            alpha=16,
            seed=23,
            doc_tokens=256,
            max_docs=16,
            max_rows=4096,
            max_answer_tokens=256,
            max_tokens=8192,
        )
        self.trainer = gsm.Trainer(
            spec,
            gsm.POOLED_SLOTS,
            gsm.POOLED_COPY_SLOTS,
            gsm.DEFAULT_TAP_LAYER,
            False,
            device=self.device,
            store=self.store,
        )
        self.trainer.modes(False)
        self.tokenizer = self.trainer.models["tokenizer_d"]
        self.reader_path = None

    def load_reader(self, path):
        path = Path(path)
        if self.reader_path != path:
            gsm.load_trained(
                path, self.trainer.reader, self.trainer.copy_head, {}, None
            )
            self.trainer.modes(False)
            self.reader_path = path
        return path

    def close(self):
        self.trainer.close()

    # prompts ----------------------------------------------------------------

    def memory_prompt(self, protocol, question):
        """Upstream ``MemoryCollator(train=False)`` prompt ids, right-truncated
        to the benchmark's ``max_length`` -> (ids, untruncated length)."""
        text = gsm.render_prompt(
            self.tokenizer,
            str(question),
            self.trainer.slots,
            self.trainer.placeholder,
            system=protocol["system"],
            suffix=protocol["suffix"],
        )
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return ids[: protocol["max_length"]], len(ids)

    def baseline_prompt(self, protocol, question, documents):
        """Upstream ``evaluate_baselines.build_prompts`` ids, front-truncated to
        the retrieval context minus the budget and reserve."""
        baseline = protocol["baseline"] or {
            "system": protocol["system"],
            "suffix": protocol["suffix"],
            "max_new_tokens": protocol["max_new_tokens"],
        }
        messages = [
            {"role": "system", "content": baseline["system"]},
            {
                "role": "user",
                "content": q.baseline_user_turn(
                    documents, question, baseline["suffix"]
                ),
            },
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        budget = max(
            q.RETRIEVAL_CONTEXT_LENGTH
            - baseline["max_new_tokens"]
            - q.GENERATION_RESERVE,
            1,
        )
        return ids[-budget:], len(ids), baseline["max_new_tokens"]

    # memory rows --------------------------------------------------------------

    @torch.no_grad()
    def memory_rows(self, rows, noise=False):
        """Reader rows [B, 16, W] for rows of one split (in the dtype the
        decoder receives) and the per-row key counts."""
        encoded = self.trainer.encoder.encode(rows, False)
        if noise:
            docs = encoded["docs"].clone()
            for case, row in enumerate(rows):
                valid = int((~encoded["mask"][case]).sum())
                noisy = q.noise_documents(
                    docs[case, :valid].cpu(), q.noise_seed(NOISE_BASE, row["row"])
                )
                docs[case, :valid] = noisy.to(docs.device, docs.dtype)
            encoded = {**encoded, "docs": docs}
        memories = self.trainer.reader_memories(encoded)
        dtype = self.trainer.text.embed_tokens.weight.dtype
        return memories.to(dtype), [s["pooled_rows"] for s in encoded["stats"]]

    # one batch ------------------------------------------------------------------

    def retrieve(self, row):
        """The row with its RAG-5 chunks: indices and scores by cosine of
        the stored document vectors to the stored question vector, most
        similar first, and their texts (the full document list is dropped)."""
        split = self.store.split(row["config"], row["split"])
        order, scores = q.retrieval_order(
            torch.from_numpy(split.documents(row["row"]).astype(np.float32)),
            torch.from_numpy(split.question(row["row"]).astype(np.float32)),
            RAG_TOP_K,
        )
        kept = {k: v for k, v in row.items() if k != "documents"}
        kept.update(
            rag_chunks=order,
            rag_scores=scores,
            rag_documents=[row["documents"][i] for i in order],
        )
        return kept

    def run_batch(self, protocol, arm, rows):
        """Generate one arm for rows of one split -> output records."""
        started = time.perf_counter()
        prompts, lengths, extra = [], [], [{} for _ in rows]
        memories, keys = None, [None] * len(rows)
        if arm in MEMORY_ARMS:
            budget = protocol["max_new_tokens"]
            for row in rows:
                ids, length = self.memory_prompt(protocol, row["question"])
                prompts.append(ids)
                lengths.append(length)
            memories, keys = self.memory_rows(rows, noise=arm == "soft-noise")
        else:
            budget = None
            for index, row in enumerate(rows):
                documents = []
                if arm == "rag-5":
                    if "rag_documents" not in row:
                        row = self.retrieve(row)
                    documents = row["rag_documents"]
                    extra[index] = {
                        "rag_chunks": row["rag_chunks"],
                        "rag_scores": row["rag_scores"],
                    }
                ids, length, budget = self.baseline_prompt(
                    protocol, row["question"], documents
                )
                prompts.append(ids)
                lengths.append(length)
        outputs = greedy_batch(self.trainer, prompts, budget, memories)
        seconds = time.perf_counter() - started
        records = []
        for index, (row, prompt, length, (generated, finish)) in enumerate(
            zip(rows, prompts, lengths, outputs)
        ):
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            records.append(
                {
                    "name": f"{row['config']}:{row['split']}:{row['row']}",
                    "arm": arm,
                    "row": row["row"],
                    "collection_id": row.get("collection_id"),
                    "question": row["question"],
                    "answer": row["answer"],
                    "choices": row.get("choices"),
                    "hard": row.get("hard"),
                    "question_type": q.question_type(row["question"]),
                    "predictions": {"full": text},
                    "prompt_ids": prompt,
                    "generated_ids": generated,
                    "prompt_tokens": len(prompt),
                    "prompt_truncated": length > len(prompt),
                    "generated_tokens": len(generated),
                    "finish_reason": finish,
                    "max_new_tokens": budget,
                    "key_rows": keys[index],
                    "reader": str(self.reader_path) if arm in MEMORY_ARMS else None,
                    "seconds": round(seconds / len(rows), 4),
                    **extra[index],
                }
            )
        return records, memories


# ----------------------------------------------------------------------------
# rows, shards and selection files


def open_split(root, target, split_name, documents):
    """A split read with or without its documents column (only RAG-5 and
    the document-token report need the texts)."""
    return gsm.ParquetSplit(
        root,
        target,
        split_name,
        columns=gsm.COLUMNS if documents else gsm.POOLED_COLUMNS,
        optional=("collection_id", "choices", "hard"),
    )


def eval_rows(args, target, split_name):
    """Row indices of one target: ``--first N`` leading rows, ``--limit N``
    seeded sample (restatement: 512 rows, seed 23), else every row."""
    split = open_split(args.data_root, target, split_name, False)
    total = len(split)
    if args.first:
        indices = list(range(min(args.first, total)))
    elif args.limit:
        indices = q.sample_rows(total, args.limit, args.eval_seed)
    elif target == "enwiki":
        indices = q.sample_rows(total, RESTATEMENT_ROWS, RESTATEMENT_SEED)
    else:
        indices = list(range(total))
    if args.require_full:
        if split_name not in ("test", "validation"):
            raise ValueError("--require-full is for validation and test splits")
        expected = (
            EXPECTED_TEST_ROWS if split_name == "test" else VALIDATION_ROWS
        ).get(target)
        if args.first or args.limit or args.max_new_tokens:
            raise ValueError(
                "--require-full excludes sampling and generation budget overrides"
            )
        if expected is not None and total != expected:
            raise ValueError(
                f"{target}/{split_name} has {total} rows, expected {expected}"
            )
    return split, indices


def shard_path(directory, rank, world):
    return Path(directory) / f"rows.rank-{rank:02d}-of-{world:02d}.jsonl"


def read_rows(directory, *, rank=None, world=None):
    """Merge completed shards. During generation never read a peer's live file."""
    rows = {}
    for path in sorted(Path(directory).glob("rows.rank-*.jsonl")):
        if (
            rank is not None
            and path.name.endswith(f"-of-{world:02d}.jsonl")
            and path != shard_path(directory, rank, world)
        ):
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["name"] in rows:
                    raise ValueError(
                        f"duplicate evaluation row {row['name']} in {directory}"
                    )
                rows[row["name"]] = row
    return sorted(rows.values(), key=lambda r: r["row"])


def reader_for(target, args):
    """The reader directory a soft arm uses: ``--candidate`` for every
    target, or the target's entry of ``--selection`` (selection.json)."""
    if args.selection is not None:
        selection = json.loads(Path(args.selection).read_text())
        entry = selection["benchmarks"].get(target) or selection["benchmarks"].get(
            "default"
        )
        if entry is None:
            raise ValueError(f"selection.json has no reader for {target}")
        directory = Path(entry["reader"])
        if (
            "reader_sha256" in entry
            and vs.sha256_file(directory / "reader.safetensors")
            != entry["reader_sha256"]
        ):
            raise ValueError(f"selected reader changed for {target}")
        return directory
    if args.candidate is None:
        raise ValueError("soft arms need --candidate or --selection")
    return Path(args.candidate)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def generation_metadata(args, target, split, indices, protocol, rank):
    """One immutable contract per target, shared by all arms and rank counts."""
    reader = reader_for(target, args) if args.selection or args.candidate else None
    weights = None
    if reader is not None:
        weights = reader / (
            "reader.safetensors"
            if (reader / "candidate.json").exists()
            else "resume.pt"
        )
    metadata = {
        "schema": SCHEMA,
        "target": target,
        "split": split.split,
        "rows": len(indices),
        "split_rows": len(split),
        "indices_sha256": fingerprint(indices),
        "expected_test_rows": EXPECTED_TEST_ROWS.get(target),
        "protocol": protocol,
        "budget_override": args.max_new_tokens,
        "decoder": gsm.model_identity(args.decoder),
        "data_root": str(args.data_root),
        "store_sha256": vs.sha256_file(
            args.vector_store / target / split.split / "manifest.json"
        ),
        "selection": str(args.selection) if args.selection else None,
        "candidate": str(args.candidate) if args.candidate else None,
        "reader": str(reader) if reader else None,
        "reader_sha256": vs.sha256_file(weights) if weights else None,
        "rag_top_k": RAG_TOP_K,
        "noise_base": NOISE_BASE,
    }
    path = args.output / target / "generation.json"
    if path.exists():
        if fingerprint(json.loads(path.read_text())) != fingerprint(metadata):
            raise ValueError(
                f"{path} differs from this run, use a fresh output directory"
            )
    elif rank == 0:
        save_json(path, metadata)
    return metadata


def generate(args):
    rank, world, local = vs.launch_environment()
    device = (
        torch.device("cuda", local) if args.device == "cuda" else torch.device("cpu")
    )
    evaluator = Evaluator(args, device)
    try:
        for target in args.benchmarks.split(","):
            protocol = target_protocol(
                target, args.upstream_source, args.max_new_tokens
            )
            split_name = args.split or default_split(target)
            split, indices = eval_rows(args, target, split_name)
            metadata = generation_metadata(args, target, split, indices, protocol, rank)
            run_id = fingerprint(metadata)
            start, end = gsm.contiguous_share(len(indices), world, rank)
            mine = indices[start:end]
            for arm in args.arms.split(","):
                if arm not in ARMS:
                    raise ValueError(f"unknown arm {arm}; choose from {ARMS}")
                if arm == "rag-5" and target == "enwiki":
                    continue
                directory = Path(args.output) / target / arm
                directory.mkdir(parents=True, exist_ok=True)
                path = shard_path(directory, rank, world)
                existing = read_rows(directory, rank=rank, world=world)
                if any(
                    r.get("generation_id") != run_id or r["arm"] != arm
                    for r in existing
                ):
                    raise ValueError(f"incompatible generation rows in {directory}")
                done = {r["name"] for r in existing}
                if arm in MEMORY_ARMS:
                    evaluator.load_reader(reader_for(target, args))
                todo = [i for i in mine if f"{target}:{split_name}:{i}" not in done]
                started = time.perf_counter()
                # Rows read in index order (one parquet row group at a time;
                # RAG keeps only its five chunk texts), then batched longest
                # question first: fewer padded tokens per batch.
                source = open_split(args.data_root, target, split_name, arm == "rag-5")
                rows_todo = []
                for index in sorted(todo):
                    row = source.row(index)
                    rows_todo.append(evaluator.retrieve(row) if arm == "rag-5" else row)
                rows_todo.sort(key=lambda r: -len(str(r["question"])))
                for first in range(0, len(rows_todo), args.batch):
                    rows = rows_todo[first : first + args.batch]
                    records, _ = evaluator.run_batch(protocol, arm, rows)
                    with path.open("a") as stream:
                        for record in records:
                            record["generation_id"] = run_id
                            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                emit(
                    "generated",
                    target=target,
                    split=split_name,
                    arm=arm,
                    rank=rank,
                    world=world,
                    rows=len(todo),
                    skipped_done=len(mine) - len(todo),
                    seconds=round(time.perf_counter() - started, 1),
                )
    finally:
        evaluator.close()


# ----------------------------------------------------------------------------
# scoring


class ChoiceScorer:
    """Qwen3-Embedding-4B choice scoring (upstream ``choice_accuracy``):
    last-token pooled, L2-normalized vectors of each prediction and choice
    (``qwen_hybrid_eval.embed_pooled_texts``), cached per output directory in
    ``paper-choice-embed``'s table format. ``embed`` may be replaced (tests)."""

    def __init__(self, path=None, device="cuda", batch=64, embed=None):
        self.path, self.device, self.batch = path, device, batch
        self.model = None
        self.embed_fn = embed

    def embed(self, texts):
        if self.embed_fn is not None:
            return np.asarray(self.embed_fn(texts), dtype=np.float16)
        if self.model is None:
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
            tokenizer.padding_side = "right"
            dtype = (
                torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
            )
            model = (
                AutoModel.from_pretrained(
                    self.path,
                    local_files_only=True,
                    dtype=dtype,
                    attn_implementation="sdpa",
                )
                .requires_grad_(False)
                .to(self.device)
                .eval()
            )
            self.model = (model, tokenizer)
        model, tokenizer = self.model
        return q.embed_pooled_texts(
            model, tokenizer, texts, self.batch, 32_768, device=self.device
        ).numpy()

    def table(self, directory, rows):
        index, vectors, meta = q.load_choice_table(directory)
        keys = [None] * len(index)
        for key, position in index.items():
            keys[position] = key
        texts = q.choice_embedding_texts(rows)
        missing = [t for t in texts if q.text_key(t) not in index]
        if missing:
            added = self.embed(missing)
            vectors = added if vectors is None else np.concatenate([vectors, added])
            keys += [q.text_key(t) for t in missing]
            q.save_choice_table(
                directory,
                keys,
                vectors,
                {"scorer": str(self.path), "rule": "upstream choice_accuracy"},
            )
            index = {k: i for i, k in enumerate(keys)}
        return index, vectors


def scoring_protocol(protocol, metrics):
    """Drop METEOR when NLTK's data is absent (no downloads here)."""
    if all(metrics.nltk_resource_available(r) for r in metrics.NLTK_RESOURCES.values()):
        return protocol
    return {
        **protocol,
        "metrics": tuple(m for m in protocol["metrics"] if m != "meteor"),
    }


def interval(left, right, args):
    return q.paired_bootstrap_ci(
        left, right, resamples=args.resamples, seed=args.bootstrap_seed
    )


def document_tokens(args, target, split_name, rows, tokenizer):
    """Document tokens per query: the decoder reads 16 memory rows (soft),
    the retrieved chunks (RAG-5) or nothing; the collection's untruncated
    token count (decoder tokenizer = encoder tokenizer), cached per
    collection."""
    split = gsm.ParquetSplit(args.data_root, target, split_name)
    cache, totals = {}, []
    for row in rows:
        key = row.get("collection_id", row["row"])
        if key not in cache:
            documents = split.row(row["row"])["documents"]
            cache[key] = sum(
                len(ids)
                for ids in tokenizer(list(documents), add_special_tokens=False)[
                    "input_ids"
                ]
            )
        totals.append(cache[key])
    mean = sum(totals) / max(len(totals), 1)
    return {
        "collection_tokens_mean": round(mean, 1),
        "collection_tokens_max": max(totals, default=0),
        "soft_memory_rows": gsm.POOLED_SLOTS,
        "compression_mean": round(mean / gsm.POOLED_SLOTS, 1),
    }


def score_target(args, target, scorer, tokenizer=None):
    directory = Path(args.output) / target
    generation = json.loads((directory / "generation.json").read_text())
    metrics = pinned_metrics(args.upstream_source)
    protocol = scoring_protocol(target_protocol(target, args.upstream_source), metrics)
    arms = [a for a in ARMS if (directory / a).is_dir()]
    rows = {arm: read_rows(directory / arm) for arm in arms}
    run_id = fingerprint(generation)
    if generation["target"] != target:
        raise ValueError(f"wrong target in {directory}/generation.json")
    for arm, records in rows.items():
        for r in records:
            if (
                r.get("generation_id") != run_id
                or r["arm"] != arm
                or r["name"] != f"{target}:{generation['split']}:{r['row']}"
                or not 0 <= r["row"] < generation["split_rows"]
                or (arm in MEMORY_ARMS and r["reader"] != generation["reader"])
            ):
                raise ValueError(f"incompatible evaluation row in {directory / arm}")
    table = None
    if protocol["scoring"] == q.CHOICE_SCORING:
        table = scorer.table(directory, [r for arm in arms for r in rows[arm]])
        if not any(r.get("hard") for arm in arms for r in rows[arm]):
            # upstream evaluate.load_target reports accuracy_hard only when
            # the split flags hard rows
            protocol = {
                **protocol,
                "metrics": tuple(
                    m for m in protocol["metrics"] if m != "accuracy_hard"
                ),
            }
    report = {
        "schema": SCHEMA,
        "target": target,
        "split": generation["split"],
        "rows_selected": generation["rows"],
        "indices_sha256": generation["indices_sha256"],
        "max_new_tokens": generation["protocol"]["max_new_tokens"],
        "split_rows": generation["split_rows"],
        "reader_sha256": generation["reader_sha256"],
        "budget_override": generation["budget_override"],
        "expected_test_rows": generation.get("expected_test_rows"),
        "metrics_implementation": "pinned upstream memorilla.metrics via"
        " qwen_hybrid_eval.score_arm",
        "primary_metric": PRIMARY_METRIC[target],
        "arms": {},
        "intervals": {},
    }
    per_row = {}
    for arm in arms:
        if not rows[arm]:
            continue
        scored = q.score_arm(protocol, rows[arm], "full", metrics, table)
        scored["prompt_truncated"] = sum(r["prompt_truncated"] for r in rows[arm])
        scored["complete"] = (
            scored["rows"] == generation["rows"]
            and fingerprint([r["row"] for r in rows[arm]])
            == generation["indices_sha256"]
        )
        report["arms"][arm] = scored
        per_row[arm] = q.per_row_scores(protocol, rows[arm], "full", metrics, table)
        with (directory / arm / "per_row.jsonl").open("w") as stream:
            for name, value in sorted(per_row[arm].items()):
                stream.write(json.dumps({"name": name, "score": value}) + "\n")
    for label, left, right in (
        ("soft-minus-closed-book", "closed-book", "soft"),
        ("soft-minus-rag-5", "rag-5", "soft"),
        ("noise-minus-soft", "soft", "soft-noise"),
    ):
        if left in per_row and right in per_row:
            report["intervals"][label] = interval(per_row[left], per_row[right], args)
    if args.report_doc_tokens and "soft" in rows and tokenizer is not None:
        report["document_tokens"] = document_tokens(
            args, target, generation["split"], rows["soft"], tokenizer
        )
        if "rag-5" in rows and rows["rag-5"]:
            report["document_tokens"]["rag5_prompt_tokens_mean"] = round(
                sum(r["prompt_tokens"] for r in rows["rag-5"]) / len(rows["rag-5"]), 1
            )
    save_json(directory / "result.json", report)
    (directory / "result.md").write_text(target_markdown(report))
    return report


def full_coverage(report, split, expected, arms):
    if (
        report.get("split") != split
        or report.get("split_rows") != expected
        or report.get("rows_selected") != expected
    ):
        return False
    for arm in arms:
        result = report.get("arms", {}).get(arm, {})
        if not result.get("complete") or result.get("rows") != expected:
            return False
    return True


def soundness(reports):
    """The pre-registered verdict over the per-benchmark reports."""
    checks, missing = {}, []
    for target in gsm.STAGE3_CONFIGS:
        ci = (
            (reports.get(target) or {})
            .get("intervals", {})
            .get("soft-minus-closed-book")
        )
        report = reports.get(target) or {}
        expected = EXPECTED_TEST_ROWS[target]
        if (
            not full_coverage(
                report, "test", expected, ("closed-book", "rag-5", "soft")
            )
            or report.get("budget_override") is not None
            or not ci
            or ci.get("rows") != expected
            or report["intervals"].get("soft-minus-rag-5", {}).get("rows") != expected
        ):
            missing.append(target)
            continue
        checks[target] = {
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "mean_delta": ci["mean_delta"],
            "above_zero": ci["ci_low"] > 0,
            "not_below": ci["ci_high"] >= 0,
        }
    if missing:
        return {
            "rule": SOUNDNESS_RULE,
            "verdict": "incomplete",
            "missing": missing,
            "checks": checks,
        }
    passed = all(checks[t]["above_zero"] for t in SOUNDNESS_REQUIRED) and all(
        c["not_below"] for c in checks.values()
    )
    return {
        "rule": SOUNDNESS_RULE,
        "verdict": "sound" if passed else "not sound",
        "required_above_zero": list(SOUNDNESS_REQUIRED),
        "checks": checks,
    }


def score(args, scorer=None):
    scorer = scorer or ChoiceScorer(args.scorer, args.scorer_device, args.scorer_batch)
    tokenizer = None
    if args.report_doc_tokens:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.decoder, local_files_only=True)
    root = Path(args.output)
    targets = (
        args.benchmarks.split(",")
        if args.benchmarks
        else [t for t in TARGETS if (root / t / "generation.json").exists()]
    )
    reports = {t: score_target(args, t, scorer, tokenizer) for t in targets}
    summary = {
        "schema": SCHEMA,
        "output": str(root),
        "bootstrap": {
            "resamples": args.resamples,
            "seed": args.bootstrap_seed,
            "confidence": 0.95,
        },
        "benchmarks": {
            t: {
                "primary_metric": r["primary_metric"],
                "arms": {
                    a: r["arms"][a]["metrics"].get(r["primary_metric"])
                    for a in r["arms"]
                },
                "intervals": r["intervals"],
            }
            for t, r in reports.items()
        },
        "soundness": soundness(reports),
    }
    noise = (reports.get("factkg") or {}).get("intervals", {}).get("noise-minus-soft")
    if noise:
        summary["noise_test"] = {
            "benchmark": "factkg",
            "noise_minus_soft": noise,
            "expectation": "clearly below 0 (paper FactKG -5.93)",
        }
    restatement = reports.get("enwiki")
    if restatement and "soft" in restatement["arms"]:
        summary["restatement"] = {
            "split": restatement["split"],
            "rows": restatement["arms"]["soft"]["rows"],
            "rougeL": restatement["arms"]["soft"]["metrics"].get("rougeL"),
            "max_new_tokens": restatement["max_new_tokens"],
        }
    if args.require_full:
        verdict = summary["soundness"]
        missing = verdict.get("missing", [])
        if (
            not noise
            or noise["rows"] != EXPECTED_TEST_ROWS["factkg"]
            or not reports["factkg"]["arms"]["soft-noise"]["complete"]
        ):
            missing.append("factkg/soft-noise")
        if (
            not restatement
            or restatement["split"] != "validation"
            or restatement["budget_override"] is not None
            or restatement["rows_selected"] != RESTATEMENT_ROWS
            or restatement["indices_sha256"]
            != fingerprint(
                q.sample_rows(
                    restatement["split_rows"], RESTATEMENT_ROWS, RESTATEMENT_SEED
                )
            )
            or not restatement["arms"].get("soft", {}).get("complete")
        ):
            missing.append("enwiki/soft")
        if missing:
            verdict.update(verdict="incomplete", missing=missing)
    save_json(root / "result.json", summary)
    (root / "result.md").write_text(summary_markdown(summary))
    emit("scored", targets=targets, verdict=summary["soundness"]["verdict"])
    if args.require_full and summary["soundness"]["verdict"] == "incomplete":
        raise ValueError(f"incomplete test scores: {summary['soundness']['missing']}")
    return summary


def fmt_ci(ci):
    if not ci or not ci.get("rows"):
        return "n/a"
    bold = ci["ci_low"] > 0 or ci["ci_high"] < 0
    text = f"{ci['mean_delta']:+.2f} [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]"
    return f"**{text}**" if bold else text


def target_markdown(report):
    lines = [
        f"# {report['target']} ({report['split']}, {report['rows_selected']} rows)",
        "",
        f"Primary metric: {report['primary_metric']}. Scores x 100; intervals are"
        " paired bootstrap 95% CIs of the per-row primary score (bold: excludes 0).",
        "",
    ]
    names = sorted({m for a in report["arms"].values() for m in a["metrics"]})
    lines.append("| arm | rows | " + " | ".join(names) + " |")
    lines.append("|---|---:|" + "---:|" * len(names))
    for arm, scored in report["arms"].items():
        values = " | ".join(
            f"{scored['metrics'].get(n, float('nan')):.2f}" for n in names
        )
        lines.append(f"| {arm} | {scored['rows']} | {values} |")
    lines.append("")
    for label, ci in report["intervals"].items():
        lines.append(f"- {label}: {fmt_ci(ci)} ({ci.get('rows', 0)} rows)")
    by_type = report["arms"].get("soft", {}).get("by_question_type")
    if by_type:
        lines += ["", "| question type | rows | ROUGE-L | F1 |", "|---|---:|---:|---:|"]
        for kind, values in by_type.items():
            if values.get("rows"):
                lines.append(
                    f"| {kind} | {values['rows']} | {values.get('rougeL', 0):.2f} |"
                    f" {values.get('f1', 0):.2f} |"
                )
    if report.get("document_tokens"):
        lines += [
            "",
            "Document tokens per query: " + json.dumps(report["document_tokens"]),
        ]
    return "\n".join(lines) + "\n"


def summary_markdown(summary):
    lines = [
        "# Gemmarilla evaluation",
        "",
        "Primary metric per benchmark (x 100) and paired bootstrap 95% CIs",
        f"({summary['bootstrap']['resamples']} resamples, seed"
        f" {summary['bootstrap']['seed']}); bold CIs exclude 0.",
        "",
        "| benchmark | metric | closed-book | RAG-5 | soft | soft - closed-book | soft - RAG-5 |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for target, entry in summary["benchmarks"].items():
        arms = entry["arms"]

        def value(arm):
            v = arms.get(arm)
            return "n/a" if v is None else f"{v:.2f}"

        lines.append(
            f"| {target} | {entry['primary_metric']} | {value('closed-book')} |"
            f" {value('rag-5')} | {value('soft')} |"
            f" {fmt_ci(entry['intervals'].get('soft-minus-closed-book'))} |"
            f" {fmt_ci(entry['intervals'].get('soft-minus-rag-5'))} |"
        )
    if summary.get("noise_test"):
        lines += [
            "",
            "FactKG noise test (soft-noise - soft): "
            + fmt_ci(summary["noise_test"]["noise_minus_soft"]),
        ]
    if summary.get("restatement"):
        lines += [
            "",
            (
                f"Restatement (enwiki {summary['restatement']['split']}, {summary['restatement']['rows']} rows,"
                f" {summary['restatement']['max_new_tokens']} new tokens): ROUGE-L {summary['restatement']['rougeL']}"
            ),
        ]
    verdict = summary["soundness"]
    lines += ["", f"Soundness: **{verdict['verdict']}**. Rule: {verdict['rule']}."]
    if verdict.get("missing"):
        lines.append(f"Missing: {', '.join(verdict['missing'])}.")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------
# epoch selection


def epoch_dirs(run):
    return sorted(
        p for p in Path(run).glob("epoch-*") if (p / "candidate.json").exists()
    )


def select_epochs(args):
    """Per benchmark: the epoch whose soft arm scores best on the validation
    split (ties to the earlier epoch), read from
    ``<validation root>/<run key>/<epoch-NN>/<benchmark>/result.json``; PV4 and
    PMv2 choose among their personalization run's epochs; benchmarks without a
    validation split take the last Stage 3 epoch (upstream's only fixed
    choice: the personalization configs start from it)."""
    runs = dict(item.split("=", 1) for item in args.run)
    if "stage3" not in runs:
        raise ValueError("--run stage3=DIR is required")
    if args.require_full and set(runs) != {"stage3", *PERSONALIZED}:
        raise ValueError("full selection requires stage3, pv4 and pmv2 runs")
    candidates = {}
    for key, run in runs.items():
        protocol = json.loads((Path(run) / "protocol.json").read_text())
        count = protocol["epochs"]
        epochs = epoch_dirs(run)
        if not epochs or [d.name for d in epochs] != [
            f"epoch-{i:02d}" for i in range(count)
        ]:
            raise ValueError(f"{run} needs all {count} epoch candidates")
        if args.require_full and (
            count != 5 or protocol["recipe"] != PERSONALIZED.get(key, key)
        ):
            raise ValueError(f"expected five epochs of {key} in {run}")
        candidates[key] = epochs
    root = Path(args.validation_root)
    selection = {
        "schema": SCHEMA,
        "rule": {
            "with_validation": "best soft-arm primary metric on the validation split,"
            " ties to the earlier epoch",
            "without_validation": gsm.NO_VALIDATION_SELECTION,
            "personalized": "PV4 and PMv2 choose among their personalization run's"
            " epochs when --run pv4=/pmv2= are given",
        },
        "benchmarks": {},
    }
    for target in gsm.STAGE3_CONFIGS:
        key = target if target in runs and target in PERSONALIZED else "stage3"
        epochs = candidates[key]
        has_validation = target in VALIDATION_ROWS
        if not has_validation:
            chosen, scores = epochs[-1], None
            rule = gsm.NO_VALIDATION_SELECTION
        else:
            scores = {}
            expected = len(open_split(args.data_root, target, "validation", False))
            if args.require_full and expected != VALIDATION_ROWS[target]:
                raise ValueError(f"incomplete validation data for {target}")
            for directory in epochs:
                path = root / key / directory.name / target / "result.json"
                if not path.exists():
                    raise FileNotFoundError(f"missing validation result {path}")
                report = json.loads(path.read_text())
                if (
                    report.get("target") != target
                    or not full_coverage(report, "validation", expected, ("soft",))
                    or report.get("reader_sha256")
                    != vs.sha256_file(directory / "reader.safetensors")
                    or (args.require_full and report.get("budget_override") is not None)
                ):
                    raise ValueError(
                        f"incomplete or mismatched validation result {path}"
                    )
                scores[directory.name] = report["arms"]["soft"]["metrics"][
                    PRIMARY_METRIC[target]
                ]
            best = max(scores.values())
            chosen = next(d for d in epochs if scores[d.name] == best)
            rule = "best-validation-primary-metric"
        selection["benchmarks"][target] = {
            "reader": str(chosen),
            "reader_sha256": vs.sha256_file(chosen / "reader.safetensors"),
            "run": key,
            "epoch": chosen.name,
            "rule": rule,
            "primary_metric": PRIMARY_METRIC[target],
            "validation_scores": scores,
        }
    selection["benchmarks"]["enwiki"] = {
        "reader": str(candidates["stage3"][-1]),
        "reader_sha256": vs.sha256_file(
            candidates["stage3"][-1] / "reader.safetensors"
        ),
        "run": "stage3",
        "epoch": candidates["stage3"][-1].name,
        "rule": "last-stage3-epoch (restatement)",
    }
    save_json(args.output, selection)
    emit("selection", **{t: e["epoch"] for t, e in selection["benchmarks"].items()})
    return selection


# ----------------------------------------------------------------------------
# handoff export


def write_f32(path, array):
    return vs.write_array(path, np.asarray(array, dtype=np.float32), "<f4")


def export(args):
    """The Zig handoff: selected readers, protocol, prompts and reference rows
    (first ``--cases`` test rows per benchmark, soft arm), all hashed in
    candidate.json."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    selection = json.loads(Path(args.selection).read_text())
    readers, names = {}, {}
    for target in gsm.STAGE3_CONFIGS:
        entry = selection["benchmarks"][target]
        source = reader_for(target, args)
        name = f"{entry['run']}-{source.name}"
        names[target] = name
        if name not in readers:
            target_dir = out / "readers" / name
            target_dir.mkdir(parents=True, exist_ok=True)
            gsm.load_candidate(source)  # digests verified
            for file in ("reader.safetensors", "candidate.json", "protocol.json"):
                shutil.copyfile(source / file, target_dir / file)
            readers[name] = str(source)
    base = json.loads((Path(args.stage3) / "protocol.json").read_text())
    upstream = args.upstream_source
    prompts = {}
    for target in gsm.STAGE3_CONFIGS:
        protocol = target_protocol(target, upstream)  # never capped
        prompts[target] = {
            "system": protocol["system"],
            "suffix": protocol["suffix"],
            "max_new_tokens": protocol["max_new_tokens"],
            "max_length": protocol["max_length"],
        }
        save_json(out / "prompts" / f"{target}.json", prompts[target])
    handoff = {
        "schema": HANDOFF_SCHEMA,
        "stage3_protocol": base,
        "recipes": {
            "pooled_row_rule": vs.RECIPE,
            "pooled_key_rule": gsm.POOLED_KEY_RULE,
            "pooled_query_rule": gsm.POOLED_QUERY_RULE,
            "document_prompt": vs.DOCUMENT_PROMPT,
            "question_prompt": vs.QUERY_PROMPT,
            "chunking": gsm.POOLED_CHUNK_RULE,
            "placeholder": {
                "id": gsm.PLACEHOLDER_ID,
                "recipe": gsm.PLACEHOLDER_RECIPE,
            },
            "injection": gsm.INJECTION_RECIPE,
            "prompt": gsm.PROMPT_RECIPE,
            "labels": gsm.LABEL_RECIPE,
            "memory_rows": gsm.POOLED_SLOTS,
            "generation": "greedy, KV cache, stop at the decoder's EOS ids",
        },
        "benchmark_prompts": prompts,
        "checkpoint_choice": {
            t: {**selection["benchmarks"][t], "handoff_reader": f"readers/{names[t]}"}
            for t in gsm.STAGE3_CONFIGS
        },
        "selection_rule": selection["rule"],
        "readers": readers,
    }
    save_json(out / "protocol.json", handoff)
    reference_rows(args, out, names, selection)
    files = sorted(
        p for p in out.rglob("*") if p.is_file() and p.name != "candidate.json"
    )
    candidate = {
        "schema": HANDOFF_SCHEMA,
        "rollout_qualified": False,
        "experimental_only": True,
        "files": {str(p.relative_to(out)): vs.sha256_file(p) for p in files},
    }
    save_json(out / "candidate.json", candidate)
    emit("exported", output=str(out), files=len(files), readers=sorted(readers))
    return candidate


def reference_rows(args, out, names, selection):
    """Per benchmark the first ``--cases`` test rows through the soft arm,
    written as Qwen ``--soft-set`` files: ``cases.json`` ({"cases": [{name,
    question, documents, offset, ...}]}), ``vectors.f32`` (document vectors,
    FP16-exact F32, case order), ``questions.f32`` (one row per case) and
    ``memories.f32`` (16 rows per case, the rows the decoder received)."""
    evaluator = Evaluator(args)
    try:
        for target in gsm.STAGE3_CONFIGS:
            protocol = target_protocol(
                target, args.upstream_source, args.max_new_tokens
            )
            split = gsm.ParquetSplit(
                args.data_root,
                target,
                "test",
                optional=("collection_id", "choices", "hard"),
            )
            count = min(args.cases, len(split))
            reader = Path(selection["benchmarks"][target]["reader"])
            evaluator.load_reader(reader)
            store = evaluator.store.split(target, "test")
            cases, documents, questions, memories = [], [], [], []
            offset = 0
            for first in range(0, count, args.batch):
                rows = [
                    split.row(i) for i in range(first, min(first + args.batch, count))
                ]
                records, rows_memory = evaluator.run_batch(protocol, "soft", rows)
                for row, record, memory in zip(rows, records, rows_memory):
                    memory_offset = sum(m.shape[0] for m in memories)
                    vectors = store.documents(row["row"]).astype(np.float32)
                    documents.append(vectors)
                    questions.append(store.question(row["row"]).astype(np.float32))
                    memories.append(memory.float().cpu().numpy())
                    cases.append(
                        {
                            "name": record["name"],
                            "question": row["question"],
                            "documents": int(vectors.shape[0]),
                            "offset": offset,
                            "benchmark": target,
                            "config": target,
                            "split": "test",
                            "row": row["row"],
                            "collection_id": row.get("collection_id"),
                            "document_ids": [
                                [row.get("collection_id"), k]
                                for k in range(vectors.shape[0])
                            ],
                            "memory_offset": memory_offset,
                            "memory_rows": int(memory.shape[0]),
                            "prompt_ids": record["prompt_ids"],
                            "generated_ids": record["generated_ids"],
                            "answer": record["predictions"]["full"],
                            "expected": row["answer"],
                            "finish_reason": record["finish_reason"],
                            "max_new_tokens": record["max_new_tokens"],
                            "reader": f"readers/{names[target]}",
                        }
                    )
                    offset += int(vectors.shape[0])
            directory = out / "reference" / target
            directory.mkdir(parents=True, exist_ok=True)
            files = {
                "vectors.f32": write_f32(
                    directory / "vectors.f32", np.concatenate(documents)
                ),
                "questions.f32": write_f32(
                    directory / "questions.f32", np.stack(questions)
                ),
                "memories.f32": write_f32(
                    directory / "memories.f32", np.concatenate(memories)
                ),
            }
            save_json(
                directory / "cases.json",
                {
                    "schema": HANDOFF_SCHEMA,
                    "benchmark": target,
                    "document_width": vs.EMBEDDING_DIM,
                    "memory_width": int(memories[0].shape[1]),
                    "memory_dtype": str(
                        evaluator.trainer.text.embed_tokens.weight.dtype
                    ),
                    "prompt": f"prompts/{target}.json",
                    "files": files,
                    "cases": cases,
                },
            )
            emit("reference-rows", target=target, cases=len(cases))
    finally:
        evaluator.close()


# ----------------------------------------------------------------------------
# GPU-hour projection of the evaluation (from a measured sample)


def eval_projection(sample_root, target_gpus=(2, 8), selection_epochs=5):
    """GPU hours of the full evaluation from a ``generate`` sample: seconds
    per row per (benchmark, arm) on one GPU times the full row counts: test
    arms, FactKG noise, restatement (512 rows) and the epoch selection (soft
    arm on the validation splits for every Stage 3 and personalization
    epoch)."""
    root = Path(sample_root)
    rate = {}
    for target in TARGETS:
        for arm in ARMS:
            rows = (
                read_rows(root / target / arm) if (root / target / arm).is_dir() else []
            )
            if rows:
                rate[(target, arm)] = sum(r["seconds"] for r in rows) / len(rows)
    jobs = []
    for target, rows in EXPECTED_TEST_ROWS.items():
        for arm in ("closed-book", "rag-5", "soft"):
            jobs.append(("test", target, arm, rows))
    jobs.append(("noise", "factkg", "soft-noise", EXPECTED_TEST_ROWS["factkg"]))
    jobs.append(("restatement", "enwiki", "soft", 3 * RESTATEMENT_ROWS))
    for target, rows in VALIDATION_ROWS.items():
        jobs.append(("selection", target, "soft", rows * selection_epochs))
        if target in PERSONALIZED:
            jobs.append(("personalization", target, "soft", rows * selection_epochs))
    lines, totals = [], {}
    for kind, target, arm, rows in jobs:
        seconds = rate.get((target, arm)) or rate.get((target, "soft"))
        if seconds is None:
            continue
        hours = rows * seconds / 3600
        totals[kind] = totals.get(kind, 0.0) + hours
        lines.append(
            {
                "kind": kind,
                "target": target,
                "arm": arm,
                "rows": rows,
                "gpu_hours": round(hours, 2),
            }
        )
    total = sum(totals.values())
    return {
        "generations": sum(count for _, _, _, count in jobs),
        "measured_seconds_per_row": {
            f"{t}/{a}": round(s, 4) for (t, a), s in rate.items()
        },
        "jobs": lines,
        "gpu_hours": {k: round(v, 2) for k, v in totals.items()},
        "gpu_hours_total": round(total, 2),
        "wall_hours": {str(g): round(total / g, 2) for g in target_gpus},
        "unmeasured": sorted(
            {
                f"{t}/{a}"
                for _, t, a, _ in jobs
                if (t, a) not in rate and (t, "soft") not in rate
            }
        ),
    }


# ----------------------------------------------------------------------------
# CLI


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    paths = gsm.default_assets()

    def assets(p, *names):
        flags = {
            "decoder": "--decoder",
            "upstream_source": "--upstream-source",
            "data_root": "--data-root",
            "vector_store": "--vector-store",
            "scorer": "--scorer",
        }
        for name in names:
            p.add_argument(flags[name], type=Path, default=paths[name])

    g = sub.add_parser("generate", help="greedy, batched, rank-sharded generation")
    assets(g, "decoder", "upstream_source", "data_root", "vector_store")
    g.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    g.add_argument("--benchmarks", default=",".join(gsm.STAGE3_CONFIGS))
    g.add_argument("--arms", default="closed-book,rag-5,soft")
    g.add_argument("--split", help="default: test (enwiki: validation)")
    g.add_argument("--candidate", type=Path, help="reader for every soft arm")
    g.add_argument(
        "--selection", type=Path, help="selection.json (per-benchmark readers)"
    )
    g.add_argument("--first", type=int, help="only the first N rows")
    g.add_argument("--limit", type=int, help="a seeded sample of N rows")
    g.add_argument("--eval-seed", type=int, default=23)
    g.add_argument(
        "--require-full",
        action="store_true",
        help="fail unless test splits have the paper's row counts",
    )
    g.add_argument("--batch", type=int, default=32)
    g.add_argument(
        "--max-new-tokens", type=int, help="cap every budget (smoke runs only)"
    )
    g.add_argument("--output", type=Path, required=True)

    s = sub.add_parser(
        "score", help="upstream metrics, bootstrap CIs, soundness verdict"
    )
    assets(s, "decoder", "upstream_source", "data_root", "scorer")
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--benchmarks", help="default: every scored target under --output")
    s.add_argument("--scorer-device", default="cuda")
    s.add_argument("--scorer-batch", type=int, default=64)
    s.add_argument("--resamples", type=int, default=q.BOOTSTRAP_RESAMPLES)
    s.add_argument("--bootstrap-seed", type=int, default=23)
    s.add_argument("--report-doc-tokens", action="store_true")
    s.add_argument(
        "--require-full",
        action="store_true",
        help="require all test arms, noise and restatement",
    )

    e = sub.add_parser(
        "select-epochs", help="per-benchmark reader choice -> selection.json"
    )
    assets(e, "data_root")
    e.add_argument(
        "--run", action="append", required=True, help="stage3=DIR, pv4=DIR, pmv2=DIR"
    )
    e.add_argument("--validation-root", type=Path, required=True)
    e.add_argument(
        "--require-full",
        action="store_true",
        help="require all three five-epoch runs and full validation budgets",
    )
    e.add_argument("--output", type=Path, required=True)

    x = sub.add_parser("export", help="the Zig handoff bundle and reference rows")
    assets(x, "decoder", "upstream_source", "data_root", "vector_store")
    x.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    x.add_argument("--stage3", type=Path, required=True)
    x.add_argument("--selection", type=Path, required=True)
    x.add_argument("--cases", type=int, default=HANDOFF_CASES)
    x.add_argument("--batch", type=int, default=8)
    x.add_argument(
        "--max-new-tokens", type=int, help="cap every budget (smoke runs only)"
    )
    x.add_argument("--output", type=Path, required=True)

    p = sub.add_parser("project", help="evaluation GPU hours from a generate sample")
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--target-gpus", type=int, nargs="+", default=[2, 8])
    p.add_argument("--output", type=Path)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        generate(args)
    elif args.command == "score":
        score(args)
    elif args.command == "select-epochs":
        select_epochs(args)
    elif args.command == "export":
        export(args)
    else:
        report = eval_projection(args.sample, args.target_gpus)
        emit("eval-projection", **report)
        if args.output is not None:
            save_json(args.output, report)


if __name__ == "__main__":
    sys.exit(main())
