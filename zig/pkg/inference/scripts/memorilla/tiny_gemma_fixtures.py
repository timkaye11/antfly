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

"""Test support: tiny random-weight EmbeddingGemma 2 and Gemma 4 models built
from the local configs, plus small Memorilla-Data-shaped parquet splits.

The real tokenizers, chat template and configs are read from the local model
directories (nothing is downloaded); only the text geometry shrinks (vocab and
special token ids stay, so the image placeholder and the chat framing are the
real ones). The decoder is a real ``Gemma4ForConditionalGeneration``, so the
trainer's memory-injection and loss paths run unchanged.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import torch

DECODER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
)
ENCODER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
WORDS = (
    "river mountain city archive harbor engine garden winter signal market "
    "library bridge forest station theory museum castle valley ocean island "
    "railway festival printer lantern quarry orchard canal meadow observatory "
    "cathedral tunnel glacier copper silver violin painter scholar merchant "
    "captain doctor farmer pilot sailor teacher writer founded built opened "
    "described studied crossed produced recorded measured restored named "
    "ancient modern northern southern eastern western quiet famous early late"
).split()
RECONSTRUCT = "Reconstruct the information you have in memory."


def link_files(source, target, names):
    for name in names:
        path = Path(source) / name
        if not path.exists():
            continue
        destination = Path(target) / name
        try:
            os.symlink(path, destination)
        except OSError:
            shutil.copyfile(path, destination)


def _config(source):
    config = json.loads((Path(source) / "config.json").read_text())
    for key in ("architectures", "transformers_version"):
        config.pop(key, None)
    return config


def tiny_encoder(directory, source, seed=0):
    """A 2-layer EmbeddingGemma 2 (text only, hidden 32, real vocabulary and
    768-wide projection) saved to ``directory`` with the source tokenizer."""
    from transformers.models.embedding_gemma2 import (
        EmbeddingGemma2Config,
        EmbeddingGemma2Model,
    )

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = _config(source)
    config["text_config"].update(
        hidden_size=32,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        hidden_size_per_layer_input=16,
        per_layer_config={"01": {"head_dim": 32, "num_key_value_heads": 1}},
        sliding_window=8,
    )
    config["vision_config"] = None
    config["audio_config"] = None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = EmbeddingGemma2Model(EmbeddingGemma2Config(**config))
    model.save_pretrained(directory)
    link_files(source, directory, ENCODER_FILES)
    return directory


def tiny_decoder(directory, source, seed=0):
    """A 2-layer Gemma 4 (hidden 64, per-layer inputs 16, real vocabulary,
    softcap and image token) saved to ``directory`` with the source tokenizer
    and chat template."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = _config(source)
    config["text_config"].update(
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        global_head_dim=32,
        intermediate_size=128,
        hidden_size_per_layer_input=16,
        num_kv_shared_layers=0,
    )
    config["vision_config"] = None
    config["audio_config"] = None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Gemma4ForConditionalGeneration(Gemma4Config(**config))
    model.save_pretrained(directory)
    link_files(source, directory, DECODER_FILES)
    return directory


def passage(rng, low, high):
    words = [rng.choice(WORDS) for _ in range(rng.randint(low, high))]
    words[0] = words[0].capitalize()
    return " ".join(words) + "."


def write_split(root, config, split, rows, group_rows):
    """Memorilla-Data-shaped parquet (one shard, row groups of
    ``group_rows``): collection_id, question, answer, [choices, hard,]
    documents."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = Path(root) / "data" / config
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}-00000-of-00001.parquet"
    fields = [
        ("collection_id", pa.int64()),
        ("question", pa.string()),
        ("answer", pa.string()),
    ]
    if "choices" in rows[0]:
        fields.append(("choices", pa.list_(pa.string())))
    if "hard" in rows[0]:
        fields.append(("hard", pa.bool_()))
    fields.append(("documents", pa.list_(pa.string())))
    schema = pa.schema(fields)
    writer = pq.ParquetWriter(path, schema)
    for start in range(0, len(rows), group_rows):
        piece = rows[start : start + group_rows]
        writer.write_table(
            pa.table(
                {name: [r[name] for r in piece] for name in schema.names},
                schema=schema,
            )
        )
    writer.close()
    return path


def enwiki_rows(rng, count, offset=0):
    rows = []
    for index in range(count):
        docs = [passage(rng, 4, 40) for _ in range(rng.randint(1, 3))]
        rows.append(
            {
                "collection_id": offset + index,
                "question": RECONSTRUCT,
                "answer": " ".join(docs),
                "documents": docs,
            }
        )
    return rows


def shared_rows(rng, collections, questions_per_collection):
    """Rows whose collections repeat (NarrativeQA-like), interleaved so a
    collection's rows span several row groups."""
    books = {
        cid: [passage(rng, 6, 30) for _ in range(rng.randint(2, 5))]
        for cid in range(100, 100 + collections)
    }
    rows = []
    for turn in range(questions_per_collection):
        for cid, docs in books.items():
            rows.append(
                {
                    "collection_id": cid,
                    "question": f"What does part {turn} of story {cid} describe?",
                    "answer": passage(rng, 2, 8),
                    "documents": docs,
                }
            )
    return rows


def tiny_memorilla_data(root, seed=7, train_rows=72, validation_rows=8):
    """enwiki train/validation (unique collections, 1-3 documents) and a
    narrativeqa-like test split whose collections span row groups."""
    rng = random.Random(seed)
    write_split(root, "enwiki", "train", enwiki_rows(rng, train_rows), 24)
    write_split(
        root, "enwiki", "validation", enwiki_rows(rng, validation_rows, 10_000), 8
    )
    write_split(root, "narrativeqa", "test", shared_rows(rng, 3, 4), 5)
    return Path(root)


# Upstream's split availability: PubMedQA, LaMP-4 and LaMP-7 have no
# validation split.
BENCHMARK_SPLITS = {
    "pv4": ("train", "validation", "test"),
    "pmv2": ("train", "validation", "test"),
    "factkg": ("train", "validation", "test"),
    "triviaqa": ("train", "validation", "test"),
    "narrativeqa": ("train", "validation", "test"),
    "pubmedqa": ("train", "test"),
    "lamp4": ("train", "test"),
    "lamp7": ("train", "test"),
}


def benchmark_row(rng, config, index, collection, documents):
    """One row shaped like the benchmark's Memorilla-Data rows."""
    row = {"collection_id": collection, "documents": documents}
    topic = rng.choice(WORDS)
    if config in ("pv4", "pmv2"):
        choices = [passage(rng, 2, 6) for _ in range(5)]
        if index % 3 == 0:
            choices[4] = ""
        row.update(
            question=f"Which {topic} would the user choose next?",
            answer=choices[index % 4],
            choices=choices,
        )
        if config == "pv4":
            row["hard"] = index % 2 == 0
    elif config == "factkg":
        row.update(
            question=f"Is it true that the {topic} was {rng.choice(WORDS)}?",
            answer=rng.choice(["True", "False"]),
            choices=["True", "False"],
        )
    elif config == "pubmedqa":
        polarity = rng.choice(["Yes", "No", "Maybe"])
        row.update(
            question=f"Does the {topic} change the outcome?",
            answer=f"{polarity}. {passage(rng, 4, 10)}",
        )
    elif config in ("lamp4", "lamp7"):
        row.update(
            question=f"Write a headline: {passage(rng, 6, 14)}",
            answer=passage(rng, 3, 8),
        )
    else:
        row.update(
            question=f"{rng.choice(['Who', 'What', 'Where', 'Why'])} is the {topic}?",
            answer=passage(rng, 1, 4),
        )
    return row


def tiny_benchmark_data(root, seed=11, train_rows=8, eval_rows=4):
    """The eight Stage 3 benchmarks (upstream splits; choices for PV4, PMv2
    and FactKG, hard flags for PV4; shared collections for PV4, PMv2 and
    NarrativeQA) plus enwiki train/validation for the replay."""
    rng = random.Random(seed)
    root = Path(root)
    write_split(root, "enwiki", "train", enwiki_rows(rng, 24), 12)
    write_split(root, "enwiki", "validation", enwiki_rows(rng, 6, 10_000), 6)
    collection = 1_000
    for config, splits in BENCHMARK_SPLITS.items():
        shared = config in ("pv4", "pmv2", "narrativeqa")
        for split in splits:
            count = train_rows if split == "train" else eval_rows
            books = {}
            rows = []
            for index in range(count):
                if shared:
                    key = collection + index % 2
                    if key not in books:
                        books[key] = [
                            passage(rng, 4, 20) for _ in range(rng.randint(2, 4))
                        ]
                    rows.append(benchmark_row(rng, config, index, key, books[key]))
                else:
                    documents = [passage(rng, 4, 20) for _ in range(rng.randint(1, 4))]
                    rows.append(
                        benchmark_row(rng, config, index, collection + index, documents)
                    )
            collection += count + 10
            write_split(root, config, split, rows, 3)
    return root
