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

"""Learn a Gemmarilla exact-token sidecar using Memorilla's span head.

Only the head is trained. The frozen bidirectional EmbeddingGemma 2 encoder
reads a question followed by one passage. Inputs are either normalized projected
tokens or normalized final and layer-16 states. Neither pooled reader weights nor decoder
outputs are used for supervision.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import qwen_span_copy as span
import sentencepiece as spm
import torch
from safetensors.torch import load_file, save_file

SCHEMA = "antfly.gemmarilla.span-window.v1"
DUAL = "antfly.gemmarilla.span-window.dual16.v2"
WIDTH = 768
MAX_DOC = 512
MAX_QUESTION = 256
MAX_SPAN = 30
WINDOW = 32


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokenizer(path):
    return spm.SentencePieceProcessor(model_file=str(path / "tokenizer.model"))


def prefix(tok, question):
    if not question.strip():
        raise ValueError("empty question")
    ids = tok.encode(f"Question: {question.strip()}\nPassage:\n")
    if len(ids) > MAX_QUESTION:
        raise ValueError("question too long for span head")
    return [tok.bos_id(), *ids]


def targets(tok, ids, answer, counts):
    """Re-align labels with Gemma IDs. Qwen's pointer indices do not transfer."""
    bounds = span.doc_bounds(counts)
    result = set()
    for text in (answer.strip(), " " + answer.strip()):
        pieces = tok.encode(text)
        if pieces and pieces[0] == tok.piece_to_id("▁"):
            pieces = pieces[1:]
        if 0 < len(pieces) <= MAX_SPAN:
            result.update(span.gold_spans(ids, pieces, bounds))
    return sorted(result)


def prepare(tok, row):
    docs = [tok.encode(d) for d in row["documents"]]
    if not 1 <= len(docs) <= 2 or any(not d or len(d) > MAX_DOC for d in docs):
        return None
    if (
        not row["question"].strip()
        or len(tok.encode(row["question"])) > MAX_QUESTION - 16
    ):
        return None
    counts = list(map(len, docs))
    gold = (
        targets(tok, [i for d in docs for i in d], row["answer"], counts)
        if row["kind"] == "positive"
        else []
    )
    if row["kind"] == "positive" and not gold:
        return None
    return {
        "name": row["name"],
        "source": row["source"],
        "kind": row["kind"],
        "counts": counts,
        "gold": gold,
        "rows": sum(counts),
    }, (prefix(tok, row["question"]), docs)


def sample(args, tok, split, quotas):
    # The QA prep contains train-split rows only. Respect its held-out bit
    # and never consume the official benchmark validation or test rows.
    out = []
    excluded = (
        {row["name"] for row in span.read_rows(args.reserve)} if args.reserve else set()
    )
    for source, limit in span.parse_quotas(quotas).items():
        if source == "depot":
            rows = span.depot_rows(args.depot, "train" if split == "train" else "dev")
        else:
            rows = []
            with (args.examples / f"{source}.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    if row["split"] != "train" or row["source"] != source:
                        raise ValueError("expected a prepared training split")
                    if row["heldout"] == (split != "train") and row["kind"] in (
                        "positive",
                        "negative",
                    ):
                        rows.append(row)
        random.Random(f"{args.seed}:{source}").shuffle(rows)
        count = 0
        for row in rows:
            if count >= limit:
                break
            if row["name"] in excluded:
                continue
            item = prepare(tok, row)
            if item is not None:
                out.append(item)
                count += 1
        print(split, source, count, flush=True)
    if split == "train" and args.extra:
        for row in span.read_rows(args.extra):
            if row["source"] != "dispatch" or row["name"] in excluded:
                raise ValueError("unexpected synthetic example")
            item = prepare(tok, row)
            if item is not None:
                out.append(item)
    random.Random(args.seed).shuffle(out)
    return out


def encoder(path):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
    return model.language_model.eval().requires_grad_(False).cuda()


@torch.no_grad()
def features(model, tok, layouts, batch, *, dual=False):
    """Group similar lengths for encoding, then restore exact document order."""
    inputs = [(p, d) for p, docs in layouts for d in docs]
    order = sorted(range(len(inputs)), key=lambda i: sum(map(len, inputs[i])))
    results = [None] * len(inputs)
    for start in range(0, len(order), batch):
        indices = order[start : start + batch]
        sequences = [
            torch.tensor([*inputs[i][0], *inputs[i][1], tok.eos_id()]) for i in indices
        ]
        ids = torch.nn.utils.rnn.pad_sequence(
            sequences, batch_first=True, padding_value=tok.pad_id()
        ).cuda()
        mask = (
            torch.arange(ids.size(1), device=ids.device)[None]
            < torch.tensor([len(s) for s in sequences], device=ids.device)[:, None]
        )
        if dual:
            from gemma_memory import EncoderTaps

            taps = EncoderTaps(model, 16)
            try:
                states = taps.run({"input_ids": ids, "attention_mask": mask.long()})
            finally:
                taps.close()
        else:
            states = (
                model(input_ids=ids, attention_mask=mask.long()).last_hidden_state,
            )
        h = (
            torch.cat(
                [torch.nn.functional.normalize(x.float(), dim=-1) for x in states],
                dim=-1,
            )
            .half()
            .cpu()
        )
        for i, states in zip(indices, h, strict=True):
            p, d = inputs[i]
            results[i] = states[len(p) : len(p) + len(d)]
    return torch.cat(results)


def cache(args):
    tok = tokenizer(args.encoder)
    model = encoder(args.encoder)
    info = {
        "schema": DUAL if args.dual else SCHEMA,
        "reserve_sha256": digest(args.reserve) if args.reserve else None,
        "extra_sha256": digest(args.extra) if args.extra else None,
        "encoder_sha256": digest(args.encoder / "model.safetensors"),
        "tokenizer_sha256": digest(args.encoder / "tokenizer.model"),
        "seed": args.seed,
    }
    for split, quotas in [("calibration", args.calibration), ("train", args.train)]:
        root = args.output / split
        root.mkdir(parents=True, exist_ok=False)
        rows = sample(args, tok, split, quotas)
        stats = Counter(m["kind"] for m, _ in rows)
        if not stats["positive"] or not stats["negative"]:
            raise ValueError("both answerable and no-answer examples required")
        with (root / "index.jsonl").open("x") as f:
            for start in range(0, len(rows), 256):
                name = f"rows-{start:06d}.safetensors"
                shard = rows[start : start + 256]
                x = features(
                    model,
                    tok,
                    [layout for _, layout in shard],
                    args.batch,
                    dual=args.dual,
                )
                if (
                    x.shape
                    != (sum(m["rows"] for m, _ in shard), 1024 if args.dual else WIDTH)
                    or not x.isfinite().all()
                ):
                    raise ValueError("invalid token features")
                save_file({"features": x}, root / name)
                offset = 0
                for meta, _ in shard:
                    f.write(json.dumps(dict(meta, shard=name, offset=offset)) + "\n")
                    offset += meta["rows"]
                print(split, start + len(shard), "/", len(rows), flush=True)
        span.save_json(
            root / "cache.json",
            dict(
                info,
                split=split,
                quotas=quotas,
                counts=stats,
                index_sha256=digest(root / "index.jsonl"),
            ),
        )


def train(args):
    args.heldout_cache = args.cache / "calibration"
    args.cache = args.cache / "train"
    caches = []
    seen = set()
    for path, split in [(args.cache, "train"), (args.heldout_cache, "calibration")]:
        info = json.loads((path / "cache.json").read_text())
        if (
            info["schema"] not in (SCHEMA, DUAL)
            or info["split"] != split
            or info["index_sha256"] != digest(path / "index.jsonl")
        ):
            raise ValueError("unverified Gemmarilla feature cache")
        for row in span.read_rows(path / "index.jsonl"):
            if row["name"] in seen:
                raise ValueError("duplicate training or calibration example")
            seen.add(row["name"])
        caches.append(info)
    if any(
        caches[0].get(key) != caches[1].get(key)
        for key in (
            "schema",
            "encoder_sha256",
            "tokenizer_sha256",
            "reserve_sha256",
            "extra_sha256",
        )
        if key in caches[0] or key in caches[1]
    ):
        raise ValueError("training and calibration encoders differ")
    args.output.mkdir(parents=True, exist_ok=False)
    schema = caches[0]["schema"]
    if schema == DUAL:
        args.hidden, args.heads = 512, 8
    head, result = span.fit_span_head(
        args, width=1024 if schema == DUAL else WIDTH, schema=schema
    )
    threshold = result["evaluations"][-1]["gate_threshold"]
    config = {
        "schema": schema,
        "encoder_sha256": caches[0]["encoder_sha256"],
        "tokenizer_sha256": caches[0]["tokenizer_sha256"],
        "weights_sha256": digest(args.output / "span-head.safetensors"),
        "head": head.config,
        "threshold": threshold,
    }
    span.save_json(
        args.output / "result.json", dict(result, caches=caches, completed=True)
    )
    span.save_json(args.output / "span.json", config)


def load_head(path, encoder_path):
    config = json.loads((path / "span.json").read_text())
    weights = path / "span-head.safetensors"
    if (
        config["schema"] not in (SCHEMA, DUAL)
        or config["weights_sha256"] != digest(weights)
        or config["encoder_sha256"] != digest(encoder_path / "model.safetensors")
        or config["tokenizer_sha256"] != digest(encoder_path / "tokenizer.model")
        or not math.isfinite(config["threshold"])
    ):
        raise ValueError("span profile mismatch")
    if config["head"]["width"] != (1024 if config["schema"] == DUAL else WIDTH):
        raise ValueError("invalid span feature width")
    head = span.SpanHead(**config["head"])
    head.load_state_dict(load_file(weights))
    return head.eval().requires_grad_(False), config["threshold"]


def evidence(tok, documents, ranking, docs, start, end, threshold):
    """Decode a selected source span and its supporting window for inspection."""
    bounds = span.doc_bounds(list(map(len, docs)))
    ids = [i for d in docs for i in d]
    if not torch.isfinite(start).all() or not torch.isfinite(end).all():
        raise ValueError("nonfinite span scores")
    s, e, score, null = span.best_span(start, end, bounds, MAX_SPAN)
    lo, hi = span.evidence_window(
        list(range(len(ids))),
        s,
        e,
        bounds,
        WINDOW,
        0.65,
        lambda i: (
            all(i != lo for lo, _ in bounds)
            and not tok.decode([ids[i]]).startswith((" ", "\n", "\t", "\r"))
        ),
    )
    index = next(i for i, (a, b) in enumerate(bounds) if a <= s < b)
    origin = bounds[index][0]
    doc = ranking[index]
    window = tok.decode(ids[lo:hi])
    answer = tok.decode(ids[s : e + 1])
    if (
        not documents[doc].startswith(tok.decode(ids[origin:lo]) + window)
        or answer not in window
    ):
        raise ValueError("nonliteral span")
    return {
        "open": score - null >= threshold,
        "margin": score - null,
        "threshold": threshold,
        "document": doc,
        "token_start": s - origin,
        "token_end": e + 1 - origin,
        "span_text": answer.strip(),
        "window_start": lo - origin,
        "window_ids": ids[lo:hi],
        "window_text": window,
    }


@torch.inference_mode()
def predict(encoder_path, head_path, cases, vectors):
    """Reference path using the same pooled question/document inputs as Zig."""
    head, threshold = load_head(head_path, encoder_path)
    tok = tokenizer(encoder_path)
    model = encoder(encoder_path)
    for case, x in zip(cases, vectors, strict=True):
        scores = x[1:].double() @ x[0].double()
        ranking = scores.argsort(descending=True, stable=True)[:2].tolist()
        docs = [tok.encode(case["documents"][i]) for i in ranking]
        if not docs or any(not d or len(d) > MAX_DOC for d in docs):
            raise ValueError("invalid document length")
        if any(
            i < 107 or i in (255999, 256000) or 258880 <= i <= 258884
            for d in docs
            for i in d
        ):
            raise ValueError("control token in evidence")
        layout = (prefix(tok, case["question"]), docs)
        rows = features(model, tok, [layout], 2, dual=head.config["width"] == 1024)
        bounds = span.doc_bounds(list(map(len, docs)))
        start, end, _ = head(*span.pad_batch([rows], [bounds]))
        yield evidence(
            tok, case["documents"], ranking, docs, start[0], end[0], threshold
        )


@torch.inference_mode()
def demo(args):
    """Compare calibrated and always-included records on fixed synthetic prompts."""
    import base64

    from browser_examples import decode, memory_rows

    fixture = json.loads(args.fixture.read_text())
    cases = fixture["cases"]
    vectors = [
        torch.frombuffer(
            bytearray(base64.b64decode(c["gemma"]["input"])), dtype=torch.float32
        ).view(-1, WIDTH)
        for c in cases
    ]
    reader_hash, memories = memory_rows(args.reader, True, vectors)
    if reader_hash != fixture["weights"]["gemma"]:
        raise ValueError("playground reader mismatch")
    prompt = json.loads((args.reader / "prompts.json").read_text())["triviaqa"]
    for case, record in zip(
        cases, predict(args.encoder, args.head, cases, vectors), strict=True
    ):
        case["evidence"] = record
    answers = decode(args.decoder, True, cases, memories, prompt, with_evidence=True)
    rows = []
    for case, (answer, _) in zip(cases, answers, strict=True):
        record = case["evidence"]
        gated = answer if record["open"] else case["gemma"]["answer"]
        print(case["title"], repr(record["span_text"]), record["open"], gated, answer)
        rows.append(
            {
                "title": case["title"],
                "evidence": record,
                "gated": gated,
                "always": answer,
            }
        )
    span.save_json(
        args.output,
        {
            "head_sha256": digest(args.head / "span-head.safetensors"),
            "reader_sha256": reader_hash,
            "cases": rows,
        },
    )


@torch.inference_mode()
def probe(args):
    """Paired short-answer diagnostic on synthetic names, codes and absent fields."""
    from browser_examples import decode, encode, memory_rows

    cases = json.loads(args.fixture.read_text())["cases"]
    vectors = list(encode(args.encoder, True, cases))
    reader_hash, memories = memory_rows(args.reader, True, vectors)
    prompt = json.loads((args.reader / "prompts.json").read_text())["triviaqa"]
    prompt["suffix"] = (
        "\nReturn just the exact name or code. If the requested detail is missing, return UNKNOWN."
    )
    prompt["max_new_tokens"] = 20
    records = list(predict(args.encoder, args.head, cases, vectors))
    requests, inputs = [], []
    for case, record, memory in zip(cases, records, memories, strict=True):
        request = {k: case[k] for k in ("question", "documents")}
        requests.append(request)
        inputs.append(memory)
        if record["open"]:
            requests.append(dict(request, evidence=record))
            inputs.append(memory)
    answers = decode(args.decoder, True, requests, inputs, prompt, with_evidence=True)
    rows = []
    counts = {}
    for case, record in zip(cases, records, strict=True):
        soft = next(answers)[0]
        gated = next(answers)[0] if record["open"] else soft
        category, gold = case["category"], case["answer"]
        stats = counts.setdefault(category, Counter())
        stats["cases"] += 1
        stats["soft"] += int(soft == gold)
        stats["gated"] += int(gated == gold)
        stats["open"] += int(record["open"])
        stats["span"] += int(record["span_text"] == gold)
        rows.append(
            {"id": case["id"], "soft": soft, "gated": gated, "evidence": record}
        )
    print(json.dumps(counts))
    span.save_json(
        args.output,
        {
            "reader_sha256": reader_hash,
            "head_sha256": digest(args.head / "span-head.safetensors"),
            "fixture_sha256": digest(args.fixture),
            "counts": counts,
            "cases": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cache")
    for key in ("encoder", "examples", "depot", "output"):
        c.add_argument("--" + key, type=Path, required=True)
    c.add_argument("--batch", type=int, default=48)
    c.add_argument(
        "--dual", action="store_true", help="use final and layer 16 token features"
    )
    c.add_argument(
        "--reserve", type=Path, help="exclude these JSONL examples from both caches"
    )
    c.add_argument(
        "--extra", type=Path, help="additional synthetic dispatch training rows"
    )
    c.add_argument("--seed", type=int, default=23)
    c.add_argument(
        "--train", default="depot=2000,squad_v2=5000,triviaqa=3000,drop=1500,coqa=1500"
    )
    c.add_argument(
        "--calibration", default="depot=200,squad_v2=200,triviaqa=200,drop=100,coqa=100"
    )
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--seed", type=int, default=23)
    t.set_defaults(
        hidden=256,
        layers=2,
        heads=4,
        dropout=0.1,
        max_documents=2,
        max_span=MAX_SPAN,
        window=WINDOW,
        left_fraction=0.65,
        lr=0.0004,
        warmup=120,
        weight_decay=0.01,
        exclude_sources="",
        log_every=100,
    )
    for command in ("demo", "probe"):
        d = sub.add_parser(command)
        for key in ("encoder", "decoder", "reader", "head", "fixture", "output"):
            d.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if getattr(args, "batch", 1) <= 0 or getattr(args, "epochs", 1) <= 0:
        parser.error("batch size and epochs must be positive")
    {"cache": cache, "train": train, "demo": demo, "probe": probe}[args.command](args)


if __name__ == "__main__":
    main()
