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

"""Regenerate the browser's synthetic comparisons locally with frozen models."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import sentencepiece as spm
import torch
from decoder_reference import prepare_prompt
from reference import Inputs, ReferenceMemory, pack_attention_weights
from safetensors.torch import load_file
from torch.nn.functional import normalize
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


def examples():
    for city, country in [("Tokyo", "Japan"), ("Paris", "France")]:
        yield {
            "title": f"Retreat in {city}",
            "question": "Which city hosted the annual research retreat?",
            "documents": [
                (
                    f"The annual research retreat was hosted in {city}, {country}. "
                    f"The researchers gathered in {city} for a week of workshops."
                ),
            ],
            "expected": city,
        }
    for name in ["Berlin", "Lisbon"]:
        yield {
            "title": f"Two events in {name} and Rome",
            "question": "Which city hosted the annual research retreat?",
            "documents": [
                "The trustees held their annual budget meeting in Rome, Italy.",
                f"The annual research retreat took place in {name}. The group spent a week in {name}.",
            ],
            "expected": name,
        }
    for count in ["1,765", "2,043"]:
        yield {
            "title": f"Census of {count}",
            "question": "How many residents lived in Alder Bay in 2010?",
            "documents": [
                f"The 2010 census recorded {count} residents in Alder Bay. The town had 668 households.",
            ],
            "expected": count,
        }


def encode(path, gemma, cases):
    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
    if gemma:
        tok = spm.SentencePieceProcessor(model_file=str(path / "tokenizer.model"))
        model = model.language_model
        projection = model.embedding_projection.weight.detach().float().cuda()
        model.embedding_projection = torch.nn.Identity()
    else:
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = model.eval().cuda()
    for case in cases:
        rows = []
        for i, text in enumerate([case["question"], *case["documents"]]):
            if gemma:
                prefix = (
                    "title: none | text: " if i else "task: search result | query: "
                )
                ids = [tok.bos_id(), *tok.encode(prefix + text), tok.eos_id()]
                t = torch.tensor([ids], device="cuda")
                h = model(
                    input_ids=t, attention_mask=torch.ones_like(t)
                ).last_hidden_state
                row = h.float().mean(dim=1) @ projection.T
            else:
                t = tok(text, return_tensors="pt").to("cuda")
                row = model(**t, use_cache=False).last_hidden_state[:, -1].float()
            rows.append(normalize(row).half().float().cpu())
        yield torch.cat(rows)


def memory_rows(bundle, gemma, vectors):
    config = json.loads((bundle / "config.json").read_text())
    weights = bundle / ("model.safetensors" if gemma else "memory.safetensors")
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    reader = ReferenceMemory(config["reader"] if gemma else config).float().eval()
    reader.load_state_dict(pack_attention_weights(load_file(weights)))
    outputs = []
    for x in vectors:
        inputs = Inputs(
            x[None, 1:], torch.zeros((1, len(x) - 1), dtype=torch.bool), x[:1]
        )
        outputs.append(reader.trace(inputs)["memory_tokens"][0])
    return digest, outputs


def decode(path, gemma, cases, memories, prompt, *, with_evidence=False):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    for case, memory in zip(cases, memories, strict=True):
        question = case["question"] + prompt["suffix"]
        if gemma:
            system = (
                prompt["system"] + "\nMemory" + tok.decode([258880]) * 16 + "Memory"
            )
            text = tok.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": question},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            if with_evidence and "evidence" in case:
                left, right = text.split("<|turn>user\n")
                source = case["evidence"]
                window = source["window_ids"]
                if tok.decode(window) != source["window_text"]:
                    raise ValueError("decoder changed the copied tokens")
                ids = torch.tensor(
                    [
                        [
                            *tok.encode(
                                left + "<|turn>user\nSource excerpt:\n",
                                add_special_tokens=False,
                            ),
                            *window,
                            *tok.encode("\n\n" + right, add_special_tokens=False),
                        ]
                    ],
                    device="cuda",
                )
            else:
                ids = tok(
                    text, return_tensors="pt", add_special_tokens=False
                ).input_ids.cuda()
            mask = ids == 258880
            assert mask.sum().item() == 16
            lm = model.model.language_model
            embeds = lm.embed_tokens(ids)
            embeds[mask] = memory.cuda().to(embeds.dtype)
            kwargs = {
                "inputs_embeds": embeds,
                "per_layer_inputs": lm.get_per_layer_inputs(ids.masked_fill(mask, 0)),
            }
            stop = {1, 50, 106}
        else:
            ids, embeds, _ = prepare_prompt(
                tok,
                model.get_input_embeddings(),
                memory,
                system_prompt=prompt["system"],
                question=question,
                device="cuda",
            )
            kwargs = {"inputs_embeds": embeds[None]}
            stop = {151643, 151645}
        generated = []
        for _ in range(prompt["max_new_tokens"]):
            out = model(**kwargs, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(token.item())
            if generated[-1] in stop:
                break
            kwargs = {"input_ids": token, "past_key_values": out.past_key_values}
        yield (
            tok.decode(generated, skip_special_tokens=True).strip(),
            ids.flatten().tolist(),
        )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("gemmarilla", "memorilla", "encoder", "models", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    prompt = json.loads((a.gemmarilla / "prompts.json").read_text())["triviaqa"]
    cases = list(examples())
    hashes = {}
    for name, bundle, encoder, decoder in [
        ("gemma", a.gemmarilla, a.encoder, "gemma-4-e4b-it"),
        ("qwen", a.memorilla, a.models / "qwen3-embedding-4b", "qwen3-8b"),
    ]:
        gemma = name == "gemma"
        vectors = list(encode(encoder, gemma, cases))
        hashes[name], memories = memory_rows(bundle, gemma, vectors)
        answers = decode(a.models / decoder, gemma, cases, memories, prompt)
        for case, rows, mem, (answer, ids) in zip(
            cases, vectors, memories, answers, strict=True
        ):
            print(name, case["title"], repr(answer), flush=True)
            case[name] = {
                "answer": answer,
                "prompt_ids": ids,
                "input": base64.b64encode(
                    rows.numpy().astype("<f4").tobytes()
                ).decode(),
                "norms": [round(v, 5) for v in mem.norm(dim=-1).tolist()],
                # Sample every 64th channel in all slots for a small browser parity check.
                "sample": base64.b64encode(
                    mem[:, ::64].numpy().astype("<f4").tobytes()
                ).decode(),
            }
    a.output.write_text(
        json.dumps({"weights": hashes, "cases": cases}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
