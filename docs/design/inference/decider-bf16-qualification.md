# Decider v1.2 multimodal BF16 on one NVIDIA GB10

The shared BF16 path remains experimental. Use the [training and deployment
instructions](../../../zig/pkg/inference/scripts/glide/DECIDER.md#shared-bf16-multimodal-forward)
to opt in on both sides of the merge. The normal serving path remains faster.
The measurements below use the local v1.2 BF16 checkpoints on Linux aarch64
and the pinned Nix Zig toolchain in ReleaseFast mode.

## Scope of the follow-up

The starting point for comparisons is `7e659b732c`. The follow-up incorporates
the integration branch through `ffa3c41620`. Two CUDA architecture images
needed regeneration. The masked dense loss now lives with the other
cross-entropy entries in `zig/lib/tile`. Regenerating the whole program
preserves the loss entry and produces identical PTX for that family.

The CUDA context retains the delta module. Sibling projections share an
immutable BF16 input within their frame, including when an intervening
operation uses the BLAS scratch buffer. The generated 64-row delta step
provides two pointer batches for a single triangular solve. The first chunk
has zero incoming state and needs only the value solve. The last chunk
needs no state write. A separate pack entry name distinguishes the new
pointer layout from the old ABI.

## Warm serving latency

The two-page Flash request contains 286 tokens and two questions. Each
process ran it eight times, then processed an OCR request, a text request
and the original pair again. The median uses calls 2 through 8 in each
of two processes per mode. We ran the modes in the order shown and then
in reverse. The timing interval is the difference between the
`batch tensors` and `session run` timestamps in `ANTFLY_GLIDE_TRACE=1`
output from `train-glide --teacher`. It excludes image preparation and
model load. The model here is the base Flash checkpoint.

| Session | Median ms over 14 calls |
| --- | ---: |
| Previous shared BF16 | 127.71 |
| Updated shared BF16 | 121.70 |
| Default | 78.73 |

The updated BF16 session took 4.7% less time. The image and OCR
probabilities matched the previous BF16 output exactly. The intervening
text-only control differed by at most 1.21 × 10⁻⁸ with the same winner.
The repeated two-page scores were identical within each process.

The publisher used PyTorch 2.13.0+cu130, Transformers 5.22.1 and Triton 3.7.1.
The publisher's synchronized `Decider.decide` medians for the same input
were 113.98 ms for the exact reference, 118.11 ms packed and 78.50 ms with
layer compilation and a CUDA graph bucket of 286 tokens. These include
encoding and use seven calls after three warmups. The first answer's
probability was 0.920816 on the reference and 0.926487 on the packed
and graph paths. The native BF16 value was 0.920816. The timing boundaries
differ and the graph uses different arithmetic. These results leave the
Tier 1 speed target open even before including native preprocessing.

## Training and reload regression

We compared against the previously qualified training runs using
`qualify_decider.py compare`. The seven default-order jobs reproduced
all 32 step losses exactly and all 53 safetensors files byte for byte.
This preserves the [previous gradient comparison against publisher
autograd](../../../zig/pkg/inference/scripts/glide/cuda-gb10-decider-multimodal-bf16.json).
It does not add independent publisher gradient measurements. The largest
previous default-order relative L2 error was 3.79% against a 5% limit.

| Vision LoRA job | Updates | Previous peak GiB | Updated peak GiB |
| --- | ---: | ---: | ---: |
| Flash last QKV | 4 | 9.122 | 9.123 |
| Flash all 24 QKV | 2 | 10.512 | 10.522 |
| Flash mixed resolutions | 4 | 9.683 | 9.688 |
| Flash OCR | 12 | 10.980 | 11.162 |
| Flash split request | 2 | 9.124 | 9.125 |
| 27B all 27 QKV | 2 | 51.621 | 51.624 |
| 27B OCR | 6 | 53.273 | 53.205 |

These are peak bytes reported by the training window, divided by 2³⁰.
They exclude allocations outside that accounting. Flash OCR increased
by 0.182 GiB. Keep that extra headroom when sizing a training job.

We merged each of the seven rerun adapters and a prior Flash all-layer
adapter from the reverse-order diagnostic. We then used a fresh process
to score the two evaluation questions for each adapter. All eight had
zero decision flips, zero NLL difference and a maximum absolute option
probability difference of 2.78 × 10⁻¹⁷. These checks reuse fixtures.
The reverse-order diagnostic still lacks gradient qualification.

## Repeating the document experiment

Use the [field harness](../../../zig/pkg/inference/scripts/glide/qualify_decider_field.py)
with the pinned RVL-CDIP fixtures. From `zig/pkg/inference`, point
`DATA` and `OUT` at new directories and supply the checkpoint and binaries.

```sh
python3 scripts/glide/qualify_decider_field.py prepare documents "$DATA"
ANTFLY_TRAIN_WINDOW=1 python3 scripts/glide/qualify_decider_field.py run \
  "$DATA" "$FLASH" vision "$OUT" --epochs 1 --vision-bf16 \
  --trainer "$TRAINER" --merge "$MERGE"
```

The harness checks the three partitions for overlap. It uses 512 training
pages, 128 development pages and 512 test pages from 16 classes, one
decision per page. Each scan is padded to 256 × 320. Training uses rank 4,
alpha 4, the last visual MLP output projection, learning rate 0.0002, batch
size 16 and a 1 GiB activation cache budget. Both the original base and
a freshly merged model score the same test pages. The development scores
check agreement with training. These pages have also been used for earlier
experiments, so the result only describes this fixed split.

### Results for the fixed split

The [paired measurements](../../../zig/pkg/inference/scripts/glide/cuda-gb10-decider-field.json)
are under `documents-flash-bf16-vision-1-epoch`. The adapter improved
accuracy by **3.71 percentage points** on this split. It corrected 25
decisions and lost six. The two-sided exact McNemar p-value was 0.000878,
without adjustment for repeated experiments.

| Flash | Correct | Accuracy | NLL | Multiclass Brier | Top-1 ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 299/512 | 58.40% | 1.336 | 0.550 | 0.058 |
| Merged | 318/512 | 62.11% | 1.250 | 0.516 | 0.045 |

Email improved from 6 to 12 correct and memo from 21 to 25. Forms
declined from 27 to 24, letters from 24 to 23 and scientific publications
from 30 to 29. Each class had 32 examples. Earlier four-epoch scores used
different precision settings. This one-epoch result cannot isolate the
effect of precision or establish the best training duration.

The training window took 254.82 seconds and peaked at 10.32 GiB of
tracked memory. The previous and updated builds agreed on all 32 step
losses, all 35 captured tensor files and the 512 base outputs. Development
accuracy went from 84/128 to 85/128. The fresh merge preserved all 128
development decisions including eight with a margin at most 0.05. NLL
matched and maximum option probability drift was 4.45 × 10⁻¹⁶ or less.

## Regression checks

- Both the Tile and quantized kernel source checks passed. The CUDA
  standalone generator reproduced both changed program families. The
  architecture image contains SM75, SM80, SM89, SM90, SM100, SM110 and
  SM120 native code. A second SM89 build matched byte for byte.
- All 106 Tile tests and the native kernel ownership check passed.
  The direct CUDA comparison covered lengths 1, 64, 65, 128 and 131,
  guarded pointer tables, unused operands filled with NaNs and unchanged
  terminal state. The largest absolute difference from the tokenwise
  recurrence was 6.71 × 10⁻⁸.
- All 99 focused tests passed with `ANTFLY_REQUIRE_CUDA_TESTS=1`.
  The CPU-only GLiDE target passed 20 tests and skipped the external
  GLiDE prompt capture, which was unavailable. All 87 Python tests passed
  with the newly built merger.
- Each checkpoint passed all 17 tests in the separate Decider CUDA
  suite. The publisher text fixtures had three states, three questions
  and 679 tokens. In both the packed and three-chunk cases, there were
  zero decision flips. The largest absolute probability difference was
  0.006619 for Flash and 0.005856 for 27B. The forced split check compared
  every chunk with an independent request containing its own questions.
