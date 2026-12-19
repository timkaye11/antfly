# Compare Gemmarilla and Memorilla in a browser

From the repository root, run the local web server with Node 22 or later.

```sh
HOST=127.0.0.1 PORT=8794 node zig/pkg/inference/web/dev-server.mjs
```

Open [the comparison page](http://127.0.0.1:8794/memory/). Choose a pair, then use **Swap** to change one fact. The page computes question-to-document cosine similarity from saved vectors in the browser. It shows six pairs of recorded answers from the frozen decoders. This part works without WebAssembly, a GPU, or weights.

## Compare exact source tokens

The Gemmarilla panel below the two readers shows a recorded [span head experiment](../../scripts/memorilla/GEMMARILLA.md#optional-exact-token-memory). Choose **A distraction**. The original head finds the correct city but declines to include the passage. Choose **Dual-layer head**, then swap Berlin and Lisbon. The new head accepts both passages. **Always include excerpt** overrides the threshold. Changing heads clears the override.

The highlight marks the proposed span inside the literal excerpt. Each head uses its own calibration. All six excerpt token sequences were identical across heads, so both fixtures reuse the same recorded generations for identical prompts. The head architecture and training data changed together. Only the pooled readers run in WebAssembly.

### Wrong entities and missing evidence

In the [verification panel](http://127.0.0.1:8794/memory/#verification), compare the raw span with an answer extracted from either passage. Try **Split evidence** with both settings, then **Missed conflict**. A lower threshold can admit a wrong answer or reveal a competing one. These are seven selected, recorded synthetic examples from the [verifier experiment](../../scripts/memorilla/GEMMARILLA.md#evidence-verification).

## Run the learned readers

Build the standalone Antfly browser module with Zig 0.17.0. The page uses wasm32 SIMD with WebGPU disabled. You can leave the server running while you build.

```sh
(cd zig && ZIG_GLOBAL_CACHE_DIR="$PWD/.zig-cache/global" zig build inference-wasm -Dwebgpu=false)
```

Select either or both files from your local disk, then click **Run reader in browser** in each column.

- Gemmarilla uses the 74 MB general `model.safetensors` from [antflydb/Gemmarilla-E4B](https://huggingface.co/antflydb/Gemmarilla-E4B). Access is currently private.
- Memorilla uses the 388 MB `memory.safetensors` from the [Stage 3 conversion](../../scripts/memorilla/README.md#export-released-modules). Use the split-QKV export, keeping the upstream BF16 weights. The original PyTorch pickle cannot be loaded directly.

The worker verifies the file against the pinned release hashes and runs the same two-block reader as the native runner. Only the selected example's precomputed question and document vectors go into the reader. It produces all 16 memory rows. The worker checks each row's norm and compares every 64th output channel with the saved PyTorch reference. The timer covers the reader forward pass and output copy. Norms are magnitudes, not probabilities. CPU speed, compiler and browser memory limits matter, particularly for Qwen, which widens the weights to FP32. Use one reader at a time on smaller machines.

Files stay on the device. The server serves the web directory and the built WASM module. Keep model files outside the web directory. To host the demo as static content, copy `index.html`, `style.css`, `page.mjs`, `worker.mjs`, `reader.mjs`, `examples.json`, `evidence.json`, `dual.json`, `verification.json` and the built `zig/zig-out/bin/antfly-inference-wasm32.wasm` together. Use the `application/wasm` MIME type. The static package contains no weights. The page does not generate fresh text. See the [native runner](../../scripts/memorilla/GEMMARILLA.md) to ask your own question.

## Reproduce the examples

The questions and passages are synthetic. Each system uses its own encoder, normalized FP16-rounded inputs, an FP32 reader and a BF16 greedy decoder with the TriviaQA instructions. Qwen uses its no-thinking chat template. Gemma uses the general reader throughout. These examples are independent of the selection and test sets.

The browser test runs in Node. Omit both weight paths to check the fixture structure and rejection of invalid weights only.

```sh
node zig/pkg/inference/web/memory/test.mjs \
  zig/zig-out/bin/antfly-inference-wasm32.wasm \
  "$GEMMARILLA/model.safetensors" "$MEMORILLA/memory.safetensors"
```

To regenerate the recorded comparisons, use the Python environment from the Gemmarilla model card with a BF16 CUDA GPU. Set `GEMMARILLA` and `MEMORILLA` to the directories above, `ENCODER` to the local EmbeddingGemma 2 directory and `MODELS` to a directory containing `gemma-4-e4b-it`, `qwen3-embedding-4b` and `qwen3-8b`. Use the revisions in the Gemmarilla config and Memorilla base-model lock. No remote downloads are necessary.

```sh
HF_HUB_OFFLINE=1 python zig/pkg/inference/scripts/memorilla/browser_examples.py \
  --gemmarilla "$GEMMARILLA" --memorilla "$MEMORILLA" \
  --encoder "$ENCODER" --models "$MODELS" \
  --output zig/pkg/inference/web/memory/examples.json
```

Review the answers and page commentary together if you regenerate the file. Each input is base64 little-endian FP32, with the query followed by the documents in displayed order. Each sample is a row-major slice of the memory matrix. The prompt IDs allow the native decoder to replay the same input.
