# Prepare a Memorilla reader for native inference

The [Memorilla service](../../../../../docs/design/inference/memorilla-serving.md)
loads released Qwen reader bundles from a local directory. The converter runs
once per checkpoint on CPU. The server loads SafeTensors and JSON directly.
For the Gemma model pair, use the [Gemmarilla runner](GEMMARILLA.md).

The source contract is Memorilla commit
`d8f18891a50bf33c18f04fe5167c22f51e58c9cd`, release revision
`f6b15af56aa687861c8d2d03b1cd8f7979881361`. All five released modules have
194,123,776 BF16 parameters. Conversion preserves every tensor bit, bias, and
normalization parameter, and splits packed attention projections into explicit
`q_proj`, `k_proj`, and `v_proj` tensors. Native serving needs SafeTensors and
JSON only.

Use Python with PyTorch 2.7.0, NumPy 2.2.6 and SafeTensors 0.5.3.
Run these commands from the repository root. Acquisition downloads a pinned
checkpoint. Export and verification work offline. Choose a fresh output
directory for each conversion.

```sh
python3 zig/pkg/inference/scripts/memorilla/exporter.py acquire \
  --output-root .benchmark-assets/memorilla/checkpoints --checkpoint stage3
python3 zig/pkg/inference/scripts/memorilla/exporter.py export \
  --checkpoint-dir .benchmark-assets/memorilla/checkpoints/stage3 \
  --output-dir .benchmark-assets/memorilla/bundles/stage3
python3 zig/pkg/inference/scripts/memorilla/exporter.py verify \
  --bundle .benchmark-assets/memorilla/bundles/stage3
```

Use `--checkpoint all` to acquire all five releases. Export each to its own
directory. The manifest records source and output hashes, architecture, tensor
inventory, base-model revisions, embedding/prompt policies, and implementation
provenance.

Set the serving profile's `memory_module_path` to the resulting bundle directory.
The [native model lock](../../src/models/memorilla_v1_base_models.json) pins the
matching encoder and decoder. Copy heads and span adapters require separately
prepared bundles.
