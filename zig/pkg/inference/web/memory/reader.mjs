// Copyright 2026 Antfly, Inc.
// SPDX-License-Identifier: Apache-2.0

export const profiles = {
  gemma: { name: 'Gemmarilla', decoder: 'Gemma 4 E4B', width: 768, output: 2560, file: 'model.safetensors', size: '74 MB' },
  qwen: { name: 'Memorilla', decoder: 'Qwen3-8B', width: 2560, output: 4096, file: 'memory.safetensors', size: '388 MB' },
};

export function floats(base64) {
  return new Float32Array(Uint8Array.from(atob(base64), c => c.charCodeAt(0)).buffer);
}

export function cosine(a, b) {
  if (!a.length || a.length !== b.length) throw new Error('Mismatched vector dimensions');
  let dot = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  const result = dot / Math.sqrt(aa * bb);
  if (!Number.isFinite(result)) throw new Error('Invalid vector');
  return result;
}

export function similarities(example, width) {
  const input = floats(example.input);
  if (input.length % width || input.length < 2 * width) throw new Error('Invalid input rows');
  const query = input.subarray(0, width);
  return Array.from({ length: input.length / width - 1 }, (_, i) =>
    cosine(query, input.subarray((i + 1) * width, (i + 2) * width)));
}

export function createReader(wasm, profile, bytes) {
  // wasm_alloc can grow memory, invalidating every earlier typed array.
  function alloc(size) {
    const ptr = wasm.wasm_alloc(size);
    if (!ptr) throw new Error('Insufficient WebAssembly memory');
    return ptr;
  }
  const weights = alloc(bytes.byteLength);
  try {
    new Uint8Array(wasm.memory.buffer, weights, bytes.byteLength).set(bytes);
    if (wasm.memory_reader_load(weights, bytes.byteLength) !== profile.width) {
      wasm.memory_reader_unload();
      throw new Error('Wrong reader or checksum. Select the original ' + profile.file);
    }
  } finally {
    wasm.wasm_dealloc(weights, bytes.byteLength);
  }
  return function read(input) {
    const length = profile.output * 16;
    const src = alloc(input.byteLength);
    try {
      const out = alloc(length * 4);
      try {
        new Float32Array(wasm.memory.buffer, src, input.length).set(input);
        const start = performance.now();
        const count = wasm.memory_reader_forward(src, input.length, out, length);
        const ms = performance.now() - start;
        if (count !== length) throw new Error('Reader rejected the input');
        return { rows: new Float32Array(wasm.memory.buffer, out, count).slice(), ms };
      } finally {
        wasm.wasm_dealloc(out, length * 4);
      }
    } finally {
      wasm.wasm_dealloc(src, input.byteLength);
    }
  };
}

export function compare(read, example) {
  const { rows, ms } = read(floats(example.input));
  const reference = floats(example.sample);
  const sample = rows.filter((_, i) => i % 64 === 0);
  const similarity = cosine(sample, reference);
  const norms = Array.from({ length: 16 }, (_, i) => {
    const slot = rows.subarray(i * rows.length / 16, (i + 1) * rows.length / 16);
    return Math.sqrt(slot.reduce((n, x) => n + x * x, 0));
  });
  const error = Math.max(...norms.map((n, i) => Math.abs(n / example.norms[i] - 1)));
  if (!(similarity > 0.9999 && error < 0.001)) throw new Error('Memory rows diverged from the reference');
  return { similarity, norms, ms };
}
