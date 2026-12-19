// Copyright 2026 Antfly, Inc.
// SPDX-License-Identifier: Apache-2.0
import { profiles, createReader, compare } from './reader.mjs';

let read;
self.onmessage = async ({ data }) => {
  try {
    if (data.file) {
      const response = await fetch('./antfly-inference-wasm32.wasm');
      if (!response.ok) throw new Error('Build inference-wasm and serve the comparison directory first.');
      const { instance } = await WebAssembly.instantiateStreaming(response);
      const bytes = new Uint8Array(await data.file.arrayBuffer());
      read = createReader(instance.exports, profiles[data.key], bytes);
      self.postMessage({ ready: true });
    } else {
      self.postMessage({ result: compare(read, data.example), index: data.index });
    }
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
