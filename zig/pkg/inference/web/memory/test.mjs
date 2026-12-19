// Copyright 2026 Antfly, Inc.
// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { compare, createReader, floats, profiles, similarities } from './reader.mjs';

const [binary, gemma, qwen] = process.argv.slice(2);
const { cases, weights } = JSON.parse(await readFile(new URL('./examples.json', import.meta.url)));
assert.equal(cases.length, 6);
for (const file of ['evidence.json', 'dual.json']) {
  const copy = JSON.parse(await readFile(new URL('./' + file, import.meta.url)));
  assert.equal(copy.reader_sha256, weights.gemma);
  assert.equal(copy.cases.length, cases.length);
  for (const [i, { title, evidence: e, gated, always }] of copy.cases.entries()) {
    assert.equal(title, cases[i].title);
    assert.equal(e.open, e.margin >= e.threshold);
    assert.ok(e.window_ids.length > 0 && e.window_ids.length <= 32);
    assert.ok(cases[i].documents[e.document].includes(e.window_text));
    assert.ok(e.window_text.includes(e.span_text));
    assert.equal(gated, e.open ? always : cases[i].gemma.answer);
    if (i === 2 || i === 3) {
      assert.equal(e.open, file === 'dual.json');
      assert.equal(always, cases[i].expected);
    }
  }
}
const verifier = JSON.parse(await readFile(new URL('./verification.json', import.meta.url)));
assert.equal(verifier.cases.length, 7);
assert.ok(verifier.thresholds.strict > verifier.thresholds.entity);
for (const row of verifier.cases) {
  for (const [profile, { answer, reason }] of Object.entries(row.profiles)) {
    const above = row.scores.filter(p => p.score >= verifier.thresholds[profile]);
    assert.equal(answer !== null, reason === 'supported');
    if (answer) assert.ok(row.documents[above[0].doc].includes(answer));
    if (reason === 'conflict') assert.equal(above.length, 2);
    if (reason === 'insufficient') assert.equal(above.length, 0);
  }
}
assert.deepEqual(verifier.cases.map(r => r.profiles.strict.reason), [
  'supported', 'supported', 'insufficient', 'insufficient', 'conflict', 'multiple_sentences', 'supported',
]);
assert.equal(verifier.cases[0].profiles.strict.answer, verifier.cases[0].answer);
assert.notEqual(verifier.cases[0].raw, verifier.cases[0].answer);
assert.notEqual(verifier.cases.at(-1).profiles.strict.answer, verifier.cases.at(-1).answer);
for (const [key, path] of Object.entries({ gemma, qwen })) {
  const profile = profiles[key];
  const { instance: { exports: wasm } } = await WebAssembly.instantiate(await readFile(binary));
  assert.throws(() => createReader(wasm, profile, new Uint8Array(64)), /checksum/);
  for (const item of cases) {
    const scores = similarities(item[key], profile.width);
    assert.equal(scores.length, item.documents.length);
    if (scores.length === 2) assert.ok(scores[1] > scores[0]);
    assert.equal(floats(item[key].input).length, profile.width * (1 + item.documents.length));
    assert.equal(floats(item[key].sample).length, 16 * profile.output / 64);
    assert.equal(item[key].norms.length, 16);
  }
  if (!path) {
    console.log(key, 'fixture checks only, no reader supplied');
    continue;
  }
  const read = createReader(wasm, profile, await readFile(path));
  assert.throws(() => read(new Float32Array(profile.width)), /rejected/);
  const bad = floats(cases[0][key].input);
  bad[0] = NaN;
  assert.throws(() => read(bad), /rejected/);
  for (const item of cases) {
    const { similarity, ms } = compare(read, item[key]);
    console.log(key, item.title, similarity, ms.toFixed(0) + ' ms');
  }
  wasm.memory_reader_unload();
  assert.throws(() => read(floats(cases[0][key].input)), /rejected/);
}
