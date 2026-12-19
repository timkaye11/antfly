// Copyright 2026 Antfly, Inc.
// SPDX-License-Identifier: Apache-2.0
import { profiles, similarities } from './reader.mjs';

const $ = selector => document.querySelector(selector);
const choices = [...document.querySelectorAll('nav button')];
let index = 0;

function graph(panel, norms, text) {
  panel.querySelector('.bars').replaceChildren(...norms.map((n, i) => {
    const bar = document.createElement('i');
    bar.style.height = (100 * n / Math.max(...norms)) + '%';
    bar.title = 'Slot ' + (i + 1) + ' · ' + n.toFixed(2);
    return bar;
  }));
  panel.querySelector('.readout').textContent = text;
}

function card(key, cases) {
  const profile = profiles[key];
  const panel = $('template').content.firstElementChild.cloneNode(true);
  $('.grid').append(panel);
  const input = panel.querySelector('input');
  const run = panel.querySelector('.run');
  const clear = panel.querySelector('.clear');
  const readout = panel.querySelector('.readout');
  const label = panel.querySelector('label');
  label.textContent = profile.file + ' · ' + profile.size;
  label.htmlFor = input.id = key;
  panel.querySelector('b').textContent = profile.name;
  panel.querySelector('small').textContent = profile.decoder;
  let worker, busy = false;
  function reset() {
    worker?.terminate();
    worker = undefined;
    clear.hidden = true;
    busy = false;
    run.disabled = !input.files.length;
  }
  function draw() {
    const current = cases[index];
    const example = current[key];
    panel.querySelector('.scores').replaceChildren(...similarities(example, profile.width).map((value, i) => {
      const score = document.createElement('span');
      score.textContent = 'Doc ' + (i + 1) + ' · ' + value.toFixed(3);
      return score;
    }));
    panel.querySelector('.answer').textContent = example.answer;
    const match = panel.querySelector('.match');
    const correct = example.answer === current.expected;
    match.classList.toggle('correct', correct);
    match.textContent = correct ? 'Matches the source' : 'Source says ' + current.expected;
    graph(panel, example.norms, busy ? 'Reader running…' : 'Recorded · 16 × ' + profile.output);
  }
  input.onchange = () => { reset(); draw(); };
  clear.onclick = () => { input.value = ''; reset(); draw(); };
  function fail(message) {
    reset();
    readout.textContent = message;
  }
  function submit() {
    readout.textContent = 'Running the reader…';
    worker.postMessage({ index, example: cases[index][key] });
  }
  run.onclick = () => {
    const file = input.files[0];
    if (!file || busy) return;
    if (file.size > 400 * 1024 * 1024) return fail('Choose the reader weights only.');
    run.disabled = busy = true;
    if (worker) return submit();
    readout.textContent = 'Loading WebAssembly and checking weights…';
    clear.hidden = false;
    worker = new Worker('./worker.mjs', { type: 'module' });
    worker.onerror = () => fail('Could not run the worker. Check available memory and browser support.');
    worker.onmessage = ({ data }) => {
      if (data.error) return fail(data.error);
      if (data.ready) return submit();
      run.disabled = busy = false;
      if (data.index !== index) return draw();
      const { norms, ms, similarity } = data.result;
      graph(panel, norms, 'Live · ' + ms.toFixed(0) + ' ms · sampled cosine ' + similarity.toFixed(6));
    };
    worker.postMessage({ file, key });
  };
  return draw;
}

function showVerifier({ cases, thresholds }) {
  const labels = ['Wrong entity', 'Wrong event', 'Absent entity', 'Split evidence',
    'Conflict', 'Joined records', 'Missed conflict'];
  const reasons = {
    supported: 'One answer cleared the cutoff.',
    insufficient: 'Neither passage supplied enough support.',
    conflict: 'Two answers cleared the cutoff and disagree.',
    multiple_sentences: 'The proposed span crosses a sentence boundary.',
    fragment: 'The span is part of a larger value.',
  };
  let selected = 0;
  let profile = 'strict';
  const buttons = labels.map((label, i) => {
    const button = document.createElement('button');
    button.textContent = label;
    button.onclick = () => { selected = i; draw(); };
    return button;
  });
  $('#probes').replaceChildren(...buttons);
  for (const key of Object.keys(thresholds)) {
    $('#' + key).onclick = () => { profile = key; draw(); };
  }
  function draw() {
    const row = cases[selected];
    const { answer, reason } = row.profiles[profile];
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', i === selected));
    for (const key of Object.keys(thresholds)) {
      $('#' + key).setAttribute('aria-pressed', key === profile);
    }
    $('#probe-query').textContent = row.question;
    $('#probe-docs').replaceChildren(...row.documents.map((text, i) => {
      const p = document.createElement('p');
      p.textContent = 'Doc ' + (i + 1) + ' · ' + text;
      return p;
    }));
    $('#probe-scores').textContent = ['Cutoff ' + thresholds[profile].toFixed(2),
      ...row.scores.map(p => 'Doc ' + (p.doc + 1) + ' score ' + p.score.toFixed(2))].join(' · ');
    $('#raw-span').textContent = row.raw ?? 'UNKNOWN';
    $('#verified-answer').textContent = answer ?? 'UNKNOWN';
    $('#expected-answer').textContent = row.answer ?? 'UNKNOWN';
    const correct = answer === row.answer;
    $('#probe-note').className = correct ? 'match correct' : 'match';
    $('#probe-note').textContent = (correct ? 'Correct. ' : 'Incorrect. ') + reasons[reason];
  }
  draw();
}

try {
  const { cases } = await (await fetch('./examples.json')).json();
  const [original, dual] = await Promise.all(['evidence', 'dual'].map(async name =>
    (await (await fetch('./' + name + '.json')).json()).cases));
  let records = original;
  const override = $('#override');
  function drawEvidence() {
    $('#original').setAttribute('aria-pressed', records === original);
    $('#dual').setAttribute('aria-pressed', records === dual);
    $('#head-info').textContent = records === dual
      ? 'Uses layer 16 and the final encoder layer. Trained on 24,000 examples including competing facts.'
      : 'Uses the final projected token embeddings. Trained on 13,000 examples.';
    const { evidence, gated, always } = records[index];
    $('#margin').textContent = 'Margin ' + evidence.margin.toFixed(2) +
      ' · Threshold ' + evidence.threshold.toFixed(2);
    const forced = override.getAttribute('aria-pressed') === 'true';
    $('#candidate').textContent = 'Doc ' + (evidence.document + 1) + ' · Selected span';
    const mark = document.createElement('mark');
    mark.textContent = evidence.span_text;
    const pos = evidence.window_text.indexOf(evidence.span_text);
    $('#excerpt').replaceChildren(evidence.window_text.slice(0, pos), mark,
      evidence.window_text.slice(pos + evidence.span_text.length));
    const decision = evidence.open ? 'Gate accepted' : 'Gate declined';
    $('#decision').textContent = decision + ' · ' +
      (forced || evidence.open ? 'Excerpt included' : 'Memory only');
    $('#hybrid').textContent = forced ? always : gated;
  }
  for (const [id, data] of [['#original', original], ['#dual', dual]]) {
    $(id).onclick = () => {
      records = data;
      override.setAttribute('aria-pressed', 'false');
      drawEvidence();
    };
  }
  override.onclick = () => {
    override.setAttribute('aria-pressed', override.getAttribute('aria-pressed') !== 'true');
    drawEvidence();
  };
  const cards = Object.keys(profiles).map(key => card(key, cases));
  function show(i) {
    index = i;
    const pair = Math.floor(index / 2);
    const current = cases[index];
    choices.forEach((button, j) => button.setAttribute('aria-pressed', j === pair));
    $('header span').textContent = '0' + (i + 1) + ' / 06';
    $('#question').textContent = current.question;
    $('#docs').replaceChildren(...current.documents.map((doc, i) => {
      const p = document.createElement('p');
      const label = document.createElement('small');
      label.textContent = 'Doc ' + (i + 1) + '  ';
      p.append(label);
      doc.split(current.expected).forEach((part, j) => {
        if (j) {
          const mark = document.createElement('mark');
          mark.textContent = current.expected;
          p.append(mark);
        }
        p.append(part);
      });
      return p;
    }));
    $('#swap').textContent = 'Swap to ' + cases[index ^ 1].expected + ' ↔';
    $('#insight').textContent = [
      'Both answers follow the city. Try adding a second event in the next example.',
      'Both encoders rank the retreat above the budget meeting. Gemma still answers Rome. Swap the retreat city and see which answer changes.',
      'Neither reader preserves the exact population in this pair. Check the source before quoting a number.',
    ][pair];
    cards.forEach(draw => draw());
    drawEvidence();
  }
  choices.forEach((button, i) => button.onclick = () => show(i * 2));
  $('#swap').onclick = () => show(index ^ 1);
  show(0);
  $('#experiment').hidden = false;
  $('#status').textContent = '';
  showVerifier(await (await fetch('./verification.json')).json());
  if (location.hash === '#verification') $('#verification').scrollIntoView();
} catch (error) {
  $('#status').textContent = 'Could not load example data. Serve this page over HTTP. ' + error.message;
}
