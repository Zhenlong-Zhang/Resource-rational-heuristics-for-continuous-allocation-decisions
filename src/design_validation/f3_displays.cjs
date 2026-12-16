/* Locally ordered F3 displays; shared/cross-slot event success is not certified. */
'use strict';
const fs = require('node:fs');
const E = require('../tutoring_analysis/native_engine.cjs');
if (process.versions.node !== '22.14.0') throw Error('Reference Node 22.14.0 required');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
if (![0, 1].includes(input.slot) || ![1, 2].includes(input.count) ||
    (input.count === 2 && (!Number.isInteger(input.first) || input.first < 1 || input.first > 100)))
  throw Error('Invalid side or report history');
const priors = input.logBits.map(row => row.map(hex => Buffer.from(hex, 'hex').readDoubleBE()));
if (priors.length !== 2 || priors.some(row => row.length !== 100 || row.some(x => !Number.isFinite(x))))
  throw Error('Two finite binary64 priors required');
const channel = E.likelihood(input.width);
const rows = [];
for (let report = 1; report <= 100; report++) {
  const history = input.count === 1 ? [report] : [input.first, report];
  let logs = priors[input.slot], display = null;
  try {
    for (const y of history) {
      logs = E.posterior(logs, y, channel);
      const sides = priors.slice(); sides[input.slot] = logs;
      for (const state of sides) {
        const moments = E.moments(state);
        E.r9CredibleRange(moments.probabilities);
        E.formatR9Number(moments.mean, 1);
      }
    }
    display = E.formatR9Number(E.moments(logs).mean, 1);
  } catch (_) { display = null; }
  rows.push({history, display});
}
process.stdout.write(JSON.stringify(rows) + '\n');
