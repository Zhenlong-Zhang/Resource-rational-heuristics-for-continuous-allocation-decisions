/* Independent wrapper for local ordered displays; native engine is shared. */
'use strict';
const fs = require('node:fs');
const E = require('../tutoring_analysis/native_engine.cjs');
if (process.versions.node !== '22.14.0') throw Error('Reference Node 22.14.0 required');
const request = JSON.parse(fs.readFileSync(0, 'utf8'));
if (![0, 1].includes(request.slot) || ![1, 2].includes(request.count)) throw Error('Invalid side');
const original = request.logBits.map(row => row.map(hex => Buffer.from(hex, 'hex').readDoubleBE()));
if (original.length !== 2 || original.some(row => row.length !== 100 || row.some(x => !Number.isFinite(x))))
  throw Error('Invalid priors');
const channel = E.likelihood(request.width), result = [];
for (let y = 1; y <= 100; y++) {
  const reports = request.count === 1 ? [y] : [request.first, y];
  let state = original[request.slot], rendered = null;
  try {
    for (const report of reports) {
      if (!Number.isInteger(report) || report < 1 || report > 100) throw Error('Invalid report');
      state = E.posterior(state, report, channel);
      for (const side of [0, 1]) {
        const moments = E.moments(side === request.slot ? state : original[side]);
        E.formatR9Number(moments.mean, 1);
        E.r9CredibleRange(moments.probabilities);
      }
    }
    rendered = E.formatR9Number(E.moments(state).mean, 1);
  } catch (_) { rendered = null; }
  result.push({history: reports, display: rendered});
}
process.stdout.write(JSON.stringify(result) + '\n');
