/* Construct changed-prior inputs with the public native prior and renderer. */
'use strict';
const fs = require('fs');
const E = require('../tutoring_analysis/native_engine.cjs');
if (process.versions.node !== '22.14.0') throw Error('Reference Node 22.14.0 required');
const request = JSON.parse(fs.readFileSync(0, 'utf8'));
const data = request.map(x => ({id: x.id, logs: x.centres.map((c,i) => E.prior(c, x.spreads[i]))}));
process.stdout.write(JSON.stringify(data) + '\n');
