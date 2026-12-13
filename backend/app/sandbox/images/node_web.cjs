'use strict';
// Trusted entry point. Only the observer writes to stdout. No generated
// lifecycle script runs and no candidate text goes into the evidence stream.
const fs = require('node:fs');
const { spawnSync } = require('node:child_process');
const { createHash } = require('node:crypto');
const { isDeepStrictEqual } = require('node:util');
const { run } = require('node:test');
const { emptyCounts, reduceEvent, summarize } = require('./checks.cjs');
const observe = require('./browser.cjs');

const flags = ['--permission', '--allow-fs-read=/workspace', '--allow-fs-write=/workspace',
  '--v8-pool-size=1', '--max-old-space-size=192'];
const record = { stage: process.argv[2], node: process.versions.node, typescript: require('typescript').version };

function compile() {
  // Make the archive, worker and operator toolchain agree before any code runs.
  for (const name of ['package.json', 'package-lock.json', 'tsconfig.json']) {
    const read = p => JSON.parse(fs.readFileSync(p + name, 'utf8'));
    if (!isDeepStrictEqual(read('/workspace/'), read('/opt/medha/'))) throw Error('manifest mismatch');
  }
  if (fs.existsSync('dist') || fs.existsSync('node_modules')) throw Error('reserved path');
  const started = Date.now();
  const build = spawnSync(process.execPath, [
    '--max-old-space-size=384', '/opt/medha/node_modules/typescript/bin/tsc',
    '-p', 'tsconfig.json', '--pretty', 'false', '--typeRoots', '/opt/medha/node_modules/@types',
  ], { env: { TMPDIR: '/workspace' }, timeout: 18000, killSignal: 'SIGKILL', maxBuffer: 65536, encoding: 'utf8' });
  record.compile_ms = Date.now() - started;
  record.compiler_exit = build.status;
  if (build.error || build.status !== 0) {
    const match = /^([A-Za-z0-9_./ -]+\.ts)\((\d+),(\d+)\): error (TS\d+):/m.exec(build.stdout || '');
    if (match) record.diagnostic = match.slice(1);
    throw Error('compiler failed');
  }
  const output = fs.readdirSync('dist', { recursive: true }).filter(f => f.endsWith('.js')).sort();
  if (!output.includes('server.js')) throw Error('entry point missing');
  const hash = createHash('sha256');
  for (const file of output) {
    const digest = createHash('sha256').update(fs.readFileSync('dist/' + file)).digest('hex');
    hash.update(JSON.stringify([file, digest]));
  }
  record.output_sha256 = hash.digest('hex');
  return output.filter(p => /^tests\/[^/]+\.test\.js$/.test(p)).map(p => '/workspace/dist/' + p);
}

async function main() {
  const files = compile();
  if (!files.length) throw Error('missing tests');
  if (record.stage === 'tests') {
    const state = { counts: emptyCounts(), summaries: 0, summary: null };
    const events = run({ files, concurrency: 1, isolation: 'process', watch: false,
      cwd: '/workspace', execArgv: flags, timeout: 12000,
      env: { NODE_ENV: 'test', TMPDIR: '/workspace', UV_THREADPOOL_SIZE: '1' } });
    for await (const event of events) reduceEvent(state, event);
    record.tests = summarize(state);
    if (record.tests.status !== 'pass' || record.tests.total !== record.tests.passed) throw Error('tests failed');
  } else if (record.stage === 'browser') {
    await observe(record, flags);
    if (!record.browser_version) throw Error('browser failed');
  } else {
    throw Error('invalid stage');
  }
}

main().catch(() => { process.exitCode = 1; }).finally(() => {
  fs.writeSync(1, JSON.stringify(record));
});
