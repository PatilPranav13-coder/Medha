'use strict';
// Fixed image helper. Only node:test events supply counts; TAP-looking stdout
// is forwarded as diagnostics. File wrapper success is not a declared test.
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { run } = require('node:test');

function emptyCounts() {
  return { total: 0, passed: 0, failed: 0, errors: 0, skipped: 0,
    expected_failures: 0, unexpected_successes: 0, cancelled: 0, todo: 0 };
}
function status(counts) {
  if (counts.failed || counts.errors || counts.unexpected_successes || counts.cancelled) return 'fail';
  return counts.passed > 0 ? 'pass' : 'inconclusive';
}
function declared(data) {
  return data && data.details && data.details.type === 'test' && Number.isInteger(data.line) && data.line > 0
    && typeof data.file === 'string' && data.file.startsWith('/workspace/')
    // v24 file wrappers can also have line=1. entryFile is attached only to
    // events forwarded from the isolated child, where tests were declared.
    && typeof data.entryFile === 'string' && data.entryFile.startsWith('/workspace/');
}
function reduceEvent(state, event) {
  const data = event.data || {};
  if (event.type === 'test:pass' || event.type === 'test:fail') {
    if (declared(data)) {
      state.counts.total += 1;
      if (data.skip !== undefined && data.skip !== false) state.counts.skipped += 1;
      else if (data.todo !== undefined && data.todo !== false) state.counts.todo += 1;
      else if (event.type === 'test:fail') state.counts.failed += 1;
      else state.counts.passed += 1;
    } else if (event.type === 'test:fail') state.counts.errors += 1;
  } else if (event.type === 'test:summary' && data.file === undefined) {
    // Require the final cumulative summary, not any intermediate file summary.
    state.summaries += 1;
    state.summary = data;
  }
}
function summarize(state) {
  const counts = { ...state.counts };
  const summary = state.summary;
  const keys = ['cancelled', 'failed', 'passed', 'skipped', 'suites', 'tests', 'todo', 'topLevel'];
  if (state.summaries !== 1 || !summary || typeof summary.success !== 'boolean'
      || !summary.counts || keys.some(key => !Number.isInteger(summary.counts[key]) || summary.counts[key] < 0)) {
    counts.errors += 1;
  } else {
    counts.cancelled = summary.counts.cancelled;
    if (!summary.success && counts.failed === 0 && counts.errors === 0 && counts.cancelled === 0) counts.errors += 1;
  }
  return { ...counts, status: status(counts) };
}
function failureDiagnostic(data, maximum = 8192) {
  const name = typeof data.name === 'string' ? data.name.slice(0, 1000) : 'test';
  const error = data.details && data.details.error;
  const detail = error && typeof error.stack === 'string' ? error.stack
    : error && typeof error.message === 'string' ? error.message : 'Test failed.';
  return Buffer.from(`\n[node:test failure] ${name}\n${detail.slice(0, maximum)}\n`, 'utf8').subarray(0, maximum);
}
function workspacePath(relative) {
  if (typeof relative !== 'string' || !relative || relative.length > 1024 || /^[-/]/.test(relative)
      || /[\\:\x00-\x1f]/.test(relative) || relative.split('/').some(part => !part || part === '.' || part === '..')) {
    throw new Error('invalid_path');
  }
  const absolute = path.join('/workspace', relative);
  if (!absolute.startsWith('/workspace/')) throw new Error('invalid_path');
  return absolute;
}
function testFiles(command, files) {
  if (!Array.isArray(command) || command[0] !== 'node' || command[1] !== '--test') throw new Error('invalid_command');
  const selected = command.length > 2 ? command.slice(2) : files.filter(file => {
    const name = path.posix.basename(file);
    return /\.(?:cjs|mjs|js)$/.test(file) && (/^(?:test|test-.+|.+[._-]test)\.(?:cjs|mjs|js)$/.test(name)
      || file.split('/').slice(0, -1).includes('test'));
  });
  return selected.map(file => {
    if (!/\.(?:cjs|mjs|js)$/.test(file)) throw new Error('invalid_command');
    return workspacePath(file);
  });
}
function lintFiles(mode, files) {
  if (mode === 'tests') return { status: 'inconclusive', tool: 'not_requested', version: null, checked_files: 0, exit_code: null };
  const paths = files.filter(file => /\.(?:cjs|mjs|js)$/.test(file)).map(workspacePath);
  const result = { status: 'inconclusive', tool: 'node_check', version: process.versions.node,
    checked_files: paths.length, exit_code: paths.length ? 0 : null };
  for (const file of paths) {
    const checked = spawnSync(process.execPath, ['--jitless', '--v8-pool-size=1', '--check', file],
      { timeout: 10000, stdio: 'ignore', env: { PATH: '/usr/local/bin:/usr/bin:/bin', NODE_ENV: 'test' } });
    if (checked.error || checked.status === null) { result.exit_code = null; break; }
    if (checked.status !== 0) { result.exit_code = checked.status; result.status = 'fail'; break; }
  }
  return result; // Successful syntax checking is not a complete lint pass.
}
async function main(argv) {
  if (argv.length !== 3 || !['tests', 'review'].includes(argv[0])) return 79;
  const mode = argv[0];
  let files, selected;
  try {
    files = JSON.parse(argv[2]);
    if (!Array.isArray(files) || files.length > 128 || files.some(file => typeof file !== 'string')) return 79;
    files.forEach(workspacePath);
    selected = testFiles(JSON.parse(argv[1]), files);
  } catch { return 79; }
  const lint = lintFiles(mode, files);
  const state = { counts: emptyCounts(), summaries: 0, summary: null };
  let diagnosticBytes = 8192;
  let diagnosticCount = 0;
  try {
    if (selected.length > 0) {
      const stream = run({ files: selected, concurrency: 1, isolation: 'process', watch: false,
        cwd: '/workspace', execArgv: ['--jitless', '--v8-pool-size=1'],
        env: { PATH: '/usr/local/bin:/usr/bin:/bin', NODE_ENV: 'test', TMPDIR: '/workspace', UV_THREADPOOL_SIZE: '1' } });
      for await (const event of stream) {
        if (event.type === 'test:stdout' || event.type === 'test:stderr') {
          const message = event.data && event.data.message;
          if (typeof message === 'string') fs.writeSync(2, message);
        }
        if (event.type === 'test:fail' && diagnosticBytes > 0 && diagnosticCount < 4) {
          const diagnostic = failureDiagnostic(event.data || {}, diagnosticBytes);
          fs.writeSync(2, diagnostic);
          diagnosticBytes -= diagnostic.length;
          diagnosticCount += 1;
        }
        reduceEvent(state, event);
      }
    } else {
      state.summaries = 1;
      state.summary = { success: true, counts: { cancelled: 0, failed: 0, passed: 0, skipped: 0,
        suites: 0, tests: 0, todo: 0, topLevel: 0 } };
    }
  } catch { state.counts.errors += 1; }
  const tests = summarize(state);
  const record = { protocol: 'medha_checks_v1', mode, language: 'node', tests, lint,
    limitations: ['Candidate stdout and stderr are combined as untrusted diagnostic output.',
      'Node syntax checks do not implement full JavaScript linting.',
      'Structured test events do not prove resistance to hostile runtime tampering.'] };
  const payload = JSON.stringify(record);
  if (Buffer.byteLength(payload) > 16384) return 79;
  fs.writeSync(1, payload);
  return tests.status === 'fail' || lint.status === 'fail' ? 1 : 0;
}
module.exports = { emptyCounts, status, declared, reduceEvent, summarize, failureDiagnostic, workspacePath, testFiles };
if (require.main === module) main(process.argv.slice(2)).then(code => { process.exitCode = code; }, () => { process.exitCode = 79; });
