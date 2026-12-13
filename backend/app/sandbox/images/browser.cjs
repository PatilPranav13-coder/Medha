'use strict';
// Browser, application and observer all live in a disposable networkless
// container. There is no host browser, debugger port or caller-supplied script.
const { spawn } = require('node:child_process');
const { setTimeout: delay } = require('node:timers/promises');
const { randomUUID } = require('node:crypto');

const base = 'http://127.0.0.1:8080/';
async function get(route, mime) {
  const response = await fetch(base + route, {
    redirect: 'error', signal: AbortSignal.timeout(1200),
  });
  if (response.status !== 200 || response.headers.get('content-type')?.split(';')[0].trim().toLowerCase() !== mime) {
    throw Error('unexpected response');
  }
  let bytes = 0;
  const chunks = [];
  for await (const part of response.body) {
    bytes += part.length;
    if (bytes > 512000) throw Error('response too large');
    chunks.push(part);
  }
  return Buffer.concat(chunks).toString('utf8');
}

// Chrome's pipe transport frames messages with NUL. Only consume replies to
// our own commands. Never forward page text, exceptions or console output.
function protocol(browser) {
  let id = 0;
  let buffer = '';
  const requests = new Map();
  function stop() {
    for (const fail of requests.values()) fail(null);
    requests.clear();
  }
  browser.on('error', stop);
  browser.stdio[3].on('error', stop);
  browser.stdio[4].on('close', stop).on('error', stop);
  browser.stdio[4].setEncoding('utf8').on('data', chunk => {
    buffer += chunk;
    if (buffer.length > 1048576) {
      browser.kill('SIGKILL');
      return stop();
    }
    for (let i; (i = buffer.indexOf('\0')) >= 0;) {
      const line = buffer.slice(0, i);
      buffer = buffer.slice(i + 1);
      let reply;
      try { reply = JSON.parse(line); } catch { return stop(); }
      requests.get(reply.id)?.(reply.error ? null : reply.result);
    }
  });
  return (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const current = ++id;
    const deadline = setTimeout(() => finish(null), 3500);
    function finish(result) {
      clearTimeout(deadline);
      requests.delete(current);
      if (result) resolve(result);
      else reject(Error('browser command failed'));
    }
    requests.set(current, finish);
    browser.stdio[3].write(JSON.stringify({ id: current, method, params, sessionId }) + '\0');
  });
}

async function interaction(record) {
  record.browser_stage = 'launch';
  // Docker supplies isolation. Chrome cannot create a nested user namespace
  // under the mandatory seccomp, capability and no-new-privileges policy.
  const browser = spawn('/opt/medha/browser', [
    '--headless', '--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu',
    '--disable-gpu-shader-disk-cache', '--renderer-process-limit=2', '--no-zygote',
    '--disable-background-networking', '--disable-extensions', '--no-first-run',
    '--remote-debugging-pipe', '--user-data-dir=/tmp/chrome-' + randomUUID(),
    '--window-size=1280,800', 'about:blank',
  ], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'], cwd: '/tmp',
    env: { PATH: '/usr/bin:/bin', HOME: '/tmp', TMPDIR: '/tmp', LANG: 'C.UTF-8' } });
  // Keep only static observer state. Neither Chromium stderr nor a
  // candidate's DOM, errors or console messages belong in the receipt.
  browser.once('exit', (code, signal) => {
    if (!record.browser_version && signal) record.browser_signal = signal;
  });
  try {
    const send = protocol(browser);
    const version = await send('Browser.getVersion');
    record.browser_stage = 'target';
    const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
    const call = (name, params) => send(name, params, sessionId);
    record.browser_stage = 'navigation';
    await call('Page.enable');
    const { frameId, errorText } = await call('Page.navigate', { url: base });
    if (errorText) throw Error('navigation failed');
    let world;
    const evaluate = async expression => {
      const { result, exceptionDetails } = await call('Runtime.evaluate', {
        expression, contextId: world.executionContextId, returnByValue: true,
      });
      if (exceptionDetails) throw Error('page evaluation failed');
      return result.value;
    };
    // A page may override DOM methods or fake a click in its own JS world.
    // Inspect the rendered document from a separate world and send real input.
    const inspect = '(' + function () {
      if (document.readyState !== 'complete' || !document.title.trim()) return null;
      const button = document.querySelector('button[data-medha-action]');
      const result = document.querySelector('[data-medha-result]');
      if (!button || button.disabled || !result) return null;
      button.scrollIntoView({ block: 'center' });
      const rect = button.getBoundingClientRect();
      const x = rect.left + rect.width / 2, y = rect.top + rect.height / 2;
      if (!button.contains(document.elementFromPoint(x, y)) || !button.checkVisibility({ opacityProperty: true })) return null;
      const displayed = result.checkVisibility({ opacityProperty: true, visibilityProperty: true });
      return { x, y, text: displayed ? result.innerText.trim().slice(0, 4096) : '', url: location.href };
    }.toString() + ')()';
    record.browser_stage = 'controls';
    const start = Date.now();
    let before;
    while (Date.now() - start < 4000 && !before) {
      await delay(80);
      try {
        world = await call('Page.createIsolatedWorld', { frameId, worldName: 'observer' });
        before = await evaluate(inspect);
      } catch { /* The initial about:blank context can disappear on navigation. */ }
    }
    if (!before || before.url !== base) throw Error('interactive page unavailable');
    record.browser_stage = 'input';
    for (const type of ['mousePressed', 'mouseReleased']) {
      await call('Input.dispatchMouseEvent', {
        type, x: before.x, y: before.y, button: 'left', clickCount: 1,
      });
    }
    record.browser_stage = 'result';
    const clicked = Date.now();
    while (Date.now() - clicked < 3000) {
      await delay(60);
      const after = await evaluate(inspect);
      if (after?.url === base && after.text && after.text !== before.text) return version.product;
    }
    throw Error('no visible response');
  } finally {
    browser.kill('SIGKILL');
  }
}

module.exports = async function observe(record, flags) {
  const server = spawn(process.execPath, [...flags, '/workspace/dist/server.js'], {
    stdio: 'ignore', env: { NODE_ENV: 'test', TMPDIR: '/workspace', UV_THREADPOOL_SIZE: '1' },
  });
  try {
    const start = Date.now();
    while (Date.now() - start < 8000 && server.exitCode === null && !server.signalCode) {
      try {
        await get('', 'text/html');
        record.startup_ms = Date.now() - start;
        break;
      } catch { await delay(100); }
    }
    if (record.startup_ms === undefined) return;
    const data = JSON.parse(await get('api/health', 'application/json'));
    if (data?.ok !== true) return;
    record.api = true;
    const version = await interaction(record);
    if (server.exitCode === null && !server.signalCode) record.browser_version = version;
  } finally {
    server.kill('SIGKILL');
  }
};
