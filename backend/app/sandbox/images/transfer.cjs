// Fixed tmpfs transfer helper; baked read-only into the Node sandbox image.
// Its output is untrusted and independently validated by the worker.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");
const root = "/workspace";
const maximumPayload = 64 * 1024 * 1024;

function parts(value) {
  if (typeof value !== "string" || !value || value.length > 1024) throw Error();
  const result = value.split("/");
  if (result.length > 16 || result.some((part) => ["", ".", ".."].includes(part) || !/^[A-Za-z0-9_.@ -]{1,120}$/.test(part))) throw Error();
  return result;
}

function checkedLimits(values) {
  const [bytes, files, each] = values;
  if (values.some((value) => !Number.isSafeInteger(value)) || bytes < 1 || bytes > 32 * 1024 * 1024 || files < 1 || files > 512 || each < 1 || each > Math.min(bytes, 8 * 1024 * 1024)) throw Error();
  return values;
}

async function quiesce() {
  for (let attempt = 0; attempt < 30; attempt += 1) {
    let remaining = 0;
    for (const name of fs.readdirSync("/proc")) {
      if (!/^\d+$/.test(name) || [1, process.pid].includes(Number(name))) continue;
      try {
        const value = fs.readFileSync(`/proc/${name}/stat`, "utf8");
        if (value.slice(value.lastIndexOf(") ") + 2, value.lastIndexOf(") ") + 3) === "Z") continue;
        process.kill(Number(name), "SIGKILL");
        remaining += 1;
      } catch (error) { if (!["ESRCH", "ENOENT"].includes(error.code)) throw error; }
    }
    if (!remaining) return;
    await delay(10);
  }
  throw Error();
}

async function write() {
  const chunks = [];
  let size = 0;
  for await (const chunk of process.stdin) {
    size += chunk.length;
    if (size > maximumPayload) throw Error();
    chunks.push(chunk);
  }
  const value = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  if (!value || typeof value !== "object" || Object.keys(value).sort().join(",") !== "files,limits" || !value.files || Array.isArray(value.files) || typeof value.files !== "object") throw Error();
  const [maximum, count, each] = checkedLimits([value.limits.bytes, value.limits.files, value.limits.file_bytes]);
  if (Object.keys(value.files).length > count) throw Error();
  let total = 0;
  for (const [name, encoded] of Object.entries(value.files)) {
    const elements = parts(name);
    if (typeof encoded !== "string" || encoded.length > each * 2 + 8 || !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(encoded)) throw Error();
    const data = Buffer.from(encoded, "base64");
    total += data.length;
    if (data.length > each || total > maximum) throw Error();
    let parent = root;
    for (const part of elements.slice(0, -1)) {
      parent = path.join(parent, part);
      try { fs.mkdirSync(parent, { mode: 0o700 }); } catch (error) { if (error.code !== "EEXIST") throw error; }
      const info = fs.lstatSync(parent);
      if (!info.isDirectory() || info.isSymbolicLink()) throw Error();
    }
    const descriptor = fs.openSync(path.join(parent, elements.at(-1)), fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_EXCL | fs.constants.O_NOFOLLOW, 0o600);
    try { fs.writeFileSync(descriptor, data); } finally { fs.closeSync(descriptor); }
  }
}

async function read() {
  const [maximum, count, each] = checkedLimits(process.argv.slice(3, 6).map(Number));
  await quiesce();
  const result = Object.create(null);
  let total = 0;
  let entries = 0;
  let files = 0;
  function walk(directory, prefix = "") {
    const iterator = fs.opendirSync(directory);
    try {
      let entry;
      while ((entry = iterator.readSync()) !== null) {
        entries += 1;
        if (entries > count * 17) throw Error();
        const relative = prefix ? `${prefix}/${entry.name}` : entry.name;
        parts(relative);
        const target = path.join(directory, entry.name);
        const info = fs.lstatSync(target);
        if (info.isDirectory() && !info.isSymbolicLink()) walk(target, relative);
        else {
          if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || info.size > each) throw Error();
          files += 1;
          if (files > count) throw Error();
          total += info.size;
          if (total > maximum) throw Error();
          if (relative.split("/").includes("__pycache__") || /\.py[co]$/.test(relative)) continue;
          const descriptor = fs.openSync(target, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW | fs.constants.O_NONBLOCK);
          try {
            const before = fs.fstatSync(descriptor);
            if (!before.isFile() || before.nlink !== 1 || before.size > each) throw Error();
            const data = Buffer.alloc(before.size);
            let offset = 0;
            while (offset < data.length) {
              const length = fs.readSync(descriptor, data, offset, data.length - offset, offset);
              if (!length) throw Error();
              offset += length;
            }
            const after = fs.fstatSync(descriptor);
            if (before.ino !== after.ino || before.size !== after.size || before.mtimeMs !== after.mtimeMs || after.nlink !== 1) throw Error();
            result[relative] = data.toString("base64");
          } finally { fs.closeSync(descriptor); }
        }
      }
    } finally { iterator.closeSync(); }
  }
  walk(root);
  process.stdout.write(JSON.stringify({ files: result }));
}

(async () => {
  const action = process.argv[2];
  if (action === "idle") {
    const lifetime = Number(process.argv[3]);
    if (!Number.isSafeInteger(lifetime) || lifetime < 1 || lifetime > 615) throw Error();
    // PID1 exits even if the worker that created this container has crashed.
    setTimeout(() => process.exit(0), lifetime * 1000);
    return;
  }
  if (action === "write") await write();
  else if (action === "read") await read();
  else throw Error();
})().catch(() => { process.exitCode = 79; });
