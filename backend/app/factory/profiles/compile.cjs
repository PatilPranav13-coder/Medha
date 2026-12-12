// Runs in the offline compiler container with only client.ts as input.
// Never load project configs, plugins, ambient packages or user-chosen paths.
"use strict";
const ts = require("/opt/medha/typescript/lib/typescript.js");
const options = {
  target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022, strict: true,
  skipLibCheck: true, noEmitOnError: true, types: [], noResolve: true,
  lib: ["lib.es2022.d.ts", "lib.dom.d.ts", "lib.dom.iterable.d.ts"]
};
const program = ts.createProgram(["client.ts"], options);
const errors = ts.getPreEmitDiagnostics(program);
const file = program.getSourceFile("client.ts");
const unsupported = file.imports.length || file.referencedFiles.length || file.typeReferenceDirectives.length;
const report = errors.slice(0, 8).map(diagnostic => {
  const loc = diagnostic.file === file && diagnostic.start !== undefined
    ? file.getLineAndCharacterOfPosition(diagnostic.start) : null;
  return {code: diagnostic.code, line: loc ? loc.line + 1 : 0, column: loc ? loc.character + 1 : 0};
});
if (errors.length || unsupported || program.emit().emitSkipped) process.exitCode = 1;
process.stdout.write(JSON.stringify({version: ts.version, diagnostics: report, unsupported: Boolean(unsupported)}));
