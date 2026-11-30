# Numerical experiment sandbox

Run a parameter sweep and test each computed result. The example applies Newton's cooling law with a constant ambient temperature and a positive cooling coefficient. The checks test bounds implied by those assumptions. Comparing the predictions with sensor readings requires additional measurements.

```sh
python -m research_lab research_lab/examples/cooling.json
```

At 0, 10 and 20 seconds the example predicts approximately 80.00, 42.07 and 28.12 °C. The command prints JSON containing the input parameters, formula values, left and right sides of every comparison, pass flags and aggregate counts. Exit code 0 means all checks passed, 1 means a check failed, and 2 means an invalid input or numerical error. Use `-` in place of the filename to read standard input.

## Experiment format

| Field | Meaning |
|---|---|
| `parameters` | Object mapping a variable to an array of numeric values. Every combination runs once. An empty object gives a single case. Include units in variable names and use consistent units. |
| `formulas` | Object mapping output names to expression strings. A formula can reference a parameter or any other formula. Cycles are rejected. |
| `checks` | Array of assertions with distinct printable names (up to 48 characters), `left` and `right` expression strings, and an `op` of `eq`, `lt`, `le`, `gt`, `ge` or `approx`. For `approx`, `atol` is an optional nonnegative absolute tolerance in the units of the comparison. It defaults to 1e-9. |

Variable names start with an ASCII letter and may contain ASCII letters, digits and underscores, up to 32 characters. Function names, constants and Python keywords are reserved. The language supports floating-point literals, variables, parentheses, unary signs and the operators `+`, `-`, `*`, `/` and `**`. Functions with one argument are `abs`, `sqrt`, `log` (natural log), `log10`, `exp`, `sin`, `cos` and `tan`. Functions with two arguments are `min`, `max` and `hypot`. Constants are `pi` and `e`. Angles use radians. Values and intermediate results must be finite binary64 numbers. Units and dimensional consistency are the experiment author's responsibility.

## Resource and execution limits

An experiment accepts up to 16 KiB of JSON, eight parameters, eight formulas, eight checks and 64 cases in total. Each expression allows 200 ASCII characters and 48 syntax nodes. A sweep allows at most 32,768 literal, variable, arithmetic and comparison steps across all cases. Division by zero, overflow or a domain error stops the run and reports the case number. Ordinary failed checks still return every result.

The interpreter validates expressions against an explicit list and executes scalar math on an internal stack. Its language has no shell, imports, objects, file access, network access, loops or arbitrary Python execution. Keep scientific code that requires other runtimes or libraries in a separately isolated environment.
