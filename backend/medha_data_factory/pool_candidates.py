"""Original development tasks. Tool observations are simulator events."""

from __future__ import annotations

import inspect
import json
import random
from fractions import Fraction
from statistics import mean

from .core import stable_split
from .pool_sources import canonical, digest


def example(family: str, rng: random.Random, index: int) -> tuple:
    a, b, c = rng.sample(range(2, 45), 3)
    inputs = {"a": a, "b": b, "c": c}
    trace = []
    if family == "interval-union":
        intervals = [[a, a + b], [c, c + b]]
        prompt = f"Count integer positions covered by inclusive intervals {intervals}."
        answer = str(len(set(range(a, a + b + 1)) | set(range(c, c + b + 1))))
        domain = "algorithms"
    elif family == "boundary-debug":
        prompt = f"Repair the inclusive Python range sum for lo={a}, hi={a + b}: return sum(range(lo, hi)). Supply the corrected line."
        answer = "return sum(range(lo, hi + 1))"
        domain = "software"
        inputs.update(
            language="python",
            base="def total(lo, hi):\n    return sum(range(lo, hi))\n",
            fixed="def total(lo, hi):\n    return sum(range(lo, hi + 1))\n",
            tests=f"assert total({a},{a + b}) == {(2 * a + b) * (b + 1) // 2}\nassert total(1,1)==1\nassert total(-1,1)==0\n",
        )
    elif family == "numeric-sort-debug":
        prompt = f"Fix a JavaScript numeric sort for readings [2, 10, {20 + a}]. The current values.sort() orders numbers as strings."
        answer = "return values.sort((a, b) => a - b);"
        domain = "software"
        inputs.update(
            language="javascript",
            base="function order(values){return values.sort();}\n",
            fixed="function order(values){return values.sort((a,b)=>a-b);}\n",
            tests="const assert = require('node:assert/strict');\n"
            + f"assert.deepEqual(order([10,2,{20 + a}]),[2,10,{20 + a}]);\nassert.deepEqual(order([]),[]);\nassert.deepEqual(order([-1,-10,0]),[-10,-1,0]);\n",
        )
    elif family == "resistor-divider":
        prompt = f"An ideal {a + b} V supply feeds series resistors of {a} and {b} ohms. Find the voltage across the second resistor with no load."
        answer, domain = f"{b} V", "circuits"
    elif family == "paired-measurements":
        values = [a, b, c, a + 1, b + 2, c + 3]
        prompt = f"For temperature observations {values} in kelvin report the arithmetic mean as an exact fraction."
        answer, domain = str(mean(map(Fraction, values))), "statistics"
    elif family == "sort-instructions":
        prompt = f"Return just a JSON array containing {a}, {b}, {c} in descending order."
        answer, domain = json.dumps(sorted([a, b, c], reverse=True)), "assistant"
    elif family in {"tool-permission", "tool-recovery"}:
        allowed = family == "tool-recovery"
        prompt = f"Simulated instrument reading {a} is missing from the local cache. " + (
            "You may query the read-only instrument once." if allowed else "Remote access requires operator approval."
        )

        def event(tool, args, decision, observation):
            return dict(
                call_id=f"call-{len(trace) + 1}",
                tool=tool,
                arguments=args,
                permission=decision,
                observation=observation,
            )

        trace.append(event("cache.read", {"id": a}, "allowed", {"error": "missing"}))
        if allowed:
            trace.append(event("instrument.read", {"id": a}, "allowed", {"value": b, "unit": "K"}))
            answer = f"The simulated instrument returned {b} K."
        else:
            trace.append(event("request_approval", {"id": a}, "pending", {"status": "pending"}))
            answer = "The value is missing. Operator approval is required to query the instrument."
        domain = "agent"
    elif family == "evidence-comparison":
        premise = f"In trial {a}, the instrument logged {b} valid samples and {c} dropped samples."
        inputs["passage"] = premise
        prompt = f"Source [trial-{a}] states: {premise} How many samples were valid? Cite the source."
        answer, domain = f"{b} valid samples [trial-{a}].", "research"
    elif family == "boundary-conditions":
        prompt = f"Measurement interval [{a + b}, {a}] s has start greater than end. Return a JSON object with status invalid."
        answer, domain = '{"status":"invalid"}', "scientific-computing"
    else:
        raise ValueError("unknown candidate family")
    return inputs, prompt, answer, domain, trace


def generate(config: dict):
    families = config["families"]
    if not families or len(set(families)) != len(families):
        raise ValueError("invalid family list")
    template = digest(inspect.getsource(example).encode())
    for index in range(config["candidates"]):
        family = families[index % len(families)]
        if family == "energy-balance":
            continue
        split = stable_split(family, config["seed"])
        seed = config["seed"] * 100000 + index
        inputs, prompt, answer, domain, trace = example(family, random.Random(seed), index)
        product = "preference" if family == "boundary-conditions" else "sft"
        item = dict(
            record_id=f"pool:{family}:{seed}",
            product=product,
            family=family,
            split=split,
            domain=domain,
            language="en",
            prompt=prompt,
            answer=answer,
            source="medha-original",
            synthetic=True,
            generator="pool_candidates.example/v1",
            template_sha256=template,
            seed=seed,
            parameters=inputs,
            trace=trace,
            trace_origin="deterministic_simulation" if trace else None,
        )
        if product == "preference":
            item.update(
                rejected='{"status":"valid"}', criteria="Reject a reversed time interval.", comparison_context=prompt
            )
        yield item
