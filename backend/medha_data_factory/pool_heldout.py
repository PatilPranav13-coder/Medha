"""Sealed pilot tasks. Training generators receive neither answers nor task objects."""

import inspect
import random

from .pool_sources import digest


def generate_heldout(config: dict):
    families = config["families"]
    revision = digest(inspect.getsource(generate_heldout).encode())
    for index in range(config["candidates"]):
        family = families[index % len(families)]
        if family != "energy-balance":
            continue
        seed = config["seed"] * 100000 + index
        power, duration, unused = random.Random(seed).sample(range(2, 45), 3)
        yield dict(
            record_id=f"pool:{family}:{seed}",
            product="evaluation",
            family=family,
            split="test",
            domain="mechanics",
            language="en",
            source="medha-original",
            prompt=f"An ideal heater draws {power} W for {duration} s with zero heat loss. Give the deposited energy in joules.",
            answer=f"{power * duration} J",
            synthetic=True,
            seed=seed,
            parameters=dict(a=power, b=duration, c=unused),
            trace=[],
            trace_origin=None,
            generator="pool_heldout.generate_heldout/v1",
            template_sha256=revision,
        )
