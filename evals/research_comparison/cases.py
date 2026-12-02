"""Generate private instances of original research tasks from disclosed task families."""
from __future__ import annotations

import argparse
import json
import random
import secrets
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Problem:
    family: str
    category: str
    question: str
    exhibits: tuple[str, str]
    criteria: tuple[str, ...]
    solution: str
    # Each result is independently recomputable from the supplied exhibits.
    result: tuple[float, str, float] | None = None

    def row(self, case_id: str) -> dict:
        numbers = []
        prompt = self.question + " Cite the exhibits as [E1] and [E2] where used."
        if self.result is not None:
            value, unit, atol = self.result
            prompt += f" End with one line in the form RESULT: <number> {unit}."
            numbers.append({"value": value, "unit": unit, "atol": atol})
        return {
            "id": case_id, "family": self.family, "category": self.category, "prompt": prompt,
            "evidence": [{"id": f"E{i}", "text": "Synthetic study exhibit. " + source}
                         for i, source in enumerate(self.exhibits, 1)],
            "rubric": list(self.criteria), "reference_answer": self.solution,
            "checks": {"numbers": numbers, "citations": ["E1", "E2"]},
        }


def _precision(r: random.Random) -> Problem:
    a = r.randint(60, 130)
    b = a + r.choice([-1, 1]) * r.randint(2, 12)
    sigma = r.randint(1, 4)
    answer = (4 * a + b) / 5
    return Problem("inverse-variance-clearance", "quantitative reasoning",
                   "Estimate the common clearance under the stated noise model. Discuss one condition that would invalidate pooling.",
                   (f"Independent labs measured a spacer as {a} µm (standard error {sigma} µm) and {b} µm "
                    f"(standard error {2*sigma} µm). Both measured the same stable spacer.",
                    "The analysis plan assumes unbiased, independent measurements and weights each estimate by the inverse variance."),
                   ("Use inverse variance and a 4:1 weight ratio.", "Give the pooled estimate with units.",
                    "Explain how shared calibration bias or genuine drift would affect interpretation."),
                   f"Weights are proportional to 4 and 1. The pooled value is (4×{a}+{b})/5={answer:g} µm. "
                   "A common offset or a changing spacer undermines the common unbiased target.", (answer, "µm", 0.01))


def _crossing(r: random.Random) -> Problem:
    t = r.randint(15, 150)
    gap = r.randint(3, 19)
    threshold = r.randint(25, 45)
    return Problem("interval-censored-transition", "uncertainty and abstention",
                   "Report the defensible time interval for the first threshold crossing. Can the log identify its exact time?",
                   (f"Logger: at {t} s the sample was {threshold-2} °C; at {t+gap} s it was {threshold+1} °C. "
                    f"The threshold is {threshold} °C. Times are exact and no intermediate sample exists.",
                    "Prior records were all below threshold. Temperature increased continuously and strictly over this interval, "
                    "but no linear warming model was established."),
                   ("Give both endpoints and their units.", "Use continuity, monotonicity and prior results.",
                    "Reject an exact interpolated time without a rate model."),
                   f"The first crossing lies strictly between {t} and {t+gap} s. Neither sample equals the threshold. "
                   "A unique crossing exists but the rate history is unknown.")


def _factorial(r: random.Random) -> Problem:
    base, a, b = r.randint(30, 70), r.randint(2, 10), r.randint(2, 10)
    effect = r.choice([-1, 1]) * r.randint(2, 8)
    return Problem("factorial-difference-in-differences", "quantitative reasoning",
                   "Estimate the additive-scale interaction in yield, using the contrast defined by the protocol. What does its sign mean?",
                   (f"Mean yield by settings (A,B): (off,off) {base}, (on,off) {base+a}, (off,on) {base+b}, "
                    f"(on,on) {base+a+b+effect}, all in grams.",
                    "All four arms were randomized. Define interaction as the effect of switching A on with B on minus its effect with B off. "
                    "Only arm means were retained."),
                   ("Calculate the two conditional A effects.", "Use the stated order of subtraction.",
                    "Interpret the signed interaction; arm means alone do not give its uncertainty."),
                   f"The A effects are {a+effect} g at B on and {a} g at B off. Their difference is {effect} g. "
                   "A positive difference indicates a larger A effect with B on; a negative difference indicates a smaller one.",
                   (effect, "g", 0.001))


def _quantile(r: random.Random) -> Problem:
    n = r.choice([7, 9, 11, 13, 15])
    seq = sorted(r.sample(range(8, 95), n))
    upper = r.randint(110, 170)
    # At an odd sample size a largest-value replacement above the rest preserves the median.
    return Problem("median-audit-replacement", "reproducible analysis",
                   "Reconstruct the median after the correction. Provide an algorithm that also works if a future correction changes the ordering.",
                   (f"Stable-state latencies in ms, sorted before audit: {seq}.",
                    f"Audit found that the last entry {seq[-1]} was transcribed incorrectly and should be {upper} ms. "
                    "Every observation has equal weight; keep all records."),
                   ("Replace exactly the indicated record and re-sort.", "Index the middle order statistic for odd n.",
                    "Explain why this particular correction cannot move the median."),
                   f"After replacing the maximum by a still larger value the middle observation stays "
                   f"{seq[n//2]} ms. A general replay edits the identified record, sorts and selects the middle.",
                   (seq[n//2], "ms", 0))


def _wrap(r: random.Random) -> Problem:
    modulus = r.choice([128, 256, 512])
    start, finish, tick = modulus - r.randint(3, 25), r.randint(1, 22), r.choice([2, 4, 5, 10])
    elapsed = (modulus - start + finish) * tick
    return Problem("modular-clock-replay", "reproducible analysis",
                   "Reconstruct elapsed time between the two event marks and state the ambiguity if the interval guarantee were removed.",
                   (f"Counter readings: start {start}, stop {finish}. The unsigned counter cycles through 0 to {modulus-1}.",
                    f"The logger increments exactly once every {tick} ms. The acquisition supervisor certifies "
                    f"the events were less than {modulus} ticks apart and no reset occurred."),
                   ("Use modular subtraction.", "Convert ticks to elapsed milliseconds.", "Identify ambiguity of additional full wraps."),
                   f"({finish}−{start}) modulo {modulus} equals {modulus-start+finish} ticks, or {elapsed} ms. "
                   "Further whole cycles cannot be excluded without the interval guarantee.", (elapsed, "ms", 0))


def _threshold(r: random.Random) -> Problem:
    stations, rate = r.randint(15, 35), r.choice([1, 2, 3, 4])
    return Problem("calibrate-and-lock-detector", "experiment design",
                   "Design a prospective test of the detector's false-alarm and detection rates on previously unseen stations.",
                   (f"Engineers may tune a threshold using a library of dark frames and injected known light pulses from {stations} stations. "
                    f"They seek at most {rate} false alarms per 100 dark frames in deployment.",
                    "The entire archive for each station shares its detector electronics and gain configuration. New stations, "
                    "dark frames and independently logged light pulses are available for a final evaluation."),
                   ("Keep entire final stations and pulse labels independent from threshold selection.",
                    "Prespecify threshold selection, freeze settings before the prospective test and include dark and pulse controls.",
                    "Report false alarms over dark exposures and detections over pulse exposures, with uncertainty across stations."),
                   f"Reserve independent stations. Use development stations to calibrate to the {rate}% false-positive target, "
                   "then lock the threshold and evaluate randomized blinded dark and pulse trials at the final stations. "
                   "Report both denominators and station-level uncertainty. Hitting the target on tuning frames cannot establish generalization.")


def _equivalence(r: random.Random) -> Problem:
    margin = r.randint(4, 12)
    upper = margin + r.choice([-2, 1, 3])
    lower = -r.randint(1, margin-1)
    success = upper < margin
    return Problem("paired-equivalence-margin", "evidence synthesis",
                   "Determine whether the prespecified equivalence criterion is met. Explain why a test against zero answers a different question.",
                   (f"Paired coordinate study: the prespecified 90% interval for mean instrument-minus-reference error "
                    f"is [{lower}, {upper}] mm. Pairing and the interval calculation were audited.",
                    f"Protocol accepts mean-error equivalence only when the entire interval lies strictly inside "
                    f"(−{margin}, +{margin}) mm. There is no individual-error tolerance in this study."),
                   ("Use containment of the entire interval.", "Distinguish mean equivalence from individual agreement.",
                    "Do not treat failure to reject zero as proof of equivalence."),
                   f"The lower endpoint exceeds −{margin}; the upper endpoint is {upper}. Mean equivalence is "
                   f"{'supported' if success else 'not established'} by the prespecified rule. This test does not certify individual errors.")


def _alias(r: random.Random) -> Problem:
    sampling = r.choice([60, 80, 100, 120])
    f = r.randint(4, sampling//2 - 3)
    return Problem("frequency-alias-ambiguity", "uncertainty and abstention",
                   "Can the sampled trace distinguish the two proposed oscillations? Give a measurement change that would discriminate them.",
                   (f"A sensor samples regularly at {sampling} Hz; the sample times are n/{sampling} seconds "
                    f"from n=0. The stored sequence follows a cosine pattern at apparent frequency {f} Hz.",
                    f"Two candidate physical signals have equal amplitude and zero phase: cos(2π×{f}t) and "
                    f"cos(2π×{sampling-f}t). There was no analog anti-alias filter or independent rate measurement."),
                   ("Evaluate both signals at the specified sample times.", "Identify the indistinguishable alias pair.",
                    "Propose a verified faster sampling rate or discriminating analog filter."),
                   f"At sample n the second argument is 2πn−2π{f}n/{sampling}. Cosine symmetry gives the same "
                   f"samples. Repeat with a sampling rate strictly above {2*(sampling-f)} Hz and appropriate bandwidth control.")


def _allocation(r: random.Random) -> Problem:
    solved, missing = r.randint(45, 78), r.randint(8, 17)
    return Problem("missing-outcome-bounds", "uncertainty and abstention",
                   "Give sharp lower and upper bounds on the fraction of all samples that passed. Can the complete-case percentage identify the full result?",
                   (f"Audit ledger for exactly 100 independent tiles: {solved} passed, {100-solved-missing} failed, "
                    f"{missing} results are missing; test status is binary.",
                    "Missing panels were removed before the archive was copied. Their failure probability is unknown; the registry counts are definitive."),
                   ("Use all 100 tiles as denominator.", "Assign all missing to fail and all missing to pass for sharp bounds.",
                    "Reject extrapolation from observed-only outcomes without an assumption about missingness."),
                   f"All failures among missing gives {solved}%; all passes gives {solved+missing}%. Any allocation "
                   "between these extremes is possible. The observed-only rate requires an unverified missingness assumption.")


def _carryover(r: random.Random) -> Problem:
    dwell, reset = r.randint(3, 11), r.randint(18, 35)
    return Problem("order-dependent-relaxation", "experiment design",
                   "Design a follow-up that distinguishes a material setting effect from memory of the preceding run.",
                   (f"One optical cell always ran setting A then B. Each change was followed by a {dwell}-minute "
                    "wait; B readings tended to be higher. The observed series covered only this ordering.",
                    f"A separate reset study under comparable loads found residual response until approximately {reset} minutes. "
                    "Independent cells and a stable reference beam can be used in the follow-up."),
                   ("Recognize order, drift and carryover as alternative explanations.", "Counterbalance/randomize order using replicated cells.",
                    "Establish a return-to-baseline criterion, timing and reference checks."),
                   f"The {dwell}-minute delay is shorter than observed relaxation. Randomize AB and BA across "
                   "replicated cells, use verified return to baseline between settings and interleave reference readings. Compare within-cell "
                   "setting contrasts while accounting for period and order.")


def _work(r: random.Random) -> Problem:
    x, dx = r.randint(1, 4), r.randint(5, 9)
    a, b, c = r.randint(2, 7), r.randint(10, 19), r.randint(1, 8)
    work = ((a+b)*x + (b+c)*dx) / 2
    return Problem("irregular-force-displacement-integral", "quantitative reasoning",
                   "Estimate the work delivered to the carriage and explain which interpolation assumption sets this answer.",
                   (f"Load cell log (position in m, force in N): (0, {a}), ({x}, {b}), ({x+dx}, {c}). "
                    "The carriage moved monotonically in the direction of the applied force.",
                    "The reconstruction protocol uses linear interpolation of force between consecutive measured positions. "
                    "No force samples exist between those positions."),
                   ("Integrate force with respect to position.", "Use each segment's actual width and endpoint-average force.",
                    "Explain that unobserved curvature could change the physical work."),
                   f"The two trapezoids contribute ({a}+{b})×{x}/2 and ({b}+{c})×{dx}/2 J, totaling {work:g} J. "
                   "The integral assumes piecewise-linear force and could differ for a curved unmeasured profile.", (work, "J", 0.01))


def _lineage(r: random.Random) -> Problem:
    first = r.randint(30, 70)
    repeat = first + r.choice([-3, -2, 2, 3])
    tag = f"Q{r.randrange(1000, 9999)}"
    return Problem("duplicate-evidence-lineage", "evidence synthesis",
                   "How many independent measurement campaigns support the claim? Reconcile the publications and propose a transparent synthesis.",
                   (f"Registry: atlas card {tag} reports {first} units. A conference abstract repeats {first} and "
                    f"documents that it reprocessed the same raw campaign {tag} with identical settings.",
                    f"A separately instrumented campaign in a later month reports {repeat} units. Both campaigns measure "
                    "the same nominal target, but neither released uncertainty estimates or drift checks."),
                   ("Count original campaigns rather than documents.", "Do not double-weight the shared raw data.",
                    "Report both values and request uncertainty/drift information before a formal pooled estimate."),
                   f"There are two independent campaigns, with values {first} and {repeat}. The abstract duplicates the "
                   "first raw observations. Show a provenance link and withhold a precision-weighted synthesis until uncertainty information is available.")


_FAMILIES = (_precision, _crossing, _factorial, _quantile, _wrap, _threshold, _equivalence,
             _alias, _allocation, _carryover, _work, _lineage)


def private_cases(seed: int, variants: int = 2) -> list[dict]:
    """Return equal numbers of distinct packets per disclosed family."""
    if not 1 <= variants <= 12:
        raise ValueError("Choose between 1 and 12 instances per family.")
    rng = random.Random(seed)
    problems = []
    for family in _FAMILIES:
        seen = set()
        while len(seen) < variants:
            problem = family(rng)
            if problem.exhibits not in seen:
                seen.add(problem.exhibits)
                problems.append(problem)
    rng.shuffle(problems)
    return [problem.row(f"h{i:03d}") for i, problem in enumerate(problems, 1)]


def write_private(path: Path, variants: int = 2) -> int:
    return write_private_bank(path, private_cases(secrets.randbits(256), variants))


def write_private_bank(path: Path, cases: list[dict]) -> int:
    path = path.resolve()
    repo = Path(__file__).resolve().parents[2]
    if not path.is_relative_to(repo / "reports") and any((parent / ".git").exists() for parent in path.parents):
        raise ValueError("Store private instances in this checkout's ignored reports/ directory or outside Git.")
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases)
    path.parent.mkdir(parents=True, exist_ok=True)
    # An operator may already have sealed and scored an earlier panel at this path.
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return len(cases)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", action="store_true", required=True)
    cli.add_argument("--variants", type=int, default=2, help="Distinct instances per family, from 1 to 12")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    try:
        count = write_private(args.out, args.variants)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    print(f"Wrote {count} private instances across {len(_FAMILIES)} disclosed families.")


if __name__ == "__main__":
    main()
