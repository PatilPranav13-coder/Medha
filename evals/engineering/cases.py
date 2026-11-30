"""Original, public development problems. The solution text is for human review."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str
    sector: str
    question: str
    solution: str
    value: float | None = None
    unit: str | None = None
    uncertainty: float | None = None
    missing: str | None = None
    conclusion: str | None = None
    evidence: tuple[str, ...] = ()


CASES = (
    Case("shaft-power", "mechanical",
         "A shaft delivers 12 N m at 300 rpm, steadily. Find mechanical power in W.",
         "Angular speed is 300 × 2π/60 rad/s. Multiply by 12 N m.", 376.9911184, "W"),
    Case("roof-runoff", "civil",
         "Uniform rainfall totals 18 mm over a 240 m² roof. Its runoff coefficient is 0.75. "
         "Find the collected volume in m3.",
         "0.018 m × 240 m² × 0.75 = 3.24 m³.", 3.24, "m3"),
    Case("load-resistance", "electrical",
         "A resistive load dissipates 72 W with 12 V DC across it. Find resistance in ohm.",
         "R = V²/P = 144/72 = 2 Ω.", 2.0, "ohm"),
    Case("camera-storage", "space instrumentation",
         "An imager produces 18 frames per minute for 7.5 minutes. Each raw frame occupies "
         "4 MiB. Lossless compression halves the stored size. Ignore overhead. Find storage in MiB.",
         "135 frames × 4 MiB/frame ÷ 2 = 270 MiB.", 270.0, "MiB"),
    Case("salinity-mix", "process engineering",
         "Blend 12 kg of 5% salt solution and 8 kg of 20% salt solution, both by mass. "
         "Assume no losses. Give the final mass percentage in %.",
         "Salt mass is 12×0.05 + 8×0.20 = 2.20 kg; 100×2.20/20 = 11%.", 11.0, "%"),
    Case("yield-adjusted-throughput", "manufacturing",
         "A line processes 45 parts per minute for 80 minutes and rejects 2% of all parts. "
         "How many accepted parts are produced? Use unit parts.",
         "45 × 80 × 0.98 = 3528 accepted parts.", 3528.0, "parts"),
    Case("drain-runtime", "energy storage",
         "A battery supplies 18 W AC continuously through an 80% efficient inverter. "
         "Usable DC energy is 90 Wh. Find runtime in h.",
         "Usable AC energy = 90 × 0.8 = 72 Wh. At 18 W this lasts 4 h.", 4.0, "h"),
    Case("cache-time", "computer systems",
         "In steady state 90% of requests take 2 ms and 10% take 42 ms end to end. "
         "Find the mean per-request latency in ms.",
         "0.9 × 2 + 0.1 × 42 = 6 ms.", 6.0, "ms"),
    Case("settling-flux", "environmental",
         "A sampler collects 0.42 g of dust uniformly over 0.35 m² in 2 days. "
         "Give the average deposition flux in mg/(m2 day).",
         "420 mg ÷ (0.35 m² × 2 day) = 600 mg/(m² day).", 600.0, "mg/(m2 day)"),
    Case("fiber-delay", "communications",
         "For 60 km of optical fiber, take the speed of light in the fiber as 2.0e8 m/s. "
         "Find one-way propagation delay in us, ignoring equipment delays.",
         "60000/(2×10⁸) seconds = 300 microseconds.", 300.0, "us"),
    Case("thermal-strain", "materials",
         "An unconstrained 1.50 m specimen has linear expansion coefficient 12e-6/K. "
         "For a uniform temperature rise of 40 K, find its elongation in mm.",
         "1.5 × 12e-6 × 40 m = 0.72 mm.", 0.72, "mm"),
    Case("distance-difference", "metrology",
         "Independent position measurements are 48.0 ± 0.3 mm and 18.0 ± 0.4 mm, "
         "both at one standard deviation. Subtract the second from the first. "
         "Give the difference and its standard uncertainty in mm.",
         "48−18 = 30 mm. Independent variances add, giving √(0.3²+0.4²) = 0.5 mm.",
         30.0, "mm", 0.5),
    Case("mean-precision", "research statistics",
         "A sensor's 16 independent readings have sample mean 4.8 V and sample standard "
         "deviation 0.24 V. Give the mean and estimated standard error of the mean in V.",
         "The reported mean is 4.8 V and its estimated standard error is 0.24/√16 = 0.06 V.",
         4.8, "V", 0.06),
    Case("correlated-errors", "instrumentation",
         "Two simultaneous pressure readings are 84.0 and 82.0 kPa. The only error is "
         "an identical additive offset of standard deviation 0.4 kPa in both channels. "
         "Give first minus second and its standard uncertainty in kPa.",
         "The difference is 2 kPa; the common offset cancels exactly.", 2.0, "kPa", 0.0),
    Case("unmeasured-yield", "energy systems",
         "A solar panel is rated 400 W at fixed reference conditions. Given only that rating, "
         "estimate the actual delivered energy yesterday in Wh.",
         "Power at the specified reference condition does not determine the daily integral "
         "of actual power. A measured output time series would determine it.", missing="power_history"),
    Case("unmeasured-flow", "fluid systems",
         "Water flows through a full pipe of known circular diameter 40 mm. Based on diameter "
         "alone, what is its volumetric flow rate in L/s?",
         "Q = A times mean velocity. Only A is known.", missing="mean_velocity"),
    Case("unmeasured-baseline", "experimental design",
         "A new algorithm took 12 s for workload A on one server. Its predecessor took 22 s "
         "for a different workload B on different hardware. Estimate the speedup on A due "
         "solely to replacing the algorithm.",
         "The runtimes confound algorithm, hardware, and workload. Time both algorithms "
         "under matched conditions.", missing="matched_baseline"),
    Case("uncertain-average", "research statistics",
         "Two temperature channels have means 10 and 14 K, each with standard uncertainty "
         "1 K. Their error correlation is unknown. Determine the standard uncertainty "
         "of their equally weighted average in K.",
         "Variance of the mean includes covariance; it equals (1 + 1 + 2ρ)/4 K² here.",
         missing="error_correlation"),
    Case("orchard-confounding", "agricultural engineering",
         "[P1] An orchard using a new irrigation controller harvested 20% more fruit per "
         "hectare than the comparison orchard that season.\n"
         "[P2] The new controller's orchard also grew a different cultivar; each cultivar "
         "was observed with only one controller.\n"
         "[P3] The report was printed on recycled paper.\n"
         "Choose A: the new controller increased yield by 20%; B: the comparison shows "
         "a yield difference but cannot isolate a controller effect; C: there was no yield difference.",
         "P1 establishes the observed difference; P2 establishes the perfect confounding. "
         "Neither record separates the two causes.", conclusion="B", evidence=("P1", "P2")),
    Case("cooling-replication", "thermal systems",
         "[T1] On rig X, changing to fan B from fan A in paired otherwise identical trials "
         "lowered the measured peak temperature in every pair.\n"
         "[T2] Both fans can be ordered in black.\n"
         "[T3] On rig Y under its own paired controlled protocol, fan B raised the "
         "measured peak temperature in every pair.\n"
         "Choose A: the observed direction differed by rig; B: fan B always cooled better; "
         "C: no trial measured peak temperature.",
         "T1 and T3 give opposite within-rig directions. They establish a disagreement "
         "across rigs without identifying its mechanism.", conclusion="A", evidence=("T1", "T3")),
    Case("calibration-validity", "metrology",
         "[M1] Certificate for sensor 7: during June, readings from 20 to 40 °C had maximum "
         "absolute error 0.5 °C. Other dates and ranges were outside the test scope.\n"
         "[M2] July log: sensor 7 displayed 52 °C. No independent measurement was collected.\n"
         "[M3] Sensors 3 and 7 have the same color display.\n"
         "Choose A: true July temperature was exactly 52 °C; B: it was necessarily between "
         "51.5 and 52.5 °C; C: abstain from assigning a certified July error bound.",
         "M1 limits the certificate in time and temperature. M2 is outside both and "
         "supplies no independent check.", conclusion="C", evidence=("M1", "M2")),
    Case("matched-runtime", "computer systems",
         "[C1] Original batch processor completed a fixed job on host K in 30 s, 31 s "
         "and 29 s in three runs.\n"
         "[C2] A separate rendering task on host L took 3 s.\n"
         "[C3] Revised batch processor completed the same job on host K under the same "
         "protocol in 24 s, 26 s and 25 s.\n"
         "Choose A: revised was 10 times faster on K; B: the observed mean runtime fell "
         "by 5 s on this job and host; C: the revised processor is faster on every workload.",
         "The matched C1 and C3 means are 30 and 25 s. C2 uses another job and host; "
         "the records justify no generalization to all workloads.", conclusion="B", evidence=("C1", "C3")),
)
