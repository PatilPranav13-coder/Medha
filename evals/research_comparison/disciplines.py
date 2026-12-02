"""Closed-evidence physics, chemistry, materials and engineering comparison panels."""
from __future__ import annotations

import argparse
import json
import random
import secrets
from pathlib import Path

from .cases import Problem, write_private_bank


def public_cases() -> list[dict]:
    problems = [
        Problem("phys-fringe-spacing", "physics", "Infer the wavelength. Explain one limit of the approximation.",
                ("Adjacent bright fringes on a distant screen are separated by 3.2 mm. Slit separation is 0.30 mm.",
                 "The measured screen distance is 1.5 m. Use the paraxial double-slit law for a monochromatic source."),
                ("Use wavelength = spacing times slit separation divided by distance.", "Convert all length units.",
                 "State how large observation angles would change the analysis."),
                "The wavelength is 640 nm. At large angles the exact angular geometry is needed.", (640, "nm", 0.1)),
        Problem("chem-blank-batch", "chemistry", "Find the dye uptake per gram attributable to the solid.",
                ("At equal contact time, a sorbent-free blank contains 18 mg/L and the treated vial contains 6 mg/L.",
                 "Each vial contains 0.100 L. One treated vial contains 0.20 g of solid. Assume equal background losses."),
                ("Subtract matched blank and treated concentrations.", "Use the liquid volume and sorbent mass.",
                 "Explain why assuming equal background losses matters."),
                "The difference is 12 mg/L, giving 1.2 mg removed and 6 mg/g of solid.", (6, "mg/g", 0.01)),
        Problem("mat-bulk-porosity", "materials", "Calculate the total void volume fraction and state which pore distinction is unresolved.",
                ("A dry specimen has an envelope density of 2.16 g/cm³. Its mass is measured without any absorbed fluid.",
                 "The fully dense solid phase has density 2.70 g/cm³. Assume homogeneous solid and negligible gas mass."),
                ("Use one minus the bulk-to-solid density ratio.", "Report total porosity in percent.",
                 "Explain that open and closed pores are indistinguishable here."),
                "Total porosity is 20%. Separate connectivity measurements would be needed to split open from closed pores.",
                (20, "%", 0.01)),
        Problem("eng-water-pump-efficiency", "engineering", "Estimate the wire-to-water efficiency, stating the measurement boundary.",
                ("Measured volumetric flow is 0.004 m³/s through the pump, which raises water pressure by 120 kPa.",
                 "The electrical meter reads 800 W. Kinetic and elevation changes between taps are negligible."),
                ("Use volumetric flow times pressure rise.", "Divide by metered electrical power.",
                 "Include motor and drive losses within the stated boundary."),
                "Hydraulic output is 480 W, so electrical-to-hydraulic efficiency is 60%.", (60, "%", 0.01)),
    ]
    return [p.row(f"dp{i:02d}") for i,p in enumerate(problems, 1)]


def physics(r: random.Random) -> list[Problem]:
    length, group = r.choice([35, 45, 60, 75, 90]), r.choice([1.45, 1.50, 1.60])
    widths, baseline = r.randint(70, 150), r.randint(8, 25)
    deg, count = r.choice([25, 35, 45, 55]), r.randint(25, 60)
    fsr = 299792458 / (2 * group * length / 1000) / 1e9
    return [
        Problem("phys-cavity-group-spacing", "physics", "Predict the local free spectral range. Explain which refractive index enters.",
                (f"A linear two-mirror cavity contains a uniform medium of group index {group:.2f}. Mirror separation is {length} mm.",
                 "Use the inverse round-trip group delay, neglect mirror penetration and dispersion across one spacing. Take c = 299792458 m/s."),
                ("Use a round trip.", "Use group delay rather than phase delay.", "Convert to GHz and name one neglected effect."),
                f"The round trip is twice the mirror spacing. Its inverse delay is {fsr:.5f} GHz. Mirror delay would alter the effective length.",
                (fsr, "GHz", 0.003)),
        Problem("phys-ringdown-intensity", "physics", "Infer the field-amplitude e-folding time from the detector trace.",
                (f"After switching off the drive, an intensity detector drops from {8*widths+baseline} to {widths+baseline} counts over "
                 f"{3*widths} ns. Its separately measured constant background is {baseline} counts.",
                 "Intensity is proportional to squared field amplitude. Assume single-mode exponential decay and negligible instrument lag."),
                ("Subtract background before taking the ratio.", "Distinguish intensity from amplitude time constants.",
                 "Convert the eightfold intensity decay into an amplitude e-folding time."),
                f"The signal halves every {widths} ns; the amplitude e-fold time is 2 times that interval divided by ln(2).",
                (2*widths/0.6931471805599453, "ns", 0.1)),
        Problem("phys-polarimeter-degeneracy", "physics", "Decide whether these observations identify the sign of the rotation and design a discriminating reading.",
                (f"A calibrated linear polarizer at zero degrees records {count} units. Two candidate rotations are +{deg} and −{deg} degrees.",
                 "Both candidates predict exactly the observed zero-angle reading. The analyser obeys Malus's law. A second nonparallel setting is available."),
                ("Use even symmetry of squared cosine at zero.", "Use an off-axis setting such as +45 degrees.",
                 "Specify a calibrated intensity reference and compare the two predicted readings."),
                f"At zero the two signs have identical transmission. At 45 degrees the arguments 45−{deg} and 45+{deg} degrees give different intensities under common calibration."),
    ]


def chemistry(r: random.Random) -> list[Problem]:
    slope, offset = r.randint(2, 7), r.randint(3, 9)
    blank, spike = r.randint(1, 7), r.randint(2, 8)
    volume, delta = r.choice([40, 50, 80]), r.randint(4, 12)
    a, b = r.randint(3, 8), r.randint(2, 7)
    return [
        Problem("chem-addition-intercept", "chemistry", "Infer the analyte concentration in the measured, unspiked solution.",
                (f"The unspiked aliquot reads {blank+slope*offset} units. An equal-final-volume aliquot with {spike} mg/L standard added reads "
                 f"{blank+slope*(offset+spike)} units. The independently measured optical blank is {blank} units.",
                 "Assume a linear response, an unchanged matrix and equal dilution of the original sample across aliquots."),
                ("Subtract the optical blank.", "Estimate sensitivity from the spike increment.", "Distinguish measured solution from original stock."),
                f"The slope is {slope} units per mg/L. The corrected intercept divided by the slope gives {offset} mg/L.",
                (offset, "mg/L", 0.01)),
        Problem("chem-buffer-capacity", "chemistry", "Estimate the positive finite-interval buffer capacity in mmol per litre per pH unit.",
                (f"A {volume} mL buffer receives {delta/10:.1f} mmol of strong acid. Its equilibrium pH falls by 0.40.",
                 "Added volume is negligible. Report the interval average at constant temperature. No small-step titration data are available."),
                ("Normalize acid amount to the buffer volume.", "Use the magnitude of the pH change.",
                 "Distinguish an interval average from a local derivative."),
                f"Divide {delta/10:.1f} mmol by {volume/1000:g} L and by 0.40; a local capacity would require smaller increments.",
                (delta/10/(volume/1000)/0.4, "mmol/L/pH", 0.03)),
        Problem("chem-collinear-spectra", "chemistry", "Determine whether the individual concentrations are identifiable. Specify a new informative measurement.",
                (f"Two dyes at the first wavelength have sensitivities {a} and {b} units per mg/L. At the second wavelength they are {2*a} and {2*b}.",
                 "Exact blank-corrected signals are consistent with a strictly positive mixture of both dyes. Beer–Lambert responses add and path lengths are equal."),
                ("Identify the rank-one response matrix.", "Explain why consistent data can fit multiple positive mixtures.",
                 "Request a wavelength with a different sensitivity ratio or selective separation."),
                "The second equation repeats twice the first. A nonproportional calibration row resolves the two components; repeating either row only improves precision."),
    ]


def materials(r: random.Random) -> list[Problem]:
    low, interval, num = r.randint(5, 14), r.choice([20, 25, 40]), r.randint(2, 8)
    x, y, z = (r.randint(80, 98) for _ in range(3))
    samples, change = r.randint(3, 9), r.randint(8, 25)
    return [
        Problem("mat-tieline-mass-balance", "materials", "Use the tie line to find the mass percentage of the solute-rich phase.",
                (f"At equilibrium the lean phase contains {low} wt% solute and the rich phase {low+interval} wt%. "
                 f"The closed specimen contains {low+num} wt% solute overall.",
                 "The phases have different densities. Only these two equilibrium phases are present. The requested fraction is on a mass basis."),
                ("Use solute and total mass conservation.", "Assign the lever arm to the correct phase.",
                 "Distinguish mass fraction from volume fraction."),
                f"The rich fraction is ({low+num}−{low})/{interval} on a mass basis.", (100*num/interval, "%", 0.02)),
        Problem("mat-anisotropic-shrinkage", "materials", "Compute the bulk volume decrease relative to the starting ceramic coupon.",
                (f"Post-firing orthogonal lengths are {x}%, {y}% and {z}% of their respective starting lengths.",
                 "The specimen remains rectangular without shear. A density claim would also require the before-and-after mass."),
                ("Multiply the three linear ratios.", "Take the complement relative to the starting volume.",
                 "Explain why linear losses cannot simply be added or converted to density without mass."),
                f"Retained volume is {x*y*z/1000000:g} of the initial volume. Report its complement.", (100-x*y*z/10000, "%", 0.02)),
        Problem("mat-hardness-coupon-confound", "materials", "Assess the causal claim about heat treatment and design a follow-up on independent coupons.",
                (f"One plate from supplier A was heat treated and one from supplier B stayed untreated. {samples} indents per plate show "
                 f"a {change}% higher mean hardness on the treated plate.",
                 "Initial temper and grain size were not recorded. More coupons from both suppliers are available, and each coupon can be assigned a treatment."),
                ("Identify the supplier/treatment confounding.", "Treat indents as subsamples and coupons as experimental units.",
                 "Randomize treatment within supplier across independent coupons, blind hardness readout and compare within blocks."),
                "The observed contrast cannot isolate heat treatment. Within each supplier randomize replicate coupons, control surface preparation and summarize indents per coupon."),
    ]


def engineering(r: random.Random) -> list[Problem]:
    heat, lift, flow = r.randint(7, 14), r.randint(6, 14), r.choice([0.12, 0.18, 0.24])
    gap, power, end = r.randint(4, 9), r.randint(3, 8), r.randint(11, 18)
    panels, loss = r.randint(4, 12), r.randint(3, 10)
    transferred = 4.18*lift*flow
    return [
        Problem("eng-exchanger-balance", "engineering", "Find the apparent hot-side heat rate unaccounted for by the cold side. Discuss interpretation.",
                (f"A steady heat exchanger removes {heat} kW from the hot stream. The cold water flow is {flow:.2f} kg/s "
                 f"and its measured temperature rise is {lift} K.",
                 "Take cold-water heat capacity as 4.18 kJ/(kg K). Define residual as hot-side removal minus cold-side gain. No uncertainty budget is supplied."),
                ("Calculate the cold-side gain with consistent kW units.", "Use the stated signed residual.",
                 "Distinguish heat leakage from instrument error before assigning a cause."),
                f"Cold-side gain is {transferred:.4f} kW; the residual is {heat-transferred:.4f} kW. Calibration or external losses could contribute.",
                (heat-transferred, "kW", 0.01)),
        Problem("eng-meter-hold-semantics", "engineering", "Reconstruct interval energy using the logger's documented timing convention.",
                (f"A meter logs 2 kW at minute zero, {power} kW at minute {gap}, and 0 kW at minute {end}.",
                 "Commissioning confirms that each reading is held forward until the next timestamp. Integrate from minute zero to the last timestamp."),
                ("Use forward-held power on both unequal intervals.", "Convert minutes to hours.",
                 "Explain why a trapezoidal rule or unweighted sample mean represents a different signal."),
                f"The energy in kWh is (2×{gap}+{power}×({end}−{gap}))/60.", ((2*gap+power*(end-gap))/60, "kWh", 0.001)),
        Problem("eng-pv-soiling-paired", "engineering", "Evaluate the claimed soiling loss and design a test separating it from changing sunlight.",
                (f"An engineer cleans {panels} PV panels at noon. The afternoon inverter energy differs by {loss}% from the morning energy.",
                 "There is no irradiance sensor in the historical record. Comparable neighbouring strings and calibrated plane-of-array irradiance sensors are available next month."),
                ("Identify time-varying irradiance and temperature as confounders.", "Randomize contemporaneous matched strings to cleaning and control.",
                 "Measure irradiance, temperature and clipping; compare normalized yield with string-level uncertainty."),
                "A before/after comparison confounds cleaning with conditions. Run a simultaneous randomized paired-string trial with calibration and account for clipping."),
    ]


def private_cases(seed: int, variants: int = 3) -> list[dict]:
    if not 1 <= variants <= 8:
        raise ValueError("Choose 1 to 8 private instances per family.")
    rng = random.Random(seed)
    problems = []
    for field in (physics, chemistry, materials, engineering):
        seen: dict[str, set[tuple[str, str]]] = {}
        while True:
            for problem in field(rng):
                unique = seen.setdefault(problem.family, set())
                if len(unique) < variants and problem.exhibits not in unique:
                    unique.add(problem.exhibits)
                    problems.append(problem)
            if all(len(items) == variants for items in seen.values()):
                break
    rng.shuffle(problems)
    return [problem.row(f"dh{i:03d}") for i,problem in enumerate(problems, 1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--public", action="store_true")
    group.add_argument("--private", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.private:
        write_private_bank(args.out, private_cases(secrets.randbits(256)))
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            for row in public_cases():
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
