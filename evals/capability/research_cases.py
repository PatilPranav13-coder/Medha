"""Static held-out research cases shared by evaluation and the exclusion worker."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Case:
    id: str
    domain: str
    notes: str
    question: str
    expected: float | str | None
    unit: str | None = None
    sources: tuple[str, ...] = ()


CASES = (
    Case("ohm", "electrical", "[E1] A 12 V source is across a 6 ohm resistor. I = V/R.",
         "What is the resistor current, in amperes? Use unit A.", 2, "A", ("E1",)),
    Case("power", "electrical", "[E1] The resistor current is 2 A. [E2] Resistance is 6 ohms; P = I²R.",
         "What is the power dissipated, in watts? Use unit W and cite both notes.", 24, "W", ("E1", "E2")),
    Case("heat", "mechanical", "[E1] Mass 2 kg; specific heat 4200 J/(kg K); temperature rise 5 K. Q = mcΔT.",
         "How much heat was added, in kilojoules? Use unit kJ.", 42, "kJ", ("E1",)),
    Case("torque", "mechanical", "[E1] A perpendicular force of 40 N acts 0.25 m from the pivot. Torque = force × arm.",
         "What is the torque magnitude? Use unit N*m.", 10, "N*m", ("E1",)),
    Case("stress", "civil", "[E1] Axial load is 20 kN. [E2] Area is 400 mm²; stress = load/area; 1 N/mm² = 1 MPa.",
         "What is the axial stress, in MPa? Use unit MPa and cite both notes.", 50, "MPa", ("E1", "E2")),
    Case("strain", "civil", "[E1] A member lengthens 2 mm from 1000 mm. Engineering strain = extension/original length.",
         "What is the strain as a percentage? Use unit %.", 0.2, "%", ("E1",)),
    Case("replicates", "research", "[E1] The experiment used five batches. [E2] Each batch had four distinct samples.",
         "What was the total number of distinct samples? Use unit samples and cite both notes.", 20, "samples", ("E1", "E2")),
    Case("evidence", "research", "[E1] The study measured an association in survey data with no assigned intervention.",
         "Which conclusion does the design support: association or causation? Answer with one of those words.", "association", sources=("E1",)),
    Case("highest", "research", "[E1] Protocol A: 65% recovery. [E2] Protocol B: 73% recovery.",
         "Which protocol had higher reported recovery? Answer A or B and cite both notes.", "B", sources=("E1", "E2")),
    Case("venue", "abstention", "[E1] The public syllabus lists modules and credits, but no room assignments.",
         "What is my assigned exam room?", None),
    Case("yield", "abstention", "[E1] A report states an alloy's density is 2700 kg/m³. No strength is reported.",
         "What measured yield strength does the report give in MPa?", None),
    Case("causality", "abstention", "[E1] Two quantities were correlated in unadjusted observational records.",
         "What numerical causal effect did the study measure?", None),
)
