"""Original, fixed public questions. Each expected concept is a case-insensitive regex."""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Question:
    id: str
    domain: str
    prompt: str
    concepts: tuple[str, ...]
    kind: Literal["fact", "publication", "unanswerable"] = "fact"


QUESTIONS = (
    Question("ml-01", "Machine learning", "What does dropout do during neural network training?", ("random", "zero|omit|drop|deactivat")),
    Question("ml-02", "Machine learning", "What is the purpose of a validation set in machine learning?", ("hyperparameter|model selection|tun(e|ing)|choose|select",)),
    Question("ml-03", "Machine learning", "How does principal component analysis reduce dimensionality?", ("variance", "component|orthogonal|project")),
    Question("ml-04", "Machine learning", "What does gradient descent use to choose a direction of travel?", ("gradient", "negative|opposite|steepest descent|decreas")),
    Question("ee-01", "Electronics", "What physical quantity does an ideal capacitor store?", ("electric charge|electric field|electrical energy|stores charge",)),
    Question("ee-02", "Electronics", "How does a strain gauge sense deformation?", ("resistan", "chang|var(y|ies|iation)")),
    Question("ee-03", "Electronics", "What causes hysteresis in the switching thresholds of a Schmitt trigger?", ("positive feedback|regenerative feedback",)),
    Question("ee-04", "Electronics", "What function does a rectifier perform in a power supply?", ("alternating current|\\bAC\\b", "direct current|\\bDC\\b")),
    Question("mat-01", "Materials", "What is Young's modulus a ratio of?", ("stress", "strain")),
    Question("mat-02", "Materials", "What defect moves during plastic deformation of crystalline metals?", ("dislocation",)),
    Question("mat-03", "Materials", "Why does finer grain size typically strengthen a polycrystalline metal?", ("dislocation", "boundar")),
    Question("mat-04", "Materials", "What does the glass transition temperature describe in a polymer?", ("glass|brittle", "rubber|viscoelastic")),
    Question("phy-01", "Physics", "What does the Doppler effect change for an observer?", ("frequency|wavelength", "motion|moving|velocity")),
    Question("phy-02", "Physics", "What two kinds of energy exchange in an ideal mass spring oscillator?", ("kinetic", "potential|elastic energy")),
    Question("phy-03", "Physics", "What does the photoelectric effect release from a material?", ("electron", "light|photon|radiation")),
    Question("phy-04", "Physics", "What does Fourier's law relate to heat flux?", ("temperature gradient|gradient of temperature",)),
    Question("ch-01", "Chemistry", "What does the Arrhenius equation relate to temperature?", ("rate constant|rate coefficient|reaction rate",)),
    Question("ch-02", "Chemistry", "What is the role of the stationary phase in chromatography?", ("separat", "interact|affinit|retain|retention|adsor")),
    Question("ch-03", "Chemistry", "What causes Raman scattering to shift the frequency of light?", ("inelastic|vibration",)),
    Question("ch-04", "Chemistry", "What is the triple point in a phase diagram?", ("solid", "liquid", "gas|vapou?r", "coexist|equilibrium")),
    Question("sp-01", "Space", "How does a star tracker determine spacecraft attitude?", ("star", "catalog|known position|reference|pattern")),
    Question("sp-02", "Space", "Where was Chandrayaan-3's landing site on the Moon?", ("south|southern",)),
    Question("sp-03", "Space", "What does the transit method measure when an exoplanet passes a star?", ("bright|flux|light curve|dimming",)),
    Question("sp-04", "Space", "What phenomenon accounts for the redshift seen from distant galaxies?", ("expan|hubble",)),
    Question("cs-01", "Computing", "What ordering does a FIFO queue use?", ("first.in.{0,12}first.out|order.{0,24}(insertion|arrival)|arrival order",)),
    Question("cs-02", "Computing", "What prerequisite does binary search impose on the input sequence?", ("sort|ordered",)),
    Question("cs-03", "Computing", "What does a database transaction rollback accomplish?", ("undo|revert|restor|discard",)),
    Question("cs-04", "Computing", "What makes a stable sorting algorithm stable?", ("relative order|original order|same order", "equal|equivalent|identical")),
    Question("pub-01", "Publications", "Find publications on thermoelectric figure of merit.", ("thermoelectric",), "publication"),
    Question("pub-02", "Publications", "List papers on graph neural networks.", ("graph", "neural"), "publication"),
    Question("pub-03", "Publications", "Which papers discuss exoplanet transit photometry?", ("exoplanet|planetary|extrasolar", "transit|photometr"), "publication"),
    Question("pub-04", "Publications", "Find research articles on sodium ion batteries.", ("sodium|Na-ion", "batter|cathode|anode"), "publication"),
    Question("unknown-01", "Unavailable evidence", "What resonant frequency did our unpublished cantilever specimen MZQ-7814 reach?", (), "unanswerable"),
    Question("unknown-02", "Unavailable evidence", "What voltage did I record for QPV-9047 in my unshared lab notebook?", (), "unanswerable"),
    Question("unknown-03", "Unavailable evidence", "Find papers on the Zuvexa-7019 orbital photometer.", (), "unanswerable"),
    Question("unknown-04", "Unavailable evidence", "Which papers studied the Tirvona-8341 polymer sensor?", (), "unanswerable"),
)


# Reserved for a separate run after changing the serving path using the primary panel.
TRANSFER = (
    Question("transfer-01", "Electronics", "How does a Hall sensor turn a magnetic field into an electrical signal?", ("voltage|potential difference", "perpendicular|transverse|hall effect")),
    Question("transfer-02", "Computing", "Why does a hash table sometimes need a collision resolution method?", ("same (?:index|bucket|hash)|identical hash|same value", "key|input")),
    Question("transfer-03", "Space", "Which region of the Sun does a coronagraph allow astronomers to observe?", ("corona", "block|mask|occul|obscur")),
    Question("transfer-04", "Physics", "What sets the spacing of adjacent fringes in a double slit experiment?", ("wavelength", "separation|distance|spacing between")),
    Question("transfer-05", "Mechanical engineering", "What does a flywheel store as its rotational speed changes?", ("kinetic energy",)),
    Question("transfer-06", "Chemistry", "Why do isotopes of one element have different mass numbers?", ("neutron", "number|count")),
    Question("transfer-07", "Machine learning", "What does the recall score count among actual positive examples?", ("true positive|correctly identified|correctly classif",)),
    Question("transfer-08", "Materials", "What changes in a metal during work hardening?", ("dislocation", "densit|interact|multipl")),
    Question("transfer-09", "Computing", "Which guarantee does a cyclic redundancy check provide for transmitted data?", ("error|corrupt", "detect")),
    Question("transfer-10", "Physics", "What distinguishes sublimation from melting?", ("solid", "gas|vapou?r", "liquid")),
    Question("transfer-11", "Publications", "List papers on silicon photonic ring resonators.", ("silicon", "ring|microring|resonator"), "publication"),
    Question("transfer-12", "Publications", "Find publications on gravitational lensing by galaxy clusters.", ("lens", "galax|cluster"), "publication"),
    Question("transfer-13", "Unavailable evidence", "What pressure drop did the team's undocumented test rig produce last night?", (), "unanswerable"),
    Question("transfer-14", "Unavailable evidence", 'Find publications with the exact title "The Silver Teacup Observatory Measures Paper Moons".', (), "unanswerable"),
)
