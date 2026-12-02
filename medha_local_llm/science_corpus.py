"""Build native pretraining JSONL from original exercises and reviewed local text."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter, deque
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit

VERSION = "medha-scientific-corpus-v1"
LICENSES = {"CC0-1.0", "CC-BY-4.0", "PDDL-1.0", "US-PD"}
SPLITS = {"train", "validation"}
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
CHUNK = 6000


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_line(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


@dataclass(frozen=True)
class Source:
    id: str
    path: str
    sha256: str
    split: str
    family: str
    title: str
    source_url: str
    license: str
    license_url: str
    attribution: str


def reviewed_sources(manifest: Path) -> list[Source]:
    info = json.loads(manifest.read_bytes())
    if not isinstance(info, dict) or type(info.get("version")) is not int or info["version"] != 1:
        raise ValueError("Expected a version 1 reviewed source manifest.")
    entries = info.get("sources")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The reviewed source manifest needs at least one source.")
    sources = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("approved_for_training") is not True:
            raise ValueError("Each source must have explicit approved_for_training permission.")
        values = {key: entry.get(key) for key in Source.__dataclass_fields__}
        if any(not isinstance(value, str) or not value.strip() for value in values.values()):
            raise ValueError("Each reviewed source needs its identity, rights, attribution, path and hash.")
        source = Source(**values)
        if (not SLUG.fullmatch(source.id) or source.id.startswith("medha-worked-")
                or not SLUG.fullmatch(source.family) or source.split not in SPLITS):
            raise ValueError(f"Invalid source ID, family or split for {source.id}.")
        if source.license not in LICENSES:
            raise ValueError(f"Unsupported training license for {source.id}.")
        if not re.fullmatch("[0-9a-f]{64}", source.sha256):
            raise ValueError(f"Invalid SHA-256 for {source.id}.")
        for url in (source.source_url, source.license_url):
            parts = urlsplit(url)
            if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
                raise ValueError(f"Expected an HTTPS source and rights reference for {source.id}.")
        sources.append(source)
    return sorted(sources, key=lambda source: source.id)


def source_path(root: Path, name: str) -> Path:
    # Treat manifest paths as portable relative paths even when they are read on Linux.
    portable = PurePosixPath(name)
    if (portable.is_absolute() or PureWindowsPath(name).drive or "\\" in name
            or ".." in portable.parts or "\x00" in name):
        raise ValueError("Source path must be relative to the reviewed source root.")
    root = root.resolve(strict=True)
    path = (root / name).resolve(strict=True)
    if (not path.is_relative_to(root) or not path.is_file()
            or "evals" in {part.casefold() for part in path.parts + portable.parts}):
        raise ValueError("Source path must be inside the reviewed source root and outside evals.")
    return path


def verified_chunks(path: Path, source: Source) -> Iterator[str]:
    """Verify the same raw bytes used to construct text, before publishing the dataset."""
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    checksum = hashlib.sha256()
    pending = ""
    with path.open("rb") as stream:
        while True:
            block = stream.read(64 * 1024)
            checksum.update(block)
            pending += decoder.decode(block, final=not block)
            while len(pending) > CHUNK:
                end = max(pending.rfind("\n", CHUNK // 2, CHUNK), pending.rfind(" ", CHUNK // 2, CHUNK))
                if end < 0:
                    end = CHUNK
                # Keep the complete bounded expression in one training example. Account
                # for a proposed split inside either delimiter as well as inside the math.
                for opening, closing in (("⟦MATH ", " MATH⟧"), ("⟦DERIVATION ", " DERIVATION⟧")):
                    begin = pending.rfind(opening, 0, end + len(opening) - 1)
                    if 0 < begin < end:
                        close = pending.find(closing, begin)
                        if close < 0 or end < close + len(closing):
                            end = begin
                piece, pending = pending[:end].strip(), pending[end:]
                if piece:
                    yield piece
            if not block:
                break
    if checksum.hexdigest() != source.sha256:
        raise ValueError(f"Source SHA-256 mismatch for {source.id}.")
    if pending.strip():
        yield pending.strip()


def worked_examples(index: int) -> Iterable[tuple[str, str, str]]:
    """Numbers are synthetic; each derivation is independently checkable."""
    n = index
    sky = 8 + n
    star = 350 + 15 * n
    yield "train", "aperture-photometry", (
        f"An astronomical image contains {star + 12 * sky} detector counts inside a 12-pixel aperture. "
        f"The median of a nearby sky annulus is {sky} counts per pixel. The background-subtracted signal "
        f"is {star + 12 * sky} − 12 × {sky} = {star} counts. For a 5 s exposure the estimated count rate is "
        f"{star / 5:g} counts/s. A second star in the annulus would bias the sky estimate. Inspect the "
        "background pixels and repeat the measurement at a different annulus radius before interpreting a change."
    )
    h = 1 / (2 ** (1 + n % 8))
    x = 2 + n
    yield "train", "centered-difference", (
        f"For f(x) = x³, estimate the derivative at x = {x} using samples at x ± h with h = {h:g}. "
        "Expanding the two cubes and dividing their difference by 2h gives 3x² + h². "
        f"The exact derivative is {3*x*x}; the discretization error is positive and equals {h*h:.10g}. "
        "Halving h divides this error by four in exact arithmetic. If the trend reverses on a computer, "
        "check cancellation between nearly equal function values before disputing the analytic result."
    )
    distance = 80 + 4 * n
    rise = (4 + n) / 10
    yield "train", "level-survey", (
        f"A surveyor measures an elevation rise of {rise:g} m over {distance} m of horizontal distance. "
        f"The dimensionless grade is rise/run = {rise:g}/{distance} = {rise/distance:.6f}, "
        f"or {100*rise/distance:.3f} percent. Reversing the survey reverses the sign. The calculation "
        "assumes both endpoints use the same vertical datum. A common additive datum offset cancels; "
        "an offset applied to just one endpoint does not."
    )
    start, stop = 120 + n, 90 + n
    yield "train", "time-series-completeness", (
        f"A temperature logger schedules {start} equally spaced samples but records {stop}. "
        f"Completeness is {stop}/{start} = {100*stop/start:.2f} percent. That count alone cannot "
        "establish that the observed mean is representative. Compare the times of gaps with heater cycles. "
        "If recording stops whenever the instrument overheats, reporting the observed mean as a "
        "time average can systematically understate temperature."
    )
    scale = 4 + n
    yield "train", "spectrometer-dispersion", (
        f"Two calibration features appear at pixels 100 and 150, with wavelengths {500 + n} nm "
        f"and {500 + n + scale} nm. Under a locally linear pixel-to-wavelength model the slope is "
        f"{scale}/50 = {scale/50:g} nm/pixel. Pixel 120 lies two fifths of the way between them, giving "
        f"{500+n+0.4*scale:g} nm. A third feature tests curvature; two features determine a line "
        "exactly and supply no independent check on residuals."
    )
    t1, t2 = 5 + n, 11 + n
    yield "train", "heat-retention-control", (
        f"Identical sealed beakers are initially {t2} degrees above ambient. After a fixed interval "
        f"the trial beaker is {t1} degrees above ambient. Its remaining temperature excess is "
        f"{t1}/{t2} = {t1/t2:.4f} of its initial excess. This ratio is dimensionless. To attribute any "
        "difference to a wrap material, randomize the wraps across beakers, match fill mass and airflow, "
        "measure ambient temperature, and repeat the runs. One ratio does not identify a material property."
    )
    repeats = 8 + n
    yield "train", "equal-area-sampling", (
        f"A field team uses {repeats} equal-area quadrats of 0.25 m² and counts {repeats*3+1} "
        f"visible seedlings. The surveyed area is {repeats/4:g} m², so the observed density is "
        f"{(repeats*3+1)/(repeats/4):.3f} seedlings/m². Random placement over the target field "
        "matters more than adding decimals. Sampling only the edges estimates a different population."
    )
    bins = 20 + n
    yield "train", "uniform-grid-boundaries", (
        f"A one-dimensional survey grid covers a closed interval of length {3*bins} cm using {bins} "
        f"equal cells. Each cell spans 3 cm and the grid requires {bins+1} boundary coordinates. "
        "Treating the number of boundaries as the number of cells gives a shortened spacing. "
        "Check the discretization by summing all cell widths and comparing with the surveyed length."
    )
    parallax = 20 + n
    yield "validation", "stellar-parallax", (
        f"A nearby star has a measured parallax of {parallax} milliarcseconds. This is "
        f"{parallax/1000:g} arcseconds, giving a reciprocal-parallax distance of {1000/parallax:.3f} parsecs. "
        "The reciprocal estimate assumes the parallax has a small relative error and a corrected zero point. "
        "A negative noisy parallax cannot be interpreted by assigning a negative physical distance."
    )
    dt = 5 + n
    yield "validation", "trapezoidal-displacement", (
        f"A cart moves on a straight line. Its signed velocity is 2 m/s at the beginning of a {dt} s "
        f"interval and 8 m/s at the end. If velocity varies linearly, the trapezoid area gives "
        f"displacement = {dt} × (2 + 8)/2 = {5*dt} m. Samples at just the endpoints cannot establish "
        "linearity. A midpoint sample tests the interpolation and may change the inferred displacement."
    )
    mass = 100 + 2*n
    yield "validation", "scale-quantization", (
        f"A balance rounds to the nearest 2 g and displays {mass} g. Rounding alone places the "
        f"unrounded reading between {mass-1} g and {mass+1} g, with endpoint inclusion depending on "
        "the tie rule. This interval describes display resolution. A calibration bias shifts all "
        "readings without changing the displayed increment, so resolution alone cannot bound true mass."
    )


class PassageIndex:
    """Winnow 24-word fingerprints; 39 consecutive shared words guarantee one shared fingerprint."""

    def __init__(self) -> None:
        self.words: deque[str] = deque(maxlen=24)
        self.minima: deque[tuple[int, bytes]] = deque()
        self.position = 0
        self.last = -1

    def add(self, text: str) -> Iterator[bytes]:
        for match in WORDS.finditer(unicodedata.normalize("NFKC", text).casefold()):
            self.words.append(match.group())
            if len(self.words) < 24:
                continue
            index = self.position
            self.position += 1
            value = hashlib.blake2b(" ".join(self.words).encode(), digest_size=16).digest()
            while self.minima and self.minima[-1][1] >= value:
                self.minima.pop()
            self.minima.append((index, value))
            if self.minima[0][0] <= index - 16:
                self.minima.popleft()
            pos, minimum = self.minima[0]
            if index >= 15 and pos != self.last:
                self.last = pos
                yield minimum


def _write(manifest: Path, root: Path, stage: Path, db: sqlite3.Connection, variants: int) -> dict:
    external = reviewed_sources(manifest)
    db.executescript("""
        CREATE TABLE documents (fingerprint BLOB PRIMARY KEY, source TEXT);
        CREATE TABLE passages (fingerprint BLOB, split TEXT, source TEXT, PRIMARY KEY (fingerprint,split));
    """)
    known: dict[tuple[str, str], str] = {}
    receipts = []
    counts: Counter[str] = Counter()
    total = hashlib.sha256()
    with (stage / "corpus.jsonl").open("xb") as output:
        def write_source(source: Source, chunks: Iterable[str], original: bool = False) -> None:
            for key, value in (("id", source.id), ("family", source.family), ("url", source.source_url),
                               ("sha256", source.sha256)):
                previous = known.setdefault((key, value), source.split)
                if previous != source.split:
                    raise ValueError(f"Cross-split {key} for {source.id}: {value}.")
            index = PassageIndex()
            documents = 0
            characters = 0
            for body in chunks:
                body = unicodedata.normalize("NFC", body.replace("\r\n", "\n").replace("\r", "\n")).strip()
                if not body:
                    continue
                if "\x00" in body:
                    raise ValueError(f"Expected plain UTF-8 text for {source.id}.")
                canonical = " ".join(WORDS.findall(unicodedata.normalize("NFKC", body).casefold()))
                if not canonical:
                    raise ValueError(f"Empty scientific text in {source.id}.")
                try:
                    db.execute("INSERT INTO documents VALUES (?,?)",
                               (hashlib.sha256(canonical.encode()).digest(), source.id))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"Duplicate normalized record in {source.id}.") from exc
                db.executemany("INSERT OR IGNORE INTO passages VALUES (?,?,?)",
                               ((value, source.split, source.id) for value in index.add(body)))
                documents += 1
                characters += len(body)
                record_id = f"{source.id}/{documents:06d}"
                provenance = {
                    "source_dataset": source.id, "source_revision": source.sha256, "source_split": source.split,
                    "source_record_id": record_id, "source_file": source.path,
                    "declared_license": source.license, "underlying_license": source.license,
                    "source_url": None if original else source.source_url, "attribution_text": source.attribution,
                    "usage_status": "approved" if original else "approved_with_attribution",
                    "duplicate_cluster_id": source.family, "content_sha256": digest(body.encode()),
                    "pipeline_version": VERSION,
                }
                row = {"schema_version": "1.0.0", "record_id": record_id, "dataset_split": source.split,
                       "domain_tags": [source.family], "content_type": "text", "language": "en", "text": body,
                       "provenance": provenance, "source_metadata": {"title": source.title,
                       "license_url": None if original else source.license_url, "synthetic": original}}
                line = json_line(row)
                output.write(line)
                total.update(line)
            if not documents:
                raise ValueError(f"Source {source.id} contained no text.")
            receipt = asdict(source)
            if original:
                receipt.update(source_url=None, license_url=None)
            receipts.append(dict(receipt, documents=documents, characters=characters, synthetic=original))
            counts[source.split] += documents

        if len({s.id for s in external}) != len(external):
            raise ValueError("Duplicate source ID in reviewed manifest.")
        for source in external:
            write_source(source, verified_chunks(source_path(root, source.path), source))
        if variants:
            groups: dict[tuple[str, str], list[str]] = {}
            for i in range(1, variants + 1):
                for split, family, body in worked_examples(i):
                    groups.setdefault((split, family), []).append(body)
            for (split, family), bodies in sorted(groups.items()):
                name = f"medha-worked-{family}"
                source = Source(name, "medha_local_llm/science_corpus.py", digest(json_line(bodies)), split,
                                family, family.replace("-", " ").title(), f"original:{family}",
                                "Original project material for Medha training", "original",
                                "Medha scientific corpus contributors; synthetic instructional examples.")
                write_source(source, bodies, original=True)
    overlap = db.execute("""SELECT a.source,b.source FROM passages a JOIN passages b
                            ON a.fingerprint=b.fingerprint WHERE a.split='train' AND b.split='validation'
                            LIMIT 1""").fetchone()
    if overlap:
        raise ValueError(f"Copied passage across training and validation sources {overlap[0]} and {overlap[1]}.")
    if set(counts) != SPLITS:
        raise ValueError("The corpus must contain both train and validation records.")
    report = {"format": VERSION, "corpus_sha256": total.hexdigest(), "documents": dict(counts),
              "worked_variants_per_family": variants, "sources": receipts}
    (stage / "manifest.json").write_bytes(json_line(report))
    return report


def build(manifest: Path, source_root: Path, out: Path, variants: int = 8) -> dict:
    if type(variants) is not int or not 0 <= variants <= 32:
        raise ValueError("Choose 0 to 32 worked variants per family; zero selects source text only.")
    if out.exists() or out.is_symlink():
        raise ValueError("Choose a new output directory.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        staging = Path(scratch) / "dataset"
        staging.mkdir()
        with closing(sqlite3.connect(Path(scratch) / "overlap.sqlite3")) as db:
            report = _write(manifest, source_root, staging, db, variants)
        if out.exists() or out.is_symlink():
            raise ValueError("Output appeared while building the corpus.")
        staging.rename(out)
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True, help="Rights-reviewed manifest of local UTF-8 source files")
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--variants", type=int, default=8, help="Original worked records per family, from 0 to 32")
    args = cli.parse_args()
    try:
        report = build(args.manifest, args.source_root, args.out, args.variants)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    print(json.dumps({"out": str(args.out), "documents": report["documents"],
                      "corpus_sha256": report["corpus_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
