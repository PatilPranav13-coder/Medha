"""Write original synthetic science notes for a reproducible CPU pretraining pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def notes(index: int) -> list[tuple[str, str, str]]:
    """Keep each physical relationship in exactly one partition."""
    return [
        ("train", "grid-cell-area",
         f"A survey grid divides a flat site into square cells with side {index} m. "
         f"Each square covers {index**2} square metres. Doubling the side multiplies the area by four. "
         "Treat the cell as planar when using this expression."),
        ("train", "constant-velocity",
         f"A sensor trolley rolls steadily at {index} metres per second for 3 seconds. "
         f"It covers {3 * index} metres along the track. Distance follows from speed times elapsed time. "
         "A change in speed during the interval would require integration."),
        ("train", "sample-spacing",
         f"A bench recorder samples every {index} milliseconds. Between the first timestamp and the "
         f"eleventh there are ten intervals, so the duration is {10 * index} milliseconds. "
         "Count the gaps between observations when estimating elapsed time."),
        ("train", "series-capacity",
         f"A counting fixture moves {index} beads per tray in a sequence of four trays. "
         f"The receiving hopper collects {4 * index} beads. This count assumes complete transfer. "
         "A repeated pass can reveal a persistent offset caused by sticking beads."),
        ("validation", "gear-ratio",
         f"A small spur gear with {10 + index} teeth drives a gear with {2 * (10 + index)} teeth. "
         "Ignoring slip, the driven shaft turns half as fast in the opposite direction. "
         "Only the tooth-count ratio determines the angular speed ratio."),
        ("validation", "measurement-midpoint",
         f"A displacement probe reports {index} mm on one reading and {index + 4} mm on another. "
         f"The midpoint is {index + 2} mm. The midpoint retains the units of its readings. "
         "These two readings alone do not establish a calibration curve."),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for index in range(1, 33):
            for split, family, body in notes(index):
                record_id = f"medha-original-v1/{family}/{index}"
                provenance = {
                    "source_dataset": "medha-original-pilot-notes", "source_revision": "1",
                    "source_split": split, "source_record_id": record_id,
                    "source_file": "scripts/pilot_corpus.py", "declared_license": "original project pilot material",
                    "underlying_license": "original project pilot material", "usage_status": "approved",
                    "content_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                    "duplicate_cluster_id": family, "pipeline_version": "1",
                }
                record = {
                    "schema_version": "1.0.0", "record_id": record_id, "text": body, "content_type": "text",
                    "dataset_split": split, "domain_tags": [family], "language": "en", "provenance": provenance,
                }
                stream.write(json.dumps(record, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
