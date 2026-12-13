"""Run explicitly with the output directory of medha_local_llm.train_symbols."""
from dataclasses import replace
import json
import os
from pathlib import Path
import uuid
import zlib

from app.services import library_plugins
from .test_library import project_path


def test_symbol_round_trip_through_library(signed_in, monkeypatch):
    directory = Path(os.environ["MEDHA_SYMBOL_DIR"])
    report = json.loads((directory / "report.json").read_text())
    config = replace(library_plugins.settings, symbol_checkpoint=str(directory / "symbols.pt"),
                     symbol_sha256=report["sha256"])
    monkeypatch.setattr(library_plugins, "settings", config)
    project = project_path(signed_in)
    url = project + "/library"
    assert signed_in.post(url + "/plugins/symbols").status_code == 204
    assert any(p["id"] == "symbols" and p["available"] for p in signed_in.get(url + "/plugins").json())
    for name in ("process", "decision", "connector", "terminal", "data", "merge"):
        body = {"plugin": "symbols", "shape": name, "title": name, "request_id": str(uuid.uuid4())}
        made = signed_in.post(url + "/generate", json=body)
        assert made.status_code == 201
        png = signed_in.get(project + "/documents/" + made.json()["id"] + "/original").content
        assert png == (directory / (name + ".png")).read_bytes()
        # Our encoder emits one IDAT with filter 0 and 128 grayscale bytes per row.
        pixels = zlib.decompress(png.split(b"IDAT", 1)[1])
        assert len(pixels) == 128 * 129
        small = [round(sum(pixels[(y+j)*129+x+i+1] for i in range(4) for j in range(4)) / 16)
                 for y in range(0, 128, 4) for x in range(0, 128, 4)]
        assert signed_in.post(url + "/symbols/recognize", json={"pixels": small}).json() == {"symbol": name}
    monkeypatch.setattr(library_plugins, "settings", replace(config, symbol_sha256="0"*64))
    response = signed_in.post(url + "/symbols/recognize", json={"pixels": small})
    assert response.status_code == 503 and str(directory) not in response.text
