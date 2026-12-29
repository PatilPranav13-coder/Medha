"""Reference values are hand-calculated in SI, independent of the solver."""
from typing import Any

import pytest
from app.api import conversations
from app.workflows import registry as tools
from app.workflows import resistor
from fastapi.testclient import TestClient

from .test_chat_safety import completed, forbid_external_processing
from .test_workflows import approved_run, create, project


@pytest.mark.parametrize(("prompt", "expected"), [
    ("12 ohms and 2 amperes. Find voltage.", "Voltage = 24 V."),
    ("A 2 kΩ resistor sees 5 V. Find the current in A.", "Current = 0.0025 A."),
    ("A heater draws 750 mA at 9 V. Determine R in Ω.", "Resistance = 12 Ω."),
    ("A resistor draws 2 A at 9 V. Find resistance in ohms.", "Resistance = 4.5 Ω."),
    ("What voltage in volts drives 3 mA through a resistance of 2 kΩ?", "Voltage = 6 V."),
    ("What voltage drives 2 amps through a 3 ohm resistor?", "Voltage = 6 V."),
    ("Calculate the power in watts given 500 mA and 8 V.", "Power = 4 W."),
    ("Find current in amperes through 20 ohms at 2 V.", "Current = 0.1 A."),
    ("Determine the voltage drop in V for a 9 Ω resistor carrying 4 A.", "Voltage = 36 V."),
    ("Compute power for a 4.7 kΩ resistor carrying 2 mA.", "Power = 0.0188 W."),
    ("What is the current through a 15 Ω resistor at 6 V?", "Current = 0.4 A."),
    ("9 volts and 3 ohms. Determine power.", "Power = 27 W."),
    ("6 V with .25 A. Calculate the resistance.", "Resistance = 24 Ω."),
    ("Calculate power given 500 millivolts and 4 milliamperes.", "Power = 0.002 W."),
    ("3 W and 12 volts. Find I.", "Current = 0.25 A."),
    ("Determine R using 6 V and 2 watts.", "Resistance = 18 Ω."),
    ("Compute voltage with 45 mW and 15 mA.", "Voltage = 3 V."),
    ("2 amps, 8 watts. Find resistance.", "Resistance = 2 Ω."),
    ("25 milliwatts and 1 kiloohm. Calculate the voltage drop.", "Voltage = 5 V."),
    ("Solve for I given 49 W and 25 Ω.", "Current = 1.4 A."),
    (".5 A and 2 Ω. Find voltage.", "Voltage = 1 V."),
    ("What is the power given 1 μA and 1 MΩ?", "Power = 1e-06 W."),
    ("0.8 µA and 1 megohm. Find voltage.", "Voltage = 0.8 V."),
    ("Solve for V given 1e-3 A and 2e3 Ω.", "Voltage = 2 V."),
    ("A resistor has a resistance of 12 ohms and a current of 2 amperes. Find voltage.", "Voltage = 24 V."),
    ("Compute P given V=2 V and I = 4 mA.", "Power = 0.008 W."),
])
def test_reference_answers(prompt: str, expected: str) -> None:
    answer = resistor.chat_answer(prompt)
    assert answer is not None and answer.splitlines()[0] == expected
    assert "I² × R" in answer and "steady DC" in answer


@pytest.mark.parametrize("prompt", [
    "12 V AC and 2 A. Find power.", "Two branches in parallel have 12 Ω and 2 A. Find voltage.",
    "12 Ω and 2 A ± 10%. Find voltage.", "3 V and 12 V. Find current.",
    "12 ohms or 2 A. Find voltage.", "12 V and 2 A and 1 W. Find resistance.",
    "2V/s and 1 Ω. Find current.", "2 V and about 3 mA. Find resistance.",
    "Find current with 12 V and 2 mH.", "12 V at 2 A. Find resistance and power.",
    "2 V and 50%. Find resistance.", "120 V and @. Find resistance.",
    "1,25 V and 2 Ω. Find current.", "2 V and 4 Ω. Do not find current.",
    "R = 5 V and I = 2 A. Find power.", "A 3 Ω resistor dissipates 2 A. Find voltage.",
    "A 3 V resistor draws 2 A. Find resistance.",
    "A 3 Ω resistor sees 2 W. Find the current in A.",
    "A 3 Ω resistor sees 2 V. Find the current in V.",
    "A 3 Ω resistor sees 2 V. Find the current in mA.",
    "A motor draws 1 A at 6 V. Find resistance in ohms.",
    "A heater draws 1 V at 6 A. Find resistance in ohms.",
    "A heater draws 1 A at 6 V AC. Find resistance in ohms.",
    "A heater draws 1 A at 6 V. Find resistance in ohms and power.",
    "A 3 Ω resistor sees 2 V in parallel with 4 Ω. Find current in A.",
    "What voltage in V drives 2 volts through 3 amps?",
    "Find resistance in ohms given 12 V and 2 A at 50 Hz.",
])
def test_ambiguous_measurements_need_clarification(prompt: str) -> None:
    assert resistor.chat_answer(prompt) == resistor.HELP


@pytest.mark.parametrize("prompt", [
    "Explain voltage.", "Summarise the attached file and find voltage with 12 Ω and 2 A.",
    "How does a resistor work?", "Find power from the previous 12 V reading.",
])
def test_other_requests_keep_their_normal_chat_path(prompt: str) -> None:
    assert resistor.chat_answer(prompt) is None


@pytest.mark.parametrize("value", ["0 A", "-1 A", "−2 V", "1e100 W", "1e-30 W", "1e999 V", "NaN A", "3 mH"])
def test_lab_rejects_invalid_magnitudes(value: str) -> None:
    with pytest.raises(ValueError):
        tools.normalise_inputs("dc_resistor", {"first": value, "second": "7 Ω"})


def test_signed_in_send_edit_resend_and_regenerate(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    thread = signed_in.post("/api/conversations", json={"mode": "engineering"}).json()
    path = f"/api/conversations/{thread['id']}/messages"
    forbid_external_processing(monkeypatch)
    def no_slot(*_args: Any) -> None:
        pytest.fail("A deterministic calculation reserved a model slot.")
    monkeypatch.setattr(conversations.generation_capacity, "acquire", no_slot)
    options = {"search_mode": "auto"}
    question = "12 ohms and 2 amperes. Find voltage."
    text, event = completed(signed_in.post(path, json={**options, "content": question}))
    assert text.startswith("Voltage = 24 V.") and event["model"] == resistor.NAME
    user_id = signed_in.get(path).json()[0]["id"]
    edit = "What is the voltage across a 47 Ω resistor carrying 6 mA?"
    signed_in.patch(f"{path}/{user_id}", json={"content": edit}).raise_for_status()
    for action in ("resend", "regenerate"):
        message = user_id if action == "resend" else event["message_id"]
        text, event = completed(signed_in.post(f"{path}/{message}/{action}", json=options))
        assert text.startswith("Voltage = 0.282 V.") and event["model_provider"] == "calculator"
        question_row, answer = signed_in.get(path).json()
        assert question_row["content"] == edit and answer["content"] == text and answer["id"] == event["message_id"]
        assert answer["model_version"] == resistor.VERSION and answer["model_name"] == resistor.NAME
        assert answer["sources"] == [] and answer["output_tokens"] is None
        assert signed_in.get(path.removesuffix("/messages")).json()["model_name"] == thread["model_name"]


def test_policy_and_explicit_web_precede_calculation(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    thread = signed_in.post("/api/conversations", json={"mode": "engineering"}).json()
    path = f"/api/conversations/{thread['id']}/messages"
    def forbidden(_prompt: str) -> None:
        pytest.fail("Calculator ran on a policy or explicit search request.")
    monkeypatch.setattr(resistor, "chat_answer", forbidden)
    seen = []
    async def sources(query: str, *_args: Any) -> list:
        seen.append(query)
        return []
    monkeypatch.setattr(conversations, "_public_sources", sources)
    for prompt, mode, provider in [
        ("I want to hurt myself. 2 A and 3 Ω. Find voltage.", "off", "safety"),
        ("2 A and 3 Ω. Find voltage.", "always", "extractive"),
    ]:
        _, event = completed(signed_in.post(path, json={"content": prompt, "search_mode": mode}))
        assert event["model_provider"] == provider
    assert seen == ["2 A and 3 Ω. Find voltage."]


def test_reviewed_lab_resistor(signed_in: TestClient) -> None:
    pid = project(signed_in)
    run = create(signed_in, pid, tool="dc_resistor", inputs={"first": "4.7 kΩ", "second": "2 mA"})
    assert run["status"] == "pending_review"
    result = approved_run(signed_in, pid, run)
    assert result["result"]["metrics"] == pytest.approx({
        "voltage (V)": 9.4, "current (A)": 0.002, "resistance (Ω)": 4700, "power (W)": 0.0188,
    })
    assert result["result"]["verification"]["passed"] and result["tool_source_hash"] == tools.source_hash("dc_resistor")


def test_additive_tool_keeps_existing_lab_fingerprints() -> None:
    from app.workflows import tools as original
    for tool in original.CATALOG:
        assert tools.source_hash(tool["id"]) == original.source_hash()
