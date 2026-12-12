"""Contract tests that do not require installing the optional native model stack."""

import asyncio

import pytest

from app.factory.web_proposal import CHECKS, WebPlanner, proposal


def test_generated_tasks_preserve_owner_brief_and_review_every_writer():
    brief = "A request containing /tmp/bogus and .env must never select either path."
    plan = proposal(brief, list(CHECKS))
    assert plan["prd"] == brief
    tasks = {t["role"]: t for t in plan["tasks"]}
    assert set(tasks) == {"database", "backend", "frontend", "security", "qa"}
    assert tasks["backend"]["dependencies"] == ["database"]
    assert tasks["frontend"]["dependencies"] == ["backend"]
    for role in ("qa", "security"):
        assert set(tasks[role]["dependencies"]) == {"database", "frontend", "backend"}
    paths = [p for t in tasks.values() for p in t["paths"]]
    assert len(paths) == len(set(paths)) == 7
    assert set(paths) == {
        "server.py",
        "store.py",
        "client.ts",
        "index.html",
        "tests/__init__.py",
        "tests/test_web.py",
        "tests/client.test.mjs",
    }
    assert len(tasks["qa"]["acceptance"]) == len(CHECKS)
    assert "database" not in {t["id"] for t in proposal(brief, ["search"])["tasks"]}


@pytest.mark.parametrize("features", [[], ["api", "api"], ["../private"], ["security"]])
def test_no_empty_unknown_or_duplicate_tags(features):
    with pytest.raises(ValueError):
        proposal("Create a site.", features)


@pytest.mark.parametrize(
    "change",
    [
        {"revision": 2},
        {"model": "explicit"},
        {"previous_plan": {"id": "old"}},
        {"feedback": "repair"},
        {"previous_verification": {"passed": False}},
        {"platforms": ["ios", "web"]},
        {"web_runtime": "auto"},
    ],
)
def test_planner_never_overrides_an_existing_target_or_repair(change):
    class NoModel:
        def predict(self, text, budget):
            pytest.fail("Unintended inference")

    with pytest.raises(ValueError, match="Only new"):
        asyncio.run(WebPlanner(NoModel())({"platforms": ["web"], "web_runtime": "typescript", "revision": 1, **change}))
