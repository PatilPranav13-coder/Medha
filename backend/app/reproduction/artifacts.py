"""Deterministic, escaped exports of an already verified reproduction workspace.

The publisher supplies owner-checked, complete worker receipts. This module does
not read host files, execute generated Python, contact a provider, or grant a
verified label from model prose. The interactive viewer uses reviewed rendering
code and independently calculated data; its browser interactions remain untested.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import re

from app.agent.service import content_hash
from app.agent.verify.offline import numeric_check
from app.agent.verify.types import VerificationContext
from app.gateway.security import redact_data
from app.reproduction.contracts import (
    compare_paper_target,
    numeric_arguments,
    source_binding,
    validate_contract,
    validate_result,
)
from app.studio.service import file_hash, validate_files
from app.workflows import tools as computations

EXPORT_PATHS = frozenset({"report.md", "plot.svg", "web/index.html", "reproduction-manifest.json"})
_CALL_KEYS = frozenset(
    {
        "id",
        "profile_id",
        "provider",
        "model",
        "task_type",
        "input_tokens",
        "output_tokens",
        "estimated_cost_usd",
        "reserved_tokens",
        "reserved_cost_usd",
        "latency_ms",
        "outcome",
        "accounting_quality",
        "created_at",
        "completed_at",
        "identity_source",
    }
)
_USAGE_KEYS = frozenset(
    {
        "tokens",
        "cost_usd",
        "reserved_tokens",
        "reserved_cost_usd",
        "input_tokens",
        "output_tokens",
        "unknown_usage_calls",
        "accounting_quality",
    }
)
_LIMITATIONS = (
    "The comparison concerns one selected dataset and an owner-declared paper target; "
    "it does not establish scientific truth or reproduce the entire paper.",
    "Exact citation checks establish source identity and quotation provenance, not support for every interpretation.",
    "Declared units are labels; no implicit unit conversion is performed.",
    "The numerical reference shares reviewed CSV normalization with the deterministic computation tool.",
    "The report, plot and browser viewer are produced after workspace execution. Browser interactions are unverified.",
    "Provider costs are estimates. Missing provider token measurements remain unknown; "
    "reservations are not measured usage.",
    "Each original call profile ID is recorded. Provider/model names reflect profile configuration at publication "
    "and may differ from the original call if an operator edited that profile.",
)
_APP_SCRIPT = """const control = document.getElementById('view-mode');
const panels = document.querySelectorAll('[data-panel]');
function selectView() {
  for (const panel of panels) panel.hidden = panel.dataset.panel !== control.value;
  document.getElementById('view-status').textContent = 'Showing ' + control.selectedOptions[0].textContent;
}
control.addEventListener('change', selectView);
selectView();
"""
_APP_STYLE = """*{box-sizing:border-box}
body{margin:0;background:#f3f5f7;color:#172832;font:16px/1.6 system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:40px 24px}
header{border-bottom:1px solid #ccd5db;padding-bottom:24px}
h1{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.2}h2{font-size:1.25rem}
.eyebrow{letter-spacing:.14em;font-size:.75rem;font-weight:700}
section{margin-top:24px;padding:24px;border:1px solid #d8e0e5;border-radius:12px;background:white}
.badge{display:inline-block;padding:4px 10px;background:#e1efed;border-radius:5px;font-size:.85rem}
.notice{border-left:4px solid #b56a22;padding-left:12px}
.muted{color:#4b5d68}.hash{font-size:.8rem;overflow-wrap:anywhere}
label{font-weight:600}
select{font:inherit;margin:8px 0 16px;padding:8px;border:1px solid #6d818f;
border-radius:5px;background:white;color:inherit}
svg{display:block;width:100%;height:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 12px;border-bottom:1px solid #dde4e8}
th{background:#edf2f5}.table-wrap{overflow-x:auto}
blockquote{border-left:3px solid #a8bac8;padding-left:16px;margin-left:0;white-space:pre-wrap;overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#155785}li{margin:6px 0}[hidden]{display:none!important}
:focus-visible{outline:3px solid #186ba0;outline-offset:3px}
@media print{body{background:white}main{padding:0}section{break-inside:avoid}}
"""


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"


def _escape(value) -> str:
    return html.escape(str(value), quote=True)


def _markdown(value) -> str:
    escaped = html.escape(str(value).replace("\r", " ").replace("\n", " "), quote=False)
    return re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", escaped)


def _number(value) -> str:
    if value is None:
        return "undefined"
    if type(value) is int:
        return str(value)
    if type(value) is float and math.isfinite(value):
        return format(value, ".10g")
    return str(value)


def _metadata(usage: dict, model_calls: list[dict]) -> tuple[dict, list[dict]]:
    if (
        not isinstance(usage, dict)
        or set(usage) - _USAGE_KEYS
        or not isinstance(model_calls, list)
        or not 1 <= len(model_calls) <= 200
    ):
        raise ValueError("invalid_artifact_accounting")
    for entry in [usage, *model_calls]:
        if not isinstance(entry, dict) or (entry is not usage and set(entry) - _CALL_KEYS):
            raise ValueError("invalid_artifact_accounting")
        for value in entry.values():
            if value is not None and (
                type(value) not in {str, int, float}
                or isinstance(value, str)
                and (len(value) > 2000 or "\x00" in value)
                or type(value) is float
                and not math.isfinite(value)
            ):
                raise ValueError("invalid_artifact_accounting")
    for call in model_calls:
        if any(not isinstance(call.get(key), str) or not call[key] for key in ("profile_id", "provider", "model")):
            raise ValueError("invalid_artifact_accounting")
        identity = call.get("identity_source", "profile_configuration_at_publication")
        if identity != "profile_configuration_at_publication":
            raise ValueError("invalid_artifact_accounting")
    values = {"usage": usage, "model_calls": model_calls}
    if redact_data(values) != values or len(_json(values).encode()) > 96_000:
        raise ValueError("invalid_artifact_accounting")
    safe = json.loads(_json(values))
    for call in safe["model_calls"]:
        call["identity_source"] = "profile_configuration_at_publication"
    return safe["usage"], safe["model_calls"]


def _verification(contract: dict, files: dict, verification: dict) -> dict:
    if not isinstance(verification, dict) or verification.get("status") != "verified":
        raise ValueError("unverified_reproduction")
    checks = verification.get("checks")
    if (
        not isinstance(checks, list)
        or not 1 <= len(checks) <= 20
        or any(not isinstance(check, dict) or check.get("status") != "pass" for check in checks)
        or not any(check.get("assurance") == "deterministic" for check in checks)
        or not {item["verifier"] for item in contract["required_criteria"]} <= {check.get("name") for check in checks}
    ):
        raise ValueError("unverified_reproduction")
    if not isinstance(verification.get("criteria_hash"), str) or not re.fullmatch(
        r"[a-f0-9]{64}", verification["criteria_hash"]
    ):
        raise ValueError("invalid_reproduction_evidence")
    revision = content_hash(files)
    reviews = [check for check in checks if check.get("name") == "code_review_check"]
    if not reviews or not any(
        isinstance(check.get("evidence"), dict)
        and isinstance(check["evidence"].get("binding"), dict)
        and check["evidence"]["binding"].get("input_sha256") == revision
        and check["evidence"]["binding"].get("output_sha256") == revision
        for check in reviews
    ):
        raise ValueError("stale_reproduction_evidence")
    if redact_data(verification) != verification or len(_json(verification).encode()) > 128 * 1024:
        raise ValueError("invalid_reproduction_evidence")
    return json.loads(_json(verification))


def _comparison(contract: dict, result: dict) -> dict:
    return {**compare_paper_target(contract, result), "target_authority": "owner_declared"}


def _series(contract: dict, computed: dict) -> tuple[list[dict], bool]:
    if contract["method"] == "linear_regression":
        return [
            {**row, "observation": index + 1, "residual": row["y"] - row["fitted"]}
            for index, row in enumerate(computed["series"])
        ], computed["series_truncated"]
    rows, _missing, _total = computations.numeric_rows(contract["inputs"], [contract["inputs"]["column"]])
    return [{"observation": index + 1, "value": row[0]} for index, row in enumerate(rows[:200])], len(rows) > 200


def _plot(result: dict, *, residual=False) -> str:
    regression = result["method"] == "linear_regression"
    series = result["series"]
    points = [
        (row["x"], row["residual"] if residual else row["y"]) if regression else (row["observation"], row["value"])
        for row in series
    ]
    x_label = result["axis_labels"]["x"]
    y_label = ("Residual (" + result["units"]["intercept"] + ")") if residual else result["axis_labels"]["y"]
    title = (
        "Regression residuals"
        if residual
        else "Selected data and fitted line"
        if regression
        else "Selected observations and mean"
    )
    prefix = "residual-chart" if residual else "data-chart"
    xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
    ys = [y for _, y in points]
    if residual:
        ys.append(0.0)
    elif regression:
        ys.extend(row["fitted"] for row in series)
    else:
        ys.append(result["metrics"]["mean"])
    ymin, ymax = min(ys), max(ys)
    xpad = (xmax - xmin) * 0.05 or max(abs(xmin) * 0.05, 1.0)
    ypad = (ymax - ymin) * 0.08 or max(abs(ymin) * 0.05, 1.0)
    xmin, xmax, ymin, ymax = xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad

    def px(value):
        return 82 + 610 * (value - xmin) / (xmax - xmin)

    def py(value):
        return 330 - 270 * (value - ymin) / (ymax - ymin)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" role="img" '
        f'aria-labelledby="{prefix}-title {prefix}-description">',
        f'<title id="{prefix}-title">{_escape(title)}</title>',
        f'<desc id="{prefix}-description">Trusted plot of at most 200 complete observations from the pinned CSV. '
        "All reported metrics use the complete selected dataset.</desc>",
        '<rect width="760" height="420" fill="#ffffff"/>',
        f'<text x="82" y="30" fill="#172832" font-family="sans-serif" font-size="17">{_escape(title)}</text>',
        '<path d="M82 60V330H692" fill="none" stroke="#536c7d"/>',
    ]
    for index in range(5):
        x = xmin + (xmax - xmin) * index / 4
        y = ymin + (ymax - ymin) * index / 4
        parts += [
            f'<text x="{px(x):.3f}" y="351" text-anchor="middle" font-family="sans-serif" '
            f'font-size="12" fill="#425666">{_escape(_number(x))}</text>',
            f'<text x="74" y="{py(y) + 4:.3f}" text-anchor="end" font-family="sans-serif" '
            f'font-size="12" fill="#425666">{_escape(_number(y))}</text>',
        ]
    if residual:
        line = ((xmin, 0.0), (xmax, 0.0))
    elif regression:
        first, last = min(series, key=lambda row: row["x"]), max(series, key=lambda row: row["x"])
        line = ((first["x"], first["fitted"]), (last["x"], last["fitted"]))
    else:
        line = ((xmin, result["metrics"]["mean"]), (xmax, result["metrics"]["mean"]))
    parts.append(
        f'<line x1="{px(line[0][0]):.3f}" y1="{py(line[0][1]):.3f}" '
        f'x2="{px(line[1][0]):.3f}" y2="{py(line[1][1]):.3f}" stroke="#b66426" stroke-width="2.5"/>'
    )
    for x, y in points:
        parts.append(
            f'<circle cx="{px(x):.3f}" cy="{py(y):.3f}" r="3.5" fill="#226b86" fill-opacity=".8">'
            f'<title>{_escape(_number(x))}, {_escape(_number(y))}</title></circle>'
        )
    parts += [
        f'<text x="387" y="390" text-anchor="middle" font-family="sans-serif" font-size="14">{_escape(x_label)}</text>',
        '<text transform="translate(20 195) rotate(-90)" text-anchor="middle" '
        f'font-family="sans-serif" font-size="14">{_escape(y_label)}</text>',
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def _metric_rows(result: dict) -> str:
    return "".join(
        f'<tr><th scope="row">{_escape(key.replace("_", " "))}</th><td>{_escape(_number(value))}</td>'
        f'<td>{_escape(result["units"][key])}</td></tr>'
        for key, value in result["metrics"].items()
    )


def _viewer(contract: dict, result: dict, plot: str, verification: dict, run_id: str) -> str:
    regression = result["method"] == "linear_regression"
    additional = (
        '<option value="residual">Residuals</option>'
        if regression
        else '<option value="metrics">Metric details</option>'
    )
    metric_table = (
        '<div class="table-wrap"><table><thead><tr><th>Metric</th><th>Value</th><th>Unit</th></tr></thead><tbody>'
        + _metric_rows(result)
        + "</tbody></table></div>"
    )
    extra_panel = (
        f'<div data-panel="residual" hidden>{_plot(result, residual=True)}</div>'
        if regression
        else f'<div data-panel="metrics" hidden>{metric_table}</div>'
    )
    columns = ("observation", "x", "y", "fitted", "residual") if regression else ("observation", "value")
    table_head = "".join(f'<th scope="col">{_escape(name.title())}</th>' for name in columns)
    table_rows = "".join(
        "<tr>" + "".join(f"<td>{_escape(_number(row[name]))}</td>" for name in columns) + "</tr>"
        for row in result["series"]
    )
    assumptions = "".join(f"<li>{_escape(item)}</li>" for item in result["assumptions"])
    unresolved = "".join(f"<li>{_escape(item)}</li>" for item in result["unresolved"])
    if not unresolved:
        unresolved = ("<li>The generated analysis listed no additional unresolved issues. "
                      "Scientific limitations still apply.</li>")
    checks = "".join(
        f"<li>{_escape(check['name'])}: {_escape(check['status'])} — {_escape(check.get('summary', ''))}</li>"
        for check in verification["checks"]
    )
    comparison = result["comparison"]
    script_hash = base64.b64encode(hashlib.sha256(_APP_SCRIPT.encode()).digest()).decode("ascii")
    policy = (
        "default-src 'none'; script-src 'sha256-" + script_hash + "'; style-src 'unsafe-inline'; "
        "connect-src 'none'; img-src 'none'; font-src 'none'; frame-src 'none'; object-src 'none'; "
        "base-uri 'none'; form-action 'none'"
    )
    truncated_notice = (
        "The display is limited to the first 200 complete observations. " if result["series_truncated"] else ""
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<meta http-equiv="Content-Security-Policy" content="{_escape(policy)}">'
        f'<title>Medha reproduction result</title><style>{_APP_STYLE}</style></head><body><main>'
        '<header><p class="eyebrow">MEDHA · RESEARCH REPRODUCTION</p><h1>A checked computation, with its evidence</h1>'
        '<span class="badge">Analysis workspace checks passed</span>'
        f"<p>{_escape(contract['paper']['filename'])} · {_escape(contract['dataset']['filename'])}</p>"
        '<p class="notice">This local viewer displays results from the exported analysis.py. '
        'Its browser interactions are unverified. '
        "No code generation, computation service or network connection runs in this page.</p></header>"
        f'<section aria-labelledby="comparison"><h2 id="comparison">Paper target: {_escape(comparison["status"])}</h2>'
        f"<p>{_escape(comparison['metric'])}: observed {_escape(_number(comparison['observed']))} "
        f"{_escape(comparison['unit'])}; owner-declared target {_escape(_number(comparison['target']))}; "
        f"absolute tolerance {_escape(_number(comparison['absolute_tolerance']))}.</p>"
        '<p class="muted">Agreement concerns the selected dataset and target. '
        'It does not establish the paper’s validity or reproduce all its findings.</p></section>'
        '<section aria-labelledby="data-view"><h2 id="data-view">Inspect the selected data</h2>'
        '<label for="view-mode">View</label><br><select id="view-mode"><option value="fit">'
        f'{"Fit and data" if regression else "Observations and mean"}</option>'
        f'{additional}<option value="table">Data table</option></select>'
        '<p id="view-status" class="muted" aria-live="polite"></p>'
        f'<div data-panel="fit">{plot}</div>{extra_panel}<div data-panel="table" hidden>'
        f'<div class="table-wrap"><table><thead><tr>{table_head}</tr></thead>'
        f'<tbody>{table_rows}</tbody></table></div></div>'
        f'<p class="muted">Displayed observations: {len(result["series"])}. '
        f'{truncated_notice}Metrics use all complete selected rows.</p>'
        '<noscript><p>JavaScript is disabled; the default plot remains available. '
        'Full metrics and data provenance are in the report and source bundle.</p></noscript></section>'
        f'<section><h2>Verified metric values</h2>{metric_table}</section>'
        '<section><h2>Source quotation</h2>'
        f'<blockquote>{_escape(contract["paper"]["quote"])}</blockquote>'
        f'<p class="hash">Passage SHA-256: {_escape(contract["paper"]["passage_sha256"])}</p>'
        f'<h2>Generated interpretation</h2><pre>{_escape(result["text"])}</pre></section>'
        f"<section><h2>Assumptions</h2><ul>{assumptions}</ul><h2>Unresolved issues</h2><ul>{unresolved}</ul></section>"
        f'<section><h2>Stored checks</h2><ul>{checks}</ul><p class="hash">Run: {_escape(run_id)}<br>'
        f'Contract: {_escape(contract["binding_sha256"])}</p>'
        '<p><a href="../report.md">Read the exported report</a> · '
        '<a href="../reproduction-manifest.json">Inspect the manifest</a> · '
        '<a href="../analysis.py">Inspect the tested analysis source</a></p></section>'
        f"</main><script>{_APP_SCRIPT}</script></body></html>\n"
    )


def _report(contract, result, verification, usage, model_calls, run_id, tested_files) -> str:
    comparison = result["comparison"]
    parts = [
        "# Medha paper and dataset reproduction",
        "",
        "## Outcome",
        "",
        "The analysis workspace passed the stored acceptance checks. Browser interactions are unverified.",
        "",
        f"Paper target comparison: **{comparison['status']}**. "
        "This is an owner-declared target for the selected dataset, "
        "not a conclusion about scientific truth.",
        "",
        f"- Method: {_markdown(contract['method'])}",
        f"- Target metric: {_markdown(comparison['metric'])}",
        f"- Observed: {_markdown(_number(comparison['observed']))} {_markdown(comparison['unit'])}",
        f"- Owner-declared target: {_markdown(_number(comparison['target']))}",
        f"- Absolute tolerance: {_markdown(_number(comparison['absolute_tolerance']))}",
        f"- Absolute difference: {_markdown(_number(comparison['difference']))}",
        "",
        "## Verified metrics",
        "",
        "| Metric | Value | Unit |",
        "| --- | --- | --- |",
    ]
    parts += [
        f"| {_markdown(key)} | {_markdown(_number(value))} | {_markdown(result['units'][key])} |"
        for key, value in result["metrics"].items()
    ]
    parts += [
        "",
        "## Sources and provenance",
        "",
        f"Paper: {_markdown(contract['paper']['filename'])}; document {_markdown(contract['paper']['document_id'])}; "
        f"page {_markdown(contract['paper'].get('page') or 'unavailable')}.",
        f"Original paper SHA-256: {contract['paper']['sha256']}",
        f"Passage ID: {_markdown(contract['paper']['passage_id'])}",
        f"Passage SHA-256: {contract['paper']['passage_sha256']}",
        "",
        "Selected exact quotation:",
        "",
    ]
    parts += ["> " + _markdown(line) for line in contract["paper"]["quote"].splitlines()]
    parts += ["", "Preserved passage:", ""]
    parts += ["> " + _markdown(line) for line in contract["paper"]["passage"].splitlines()]
    parts += [
        "",
        f"Dataset: {_markdown(contract['dataset']['filename'])}; "
        f"document {_markdown(contract['dataset']['document_id'])}.",
        f"Original dataset SHA-256: {contract['dataset']['sha256']}",
        f"Analysis text SHA-256: {contract['dataset']['text_sha256']}",
        f"Source binding SHA-256: {source_binding(contract)['sha256']}",
        f"Contract SHA-256: {contract['binding_sha256']}",
        "",
        "## Generated interpretation",
        "",
        _markdown(result["text"]),
        "",
        "## Assumptions",
        "",
    ]
    parts += ["- " + _markdown(item) for item in result["assumptions"]]
    parts += ["", "## Unresolved issues", ""]
    parts += ["- " + _markdown(item) for item in result["unresolved"]] or [
        "The generated analysis listed no additional unresolved issues. The limitations below still apply."
    ]
    parts += [
        "",
        "## Recorded verification",
        "",
        f"Run: {_markdown(run_id)}",
        f"Approved criteria SHA-256: {verification['criteria_hash']}",
        "",
    ]
    for check in verification["checks"]:
        parts += [
            f"- **{_markdown(check['name'])}: {_markdown(check['status'])}** — {_markdown(check.get('summary', ''))}",
            f"  Record: {_markdown(check.get('id', 'unavailable'))}; "
            f"code: {_markdown(check.get('code', 'unavailable'))}.",
        ]
    parts += [
        "",
        "## Model and accounting record",
        "",
        "Costs below are estimates. Missing token values are unknown; outstanding reservations are not measured usage.",
        "Original call profile IDs come from the ledger. "
        "Provider/model names are the profile configuration at publication; "
        "they may have changed since a call if an operator edited its profile.",
        "",
        "| Provider configuration | Model configuration / call profile | Input tokens | Output tokens | "
        "Estimated USD | Outcome / accounting |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for call in model_calls:
        parts.append(
            f"| {_markdown(call['provider'])} | {_markdown(call['model'])} / {_markdown(call['profile_id'])} | "
            f"{_markdown(call.get('input_tokens') if call.get('input_tokens') is not None else 'unknown')} | "
            f"{_markdown(call.get('output_tokens') if call.get('output_tokens') is not None else 'unknown')} | "
            f"{_markdown(call.get('estimated_cost_usd', 'unknown'))} | {_markdown(call.get('outcome', 'unknown'))} / "
            f"{_markdown(call.get('accounting_quality', 'unknown'))} |"
        )
    parts += [
        "",
        *[f"- {_markdown(key)}: {_markdown(value)}" for key, value in sorted(usage.items())],
        "",
        "## Tested source files",
        "",
        "The following hashes describe the workspace that passed its checks. "
        "Report, plot and viewer files were rendered afterwards.",
        "",
        "| File | SHA-256 |",
        "| --- | --- |",
    ]
    parts += [f"| {_markdown(path)} | {digest} |" for path, digest in sorted(tested_files.items())]
    parts += ["", "## Limitations", ""]
    parts += ["- " + _markdown(item) for item in result["limitations"]]
    parts += [
        "",
        "## Run and inspect locally",
        "",
        "The exported analysis reads the pinned CSV and configuration from its working directory. "
        "Use the approved sandbox environment recorded in the verification evidence "
        "to rerun analysis.py and the fixed test suite. "
        "No packages are installed at runtime.",
        "",
        "Open web/index.html for the read-only local viewer. "
        "The trusted plot shows at most 200 complete observations; metrics use the full selected dataset. "
        "The reproduction manifest includes the full verification and accounting snapshots "
        "and hashes every other file in the bundle.",
    ]
    return "\n".join(parts) + "\n"


def build_artifacts(
    contract: dict, files: dict[str, str], *, run_id: str, verification: dict, usage: dict, model_calls: list[dict]
) -> dict:
    """Build bounded exports from trusted receipts, retaining all stated limits."""
    contract = validate_contract(contract)
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
        raise ValueError("invalid_reproduction_run")
    validate_files(files)
    if set(files) & EXPORT_PATHS or "analysis.py" not in files or "result.json" not in files:
        raise ValueError("invalid_reproduction_workspace")
    if any(files.get(path) != value for path, value in contract["seed_files"].items()):
        raise ValueError("reproduction_seed_changed")
    verification = _verification(contract, files, verification)
    usage, model_calls = _metadata(usage, model_calls)
    result = validate_result(contract, files["result.json"])
    context = VerificationContext(
        candidate="",
        user_id="artifact-publisher",
        run_id=run_id,
        project_id=None,
        criteria_hash=verification["criteria_hash"],
        candidate_hash=content_hash(""),
        workspace_hash=content_hash(files),
        files={"result.json": files["result.json"]},
        file_hashes={"result.json": file_hash(files["result.json"])},
    )
    numerical = numeric_check(context, numeric_arguments(contract))
    if numerical.status != "pass":
        raise ValueError("reproduction_numeric_mismatch")
    computed = computations.execute(contract["method"], contract["inputs"])
    series, truncated = _series(contract, computed)
    regression = contract["method"] == "linear_regression"
    axes = (
        {
            "x": f"{contract['inputs']['x_column']} ({contract['input_units']['x_column']})",
            "y": f"{contract['inputs']['y_column']} ({contract['input_units']['y_column']})",
        }
        if regression
        else {"x": "Complete observation", "y": f"{contract['inputs']['column']} ({contract['input_units']['column']})"}
    )
    result = {
        **result,
        "series": series,
        "series_truncated": truncated,
        "axis_labels": axes,
        "comparison": _comparison(contract, result),
        "limitations": list(
            dict.fromkeys([*_LIMITATIONS, *computed.get("warnings", []), *verification.get("limitations", [])])
        ),
        "verification_scope": "approved_computation_and_source_checks",
        "browser_interaction": "unverified",
    }
    tested = {path: file_hash(text) for path, text in sorted(files.items())}
    plot = _plot(result)
    application = _viewer(contract, result, plot, verification, run_id)
    report = _report(contract, result, verification, usage, model_calls, run_id, tested)
    exported = {**files, "report.md": report, "plot.svg": plot, "web/index.html": application}
    manifest = {
        "schema_version": 1,
        "format": "medha_reproduction_bundle_v1",
        "run_id": run_id,
        "method": contract["method"],
        "contract_sha256": contract["binding_sha256"],
        "source_binding": source_binding(contract),
        "workspace_sha256": content_hash(files),
        "sources": {"paper": contract["paper"], "dataset": contract["dataset"]},
        "method_inputs": {key: value for key, value in contract["inputs"].items() if key != "csv_text"},
        "input_units": contract["input_units"],
        "paper_target": contract["target"],
        "comparison": result["comparison"],
        "assumptions": result["assumptions"],
        "unresolved": result["unresolved"],
        "verification": verification,
        "usage": usage,
        "model_calls": model_calls,
        "tested_files": tested,
        "browser_interaction": "unverified",
        "limitations": result["limitations"],
        "files": {
            path: {"sha256": file_hash(text), "bytes": len(text.encode("utf-8"))}
            for path, text in sorted(exported.items())
        },
    }
    manifest["manifest_sha256"] = content_hash(manifest)
    exported["reproduction-manifest.json"] = _json(manifest)
    validate_files(exported)
    proof = {
        "run_id": run_id,
        "contract_sha256": contract["binding_sha256"],
        "workspace_sha256": content_hash(files),
        "tested_files": tested,
        "verification": verification,
        "browser_interaction": "unverified",
    }
    return {
        "report_markdown": report,
        "plot_svg": plot,
        "application_html": application,
        "result": result,
        "files": exported,
        "manifest": manifest,
        "studio_proof": proof,
    }
