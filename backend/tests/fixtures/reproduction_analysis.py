"""Reviewed correct fixture for sandbox tests; never executed by the web API."""
import csv
import io
import json
import math
from pathlib import Path
import statistics


def analyze(config, data):
    headers, *raw = csv.reader(io.StringIO(data.lstrip("\ufeff")), strict=True)
    headers = [value.strip() for value in headers]
    columns = config["columns"]
    selected = ([columns["column"]] if config["method"] == "csv_summary"
                else [columns["x_column"], columns["y_column"]])
    indexes = [headers.index(column) for column in selected]
    values, missing, total = [], 0, 0
    for row in raw:
        if not row or all(not value.strip() for value in row):
            continue
        total += 1
        cells = [row[index].strip() for index in indexes]
        if any(not cell for cell in cells):
            missing += 1
        else:
            values.append([float(cell) for cell in cells])
    count = len(values)
    metrics = {"count": count, "missing_rows": missing, "total_rows": total}
    if config["method"] == "csv_summary":
        selected = [row[0] for row in values]
        sd = statistics.stdev(selected) if count > 1 else None
        metrics.update(mean=statistics.mean(selected), median=statistics.median(selected),
                       minimum=min(selected), maximum=max(selected), sample_standard_deviation=sd,
                       standard_error=sd / math.sqrt(count) if sd is not None else None)
    else:
        x, y = [row[0] for row in values], [row[1] for row in values]
        xm, ym = statistics.mean(x), statistics.mean(y)
        slope = math.fsum((xi - xm) * (yi - ym) for xi, yi in values) / math.fsum((xi - xm) ** 2 for xi in x)
        intercept = ym - slope * xm
        residual = math.fsum((yi - intercept - slope * xi) ** 2 for xi, yi in values)
        variation = math.fsum((yi - ym) ** 2 for yi in y)
        metrics.update(slope=slope, intercept=intercept, r_squared=1 - residual / variation if variation else None,
                       residual_rmse=math.sqrt(residual / count),
                       residual_standard_error=math.sqrt(residual / (count - 2)))
    paper = config["paper"]
    return {"schema_version": 1, "method": config["method"], "source_binding": config["source_binding"],
            "metrics": metrics, "units": config["expected_units"],
            "text": f'The selected paper states: "{paper["quote"]}" [cite:{paper["passage_id"]}]. '
                    'The calculation uses the selected dataset; scientific reproduction needs methods review.',
            "citations": [{"passage_id": paper["passage_id"], "quote": paper["quote"],
                           "source_sha256": paper["sha256"], "passage_sha256": paper["passage_sha256"]}],
            "assumptions": ["Selected numeric columns use the declared units; incomplete rows are excluded."],
            "unresolved": ["Dataset representativeness and the original study methodology need human review."]}


def main():
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    result = analyze(config, Path("data.csv").read_text(encoding="utf-8"))
    Path("result.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
