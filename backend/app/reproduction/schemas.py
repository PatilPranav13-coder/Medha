from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from app.agent.schemas import RunBounds, StrictModel


class PaperTarget(StrictModel):
    metric: str = Field(min_length=1, max_length=64)
    value: float = Field(ge=-1e18, le=1e18, allow_inf_nan=False)
    absolute_tolerance: float = Field(ge=0, le=1e12, allow_inf_nan=False)


def default_bounds() -> RunBounds:
    # Complete source reads for each mandatory check exceed the generic
    # eight-call default. These explicit limits remain under the same ledger.
    return RunBounds(max_steps=160, max_seconds=3600, max_tokens=120000,
                     max_cost_usd="1", max_output_tokens=4096,
                     max_tool_calls_per_tool=24, max_repairs=2)


class ReproductionCreate(StrictModel):
    project_id: str = Field(min_length=1, max_length=36)
    paper_document_id: str = Field(min_length=1, max_length=36)
    dataset_document_id: str = Field(min_length=1, max_length=36)
    passage_id: str = Field(min_length=1, max_length=36)
    quote: str = Field(min_length=1, max_length=2000)
    goal: str = Field(min_length=10, max_length=3000)
    method: Literal["csv_summary", "linear_regression"]
    column: str | None = Field(default=None, min_length=1, max_length=80)
    x_column: str | None = Field(default=None, min_length=1, max_length=80)
    y_column: str | None = Field(default=None, min_length=1, max_length=80)
    input_units: dict[str, str]
    target: PaperTarget
    profile_id: str = Field(min_length=1, max_length=80)
    bounds: RunBounds = Field(default_factory=default_bounds)

    @model_validator(mode="after")
    def selected_columns(self):
        if self.method == "csv_summary":
            if not self.column or self.x_column is not None or self.y_column is not None:
                raise ValueError("Select one column for descriptive statistics.")
            expected = {"column"}
        else:
            if not self.x_column or not self.y_column or self.column is not None:
                raise ValueError("Select predictor and response columns for regression.")
            expected = {"x_column", "y_column"}
        if set(self.input_units) != expected or any(
            not value.strip() or len(value) > 64 or value != value.strip()
            or any(ord(char) < 32 for char in value) for value in self.input_units.values()
        ):
            raise ValueError("Declare the selected columns' units; use 1 for dimensionless values.")
        return self
