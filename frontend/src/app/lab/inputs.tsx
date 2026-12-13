import styles from "./lab.module.css";

export type ToolId = "brayton_sweep" | "csv_summary" | "linear_regression" | "decay_ode" | "dc_resistor";
export const samples: Record<ToolId, { objective: string; hypothesis: string; protocol: string; inputs: Record<string, string | number> }> = {
  dc_resistor: {
    objective: "Calculate the voltage drop and power dissipated by a resistor.",
    hypothesis: "The resistor obeys Ohm’s law at steady DC.",
    protocol: "Enter two known quantities with units, solve for the others and check the voltage and power equations.",
    inputs: { first: "4.7 kΩ", second: "2 mA" },
  },
  brayton_sweep: {
    objective: "How does pressure ratio change ideal Brayton cycle efficiency?",
    hypothesis: "Ideal thermal efficiency rises with pressure ratio when gamma stays constant.",
    protocol: "Sweep pressure ratio between the selected limits. Check efficiency bounds and record the ideal-cycle assumptions.",
    inputs: { pressure_ratio_min: 2, pressure_ratio_max: 20, gamma: 1.4, points: 20 },
  },
  csv_summary: {
    objective: "Estimate the centre and spread of the measured values.",
    hypothesis: "The supplied observations have a stable mean; this needs representative, independent measurements.",
    protocol: "Review missing observations, compute descriptive statistics, and inspect the mean interval where sample size permits.",
    inputs: { column: "value", csv_text: "value\n12\n14\n13\n15\n11\n16\n14\n12" },
  },
  linear_regression: {
    objective: "Measure the linear association between x and y.",
    hypothesis: "The response increases approximately linearly with the predictor.",
    protocol: "Fit a line with an intercept. Inspect the observed values, fitted values, and residual error. Do not infer causation.",
    inputs: { x_column: "x", y_column: "y", csv_text: "x,y\n1,3.1\n2,4.8\n3,7.2\n4,8.9\n5,11.1" },
  },
  decay_ode: {
    objective: "Check a numerical decay simulation against its exact solution.",
    hypothesis: "The RK4 trajectory agrees with the analytic exponential within the stated tolerance.",
    protocol: "Solve dy/dt = −k y, calculate the analytic solution at every step, and compare the maximum absolute error.",
    inputs: { initial_value: 1, decay_rate: 0.5, duration: 10, steps: 100 },
  },
};

export function CalculationInputs({ toolId, inputs, setInputs }: {
  toolId: ToolId;
  inputs: Record<string, number | string>;
  setInputs: (next: Record<string, number | string>) => void;
}) {
  const numeric = (key: string, label: string, min: number, max: number, step: string | number = "any") => <label key={key}>{label}<input required type="number" min={min} max={max} step={step} value={inputs[key] ?? ""} onChange={(e) => setInputs({ ...inputs, [key]: e.target.value === "" ? "" : Number(e.target.value) })} /></label>;
  return <>
    {toolId === "dc_resistor" && <><p>Enter two different quantities using volts, amperes, ohms or watts.</p><div className={styles.numericGrid}>{["first", "second"].map((key) => <label key={key}>{key === "first" ? "First measurement with unit" : "Second measurement with unit"}<input required maxLength={64} value={inputs[key] ?? ""} onChange={(e) => setInputs({ ...inputs, [key]: e.target.value })} /></label>)}</div></>}
    {toolId === "brayton_sweep" && <div className={styles.numericGrid}>{numeric("pressure_ratio_min", "Minimum pressure ratio", 1, 100)}{numeric("pressure_ratio_max", "Maximum pressure ratio", 1, 100)}{numeric("gamma", "Heat-capacity ratio γ", 1.001, 2)}{numeric("points", "Sweep points", 2, 200, 1)}</div>}
    {toolId === "decay_ode" && <><div className={styles.numericGrid}>{numeric("initial_value", "Initial value", 0.000001, 1e9)}{numeric("decay_rate", "Decay rate k", 0.000001, 100)}{numeric("duration", "Duration", 0.000001, 10000)}{numeric("steps", "Integration steps", 4, 2000, 1)}</div><p className={styles.meta}>Use reciprocal units for time and k. Choose enough steps that k × duration / steps ≤ 0.5.</p></>}
  </>;
}
