export type System = "pendulum" | "spring" | "wave";

// SI units. The pendulum starts at 10 degrees and uses the small-angle approximation.
export function oscillator(system: System, parameter: number, seconds: number) {
  const omega = system === "pendulum" ? Math.sqrt(9.81 / parameter)
    : system === "spring" ? Math.sqrt(parameter / 1) : 2 * Math.PI * parameter;
  const phase = seconds * omega;
  return { omega, period: 2 * Math.PI / omega, phase, amplitude: Math.cos(phase) };
}

export const examples = {
  pendulum: { title: "Simple pendulum", label: "Length (m)", low: 0.3, high: 3, step: 0.1, initial: 1,
    formula: "T ≈ 2π √(L / g)", note: "10° release · g = 9.81 m/s² · Small angles, no drag" },
  spring: { title: "Mass on a spring", label: "Stiffness (N/m)", low: 2, high: 50, step: 1, initial: 16,
    formula: "T = 2π √(m / k)", note: "1 kg mass · 0.2 m amplitude · No damping" },
  wave: { title: "Traveling wave", label: "Frequency (Hz)", low: 0.2, high: 3, step: 0.1, initial: 1,
    formula: "λ = v / f", note: "Wave speed 2 m/s · Distance shown 4 m · Ideal medium" },
};

export function draw(canvas: HTMLCanvasElement, system: System, value: number, time: number, title: string) {
  const ctx = canvas.getContext("2d")!;
  const { phase, period, amplitude } = oscillator(system, value, time);
  const meta = examples[system];
  const gradient = ctx.createLinearGradient(0, 0, 1000, 600);
  gradient.addColorStop(0, "#0a1f34");
  gradient.addColorStop(1, "#133b4b");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 1000, 600);
  ctx.fillStyle = "#88ebcc";
  ctx.font = "bold 17px sans-serif";
  ctx.fillText("MEDHA     /     PHYSICS", 48, 54);
  ctx.fillStyle = "#f4f8ff";
  ctx.font = "bold 37px sans-serif";
  ctx.fillText(title.trim() || meta.title, 48, 108, 655);
  ctx.font = "22px monospace";
  ctx.fillText(meta.formula, 730, 102);
  function line(points: number[][], color: string, width: number) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.stroke();
  }
  for (let x = 50; x <= 950; x += 30) {
    for (let y = 150; y <= 455; y += 30) {
      ctx.fillStyle = "#ffffff30"; ctx.fillRect(x, y, 2, 2);
    }
  }
  function dot(x: number, y: number, r: number) {
    const glow = ctx.createRadialGradient(x-r/3, y-r/3, 0, x, y, r);
    glow.addColorStop(0, "#fff7cd"); glow.addColorStop(1, "#ffac57");
    ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(x, y, r, 0, 2*Math.PI); ctx.fill();
  }
  if (system === "wave") {
    const y = (x: number) => 300 + 95*Math.cos(2*Math.PI*value*(x-50)/450 - phase);
    line([[50, 300], [950, 300]], "#82cbb577", 2);
    line(Array.from({ length: 901 }, (_, i) => [50+i, y(50+i)]), "#82eaca", 5);
    dot(500, y(500), 12);
  } else {
    const x = 250;
    line([[155, 160], [345, 160]], "#d7f4ff", 6);
    if (system === "pendulum") {
      const angle = Math.PI/18 * amplitude;
      const length = 135 + 40*value;
      const point = [x + length*Math.sin(angle), 160 + length*Math.cos(angle)];
      line([[x, 160], point], "#a2f5df", 4);
      dot(point[0], point[1], 19);
      dot(x, 160, 7);
    } else {
      const height = 170 + 78*amplitude;
      line(Array.from({length: 21}, (_, i) => [x + (i === 0 || i === 20 ? 0 : i % 2 ? 24 : -24),
        160 + i * height/20]), "#9aecc8", 4);
      dot(x, 160 + height, 26);
    }
    line([[455, 300], [935, 300]], "#ffffff44", 2);
    line(Array.from({length: 481}, (_, i) => [455+i, 300 - 90*oscillator(system, value, time-(480-i)/90).amplitude]), "#82eaca", 4);
    dot(935, 300 - 90*amplitude, 9);
    ctx.font = "17px sans-serif";
    ctx.fillText("Displacement over time    →", 455, 446);
  }
  line([[48, 480], [952, 480]], "#ffffff33", 1);
  ctx.font = "bold 23px sans-serif";
  ctx.fillStyle = "#f2f8fc";
  ctx.fillText(meta.label + "   " + value, 48, 520);
  ctx.fillText(system === "wave" ? "Wavelength   " + (2/value).toFixed(2) + " m" : "Period   " + period.toFixed(2) + " s", 460, 520);
  ctx.fillStyle = "#bdd4e3"; ctx.font = "19px sans-serif";
  ctx.fillText(meta.note, 48, 562);
  ctx.fillText(time.toFixed(1) + " s", 876, 562);
}
