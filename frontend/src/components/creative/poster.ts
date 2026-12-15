// A six-second loop. All captions are painted as text, never interpreted as HTML.
export const palettes = {
  Dusk: ["#101234", "#9a4f8a", "#ff995c", "#ffd997", "#201a43"],
  Fjord: ["#053052", "#227d8c", "#a5eccf", "#fbf5c8", "#052334"],
  Glacier: ["#14264a", "#5a73aa", "#f29eac", "#ffeece", "#0c2340"],
};

export function captions(text: string) {
  return text.split(/\r?\n/).map(s => s.trim().replace(/^([#*]+|-)\s+/, ""))
    .filter(Boolean).slice(0, 3).map(s => Array.from(s).slice(0, 54).join(""));
}

export function drawPoster(canvas: HTMLCanvasElement, title: string, script: string,
                           theme: keyof typeof palettes, seconds: number) {
  const ctx = canvas.getContext("2d")!;
  const [night, sky, light, sun, shade] = palettes[theme];
  const angle = seconds * Math.PI / 3;
  const colors = ctx.createLinearGradient(0, 0, 0, 500);
  colors.addColorStop(0, night);
  colors.addColorStop(.64, sky);
  colors.addColorStop(1, light);
  ctx.fillStyle = colors;
  ctx.fillRect(0, 0, 1000, 600);
  ctx.fillStyle = sun;
  for (let k = 1; k <= 83; ++k) {
    ctx.globalAlpha = .55 + .35 * Math.sin(angle + k);
    ctx.fillRect((k * 673) % 1000, (k * k * 17) % 240, k % 3 + 1, k % 3 + 1);
  }
  const y = 268 + 38 * Math.cos(angle);
  for (const radius of [137, 113, 92]) {
    ctx.globalAlpha = radius === 92 ? 1 : .15;
    ctx.beginPath(); ctx.arc(770, y, radius, 0, Math.PI * 2); ctx.fill();
  }
  ctx.fillStyle = shade;
  for (let layer = 0; layer < 5; layer++) {
    ctx.globalAlpha = .26 + layer * .185;
    ctx.beginPath(); ctx.moveTo(0, 600);
    for (let x = 0; x <= 1000; x++) {
      const u = x + 6 * layer * Math.sin(angle);
      ctx.lineTo(x, 345 + layer*46 + 50*Math.cos(u/130+layer) + 26*Math.sin(u/60+2*layer)
        + 9*Math.cos(u/24+layer) + 3*Math.sin(u/8));
    }
    ctx.lineTo(1000, 600); ctx.fill();
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = sun;
  ctx.font = "bold 18px sans-serif";
  ctx.fillText("M E D H A     /     " + theme.toUpperCase(), 52, 68);
  ctx.fillStyle = "#fff";
  ctx.font = "bold 56px sans-serif";
  ctx.fillText(title.trim() || "Field notes", 50, 165, 615);
  const lines = captions(script);
  if (lines.length) {
    const pos = (seconds % 6) * lines.length / 6;
    const index = Math.floor(pos);
    const entry = Math.min(1, (pos-index) * 7);
    ctx.font = "bold 32px sans-serif";
    ctx.fillText(lines[index], 52, 535 + 10 * (1-entry), 895);
    for (let k = 0; k < lines.length; ++k) {
      ctx.fillStyle = k === index ? sun : "#ffffff66";
      ctx.fillRect(52+k*48, 563, 40, 4);
    }
  }
}
