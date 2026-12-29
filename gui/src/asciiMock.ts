import type { PreviewResponse, RenderOptions, SampleMedia } from "./types";

const MOCK_SAMPLES: SampleMedia[] = [
  {
    name: "kitten-portrait.jpg",
    path: "sample://kitten-portrait.jpg",
    kind: "image",
    sizeBytes: 16352,
  },
  {
    name: "studio-prism.png",
    path: "sample://studio-prism.png",
    kind: "image",
    sizeBytes: 1065272,
  },
  {
    name: "mountain-dusk.jpg",
    path: "sample://mountain-dusk.jpg",
    kind: "image",
    sizeBytes: 372386,
  },
];

export function getMockSamples(): SampleMedia[] {
  return MOCK_SAMPLES;
}

function getRamp(charSet: RenderOptions["charSet"]): string {
  switch (charSet) {
    case "basic":
      return " .:-+*#%@";
    case "blocks":
      return " ░▒▓█";
    case "line-art":
      return " .-/\\|+X#";
    case "traditional":
    default:
      return " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$";
  }
}

interface SamplePixel {
  r: number;
  g: number;
  b: number;
  edge: number;
}

function sampleScene(u: number, v: number, seed: number): SamplePixel {
  // Soft warm dusk mountain & sunlit sphere composition (deterministic, zero randomness)
  const shift = seed === 1 ? 0.14 : seed === 2 ? -0.12 : 0;
  const x = u - 0.5 + shift;
  const y = v - 0.44;

  // Sky gradient
  let r = 38 + (1 - v) * 58 + Math.exp(-Math.pow(x + 0.12, 2) * 5) * 95 * (1 - Math.abs(v - 0.36) * 1.4);
  let g = 44 + (1 - v) * 52 + Math.exp(-Math.pow(x + 0.12, 2) * 5) * 70 * (1 - Math.abs(v - 0.38) * 1.5);
  let b = 62 + (1 - v) * 68 + Math.exp(-Math.pow(x + 0.12, 2) * 5) * 40 * (1 - Math.abs(v - 0.4) * 1.4);
  let edge = 0;

  // Sun disc
  const sunDist = Math.hypot((u - (0.38 + shift)) * 1.55, v - 0.31);
  if (sunDist < 0.175) {
    const shade = 1 - sunDist / 0.175;
    r = 228 + shade * 26;
    g = 198 + shade * 42;
    b = 148 + shade * 58;
    if (Math.abs(sunDist - 0.175) < 0.015) edge = 0.8;
  } else if (Math.abs(sunDist - 0.175) < 0.012) {
    edge = 0.65;
  }

  // Far mountain ridge
  const m1 = 0.56 + 0.12 * Math.sin((u + shift) * 5.2) + 0.045 * Math.cos(u * 13.0);
  if (v > m1) {
    const depth = (v - m1) / 0.45;
    r = 78 - depth * 32;
    g = 86 - depth * 36;
    b = 104 - depth * 34;
    if (v - m1 < 0.016) edge = 0.9;
  }

  // Mid mountain ridge
  const m2 = 0.67 + 0.095 * Math.sin((u - shift) * 6.8 + 1.9) + 0.03 * Math.sin(u * 17.5);
  if (v > m2) {
    const depth = (v - m2) / 0.35;
    r = 52 - depth * 24 + (seed === 1 ? 26 : 0);
    g = 48 - depth * 20;
    b = 58 - depth * 20 + (seed === 2 ? 22 : 0);
    if (v - m2 < 0.018) edge = 0.95;
  }

  // Foreground geometric arch / monolith for crisp contour contrast
  if (Math.abs(x - 0.22) < 0.11 && y > -0.02 && y < 0.56) {
    const lx = (x - 0.11) / 0.22;
    r = 165 - lx * 92;
    g = 158 - lx * 88;
    b = 150 - lx * 82;
    if (Math.abs(Math.abs(x - 0.22) - 0.11) < 0.014 || Math.abs(y + 0.02) < 0.018) {
      edge = 1.0;
    }
  }

  // Subtle foreground reflection lines
  const m3 = 0.8 + 0.02 * Math.sin(u * 12.0 + seed);
  if (v > m3) {
    const ripple = Math.sin((v - m3) * 140) * 12;
    r = Math.max(18, Math.min(240, r * 0.62 + ripple + (sunDist < 0.35 ? 28 : 0)));
    g = Math.max(18, Math.min(240, g * 0.6 + ripple * 0.8 + (sunDist < 0.35 ? 22 : 0)));
    b = Math.max(20, Math.min(240, b * 0.68 + ripple * 0.5));
    if (v - m3 < 0.012) edge = 0.7;
  }

  return {
    r: Math.max(0, Math.min(255, Math.round(r))),
    g: Math.max(0, Math.min(255, Math.round(g))),
    b: Math.max(0, Math.min(255, Math.round(b))),
    edge,
  };
}

function seedFromPath(path: string): number {
  if (path.includes("prism")) return 1;
  if (path.includes("mountain")) return 2;
  return 0;
}

export function renderMockOriginalDataUrl(path: string, width = 900, height = 600): string {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  const img = ctx.createImageData(width, height);
  const seed = seedFromPath(path);
  for (let y = 0; y < height; y++) {
    const v = y / (height - 1);
    for (let x = 0; x < width; x++) {
      const u = x / (width - 1);
      const px = sampleScene(u, v, seed);
      const i = (y * width + x) * 4;
      img.data[i] = px.r;
      img.data[i + 1] = px.g;
      img.data[i + 2] = px.b;
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL("image/png");
}

function quantizeChannel(value: number, levels: number): number {
  return Math.round((value / 255) * (levels - 1)) * Math.round(255 / (levels - 1));
}

function applyColorMode(
  r: number,
  g: number,
  b: number,
  lum: number,
  options: RenderOptions,
): string {
  if (options.colorMode === "none") {
    if (options.invert) {
      const ink = Math.round(24 + (1 - lum) * 32);
      return `rgb(${ink},${ink},${ink})`;
    }
    const v = Math.round(115 + lum * 135);
    return `rgb(${v},${v},${v - 2})`;
  }

  let mr = r;
  let mg = g;
  let mb = b;
  if (options.profile === "anime") {
    mr = quantizeChannel(Math.min(255, Math.round(r * 1.12)), 5);
    mg = quantizeChannel(Math.min(255, Math.round(g * 1.08)), 5);
    mb = quantizeChannel(Math.min(255, Math.round(b * 1.08)), 5);
  } else if (options.colorMode === "16") {
    mr = quantizeChannel(r, 2);
    mg = quantizeChannel(g, 2);
    mb = quantizeChannel(b, 2);
  } else if (options.colorMode === "256") {
    mr = quantizeChannel(r, 6);
    mg = quantizeChannel(g, 6);
    mb = quantizeChannel(b, 6);
  }

  if (options.invert) {
    mr = Math.round(mr * 0.65);
    mg = Math.round(mg * 0.65);
    mb = Math.round(mb * 0.65);
  }

  return `rgb(${mr},${mg},${mb})`;
}

export function renderMockPreview(options: RenderOptions): PreviewResponse {
  const start = performance.now();
  let cols = Math.max(20, Math.min(200, Math.round(options.cols)));
  let rows = Math.max(10, Math.min(100, Math.round(options.rows)));
  if (options.discord) {
    while (rows * (cols + 1) + 7 > 1998 && rows > 10) {
      rows -= 1;
    }
    while (rows * (cols + 1) + 7 > 1998 && cols > 20) {
      cols -= 1;
    }
  }
  const seed = seedFromPath(options.inputPath);
  const ramp = getRamp(options.charSet);

  const cellW = 9;
  const cellH = 15;
  const canvas = document.createElement("canvas");
  canvas.width = cols * cellW;
  canvas.height = rows * cellH;
  const ctx = canvas.getContext("2d");

  const lines: string[] = [];

  if (ctx) {
    ctx.fillStyle = options.invert ? "#f6f5f0" : "#10100f";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = `13px "Cascadia Mono", Consolas, monospace`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";

    for (let ry = 0; ry < rows; ry++) {
      let rowText = "";
      const v = (ry + 0.5) / rows;
      for (let rx = 0; rx < cols; rx++) {
        const u = (rx + 0.5) / cols;
        const px = sampleScene(u, v, seed);
        const lumRaw = (0.2126 * px.r + 0.7152 * px.g + 0.0722 * px.b) / 255;
        const lum = Math.max(0, Math.min(1, options.invert ? 1 - lumRaw : lumRaw));

        if (options.colorMode === "blockart") {
          const top = sampleScene(u, Math.max(0, v - 0.25 / rows), seed);
          const bot = sampleScene(u, Math.min(1, v + 0.25 / rows), seed);
          ctx.fillStyle = `rgb(${top.r},${top.g},${top.b})`;
          ctx.fillRect(rx * cellW, ry * cellH, cellW + 0.4, cellH * 0.52);
          ctx.fillStyle = `rgb(${bot.r},${bot.g},${bot.b})`;
          ctx.fillRect(rx * cellW, ry * cellH + cellH * 0.48, cellW + 0.4, cellH * 0.54);
          rowText += lumRaw > 0.65 ? "█" : lumRaw > 0.35 ? "▀" : "▄";
          continue;
        }

        let ch = ramp[Math.min(ramp.length - 1, Math.floor(lum * ramp.length))];
        if (options.contours && px.edge >= Math.max(0.2, options.edgeThresh + 0.35)) {
          ch = px.edge > 0.96 ? "+" : v > 0.65 ? "-" : "/";
        }
        rowText += ch;

        ctx.fillStyle = applyColorMode(px.r, px.g, px.b, lumRaw, options);
        ctx.fillText(ch, rx * cellW + cellW / 2, ry * cellH + cellH / 2 + 0.5);
      }
      lines.push(rowText);
    }
  }

  const cliParts = [
    "ascii-engine.exe",
    options.inputPath.replace(/^sample:\/\//, "images/"),
    `-c ${cols}`,
    `-r ${rows}`,
    options.discord ? "--discord" : "",
    options.profile ? `--profile ${options.profile}` : "",
    `--char-set ${options.charSet}`,
    `--color ${options.colorMode}`,
    `--scale ${options.scaleMode}`,
    options.invert ? "--invert" : "",
    !options.contours ? "--no-contours" : "",
    options.fast ? "--fast" : "",
    "-o preview.png",
  ].filter(Boolean);

  const elapsed = Math.max(12, Math.round(performance.now() - start));

  return {
    renderedDataUrl: canvas.toDataURL("image/png"),
    renderedFormat: "png",
    asciiText: lines.join("\n"),
    textCols: cols,
    textRows: rows,
    elapsedMs: elapsed,
    engineWallMs: elapsed,
    cliCommand: cliParts.join(" "),
    warnings: [],
    isVideo: false,
    fileSizeBytes: canvas.width * canvas.height,
  };
}
