import type { CharSet, ColorMode, ProfileName, RenderOptions } from "./types";

export interface PresetDefinition {
  id: string;
  label: string;
  caption: string;
  swatchKind: "classic" | "paper" | "color" | "blockart" | "anime" | "ui";
  swatchLines: string[];
  apply: Pick<RenderOptions, "profile" | "charSet" | "colorMode" | "invert" | "contours">;
}

export const PRESETS: PresetDefinition[] = [
  {
    id: "classic",
    label: "Classic",
    caption: "Dark monochrome ramp",
    swatchKind: "classic",
    swatchLines: [
      "  .:-=+*#%@@",
      ":-+*#%@%#*+-",
      "-+*#@@%#+=:.",
    ],
    apply: {
      profile: "classic",
      charSet: "traditional",
      colorMode: "none",
      invert: false,
      contours: false,
    },
  },
  {
    id: "classic-paper",
    label: "Classic Paper",
    caption: "Ink on bright paper",
    swatchKind: "paper",
    swatchLines: [
      "@@%#*+=-:.  ",
      "-+*#%@%#*+-:",
      ".:=+#%@@#*+-",
    ],
    apply: {
      profile: "classic",
      charSet: "traditional",
      colorMode: "none",
      invert: true,
      contours: false,
    },
  },
  {
    id: "full-color",
    label: "Full Color",
    caption: "Truecolor with contours",
    swatchKind: "color",
    swatchLines: [
      "  ./*#%@\\:. ",
      " :/+#@@%#+/.",
      ".:=+|\\+-:.  ",
    ],
    apply: {
      profile: "natural",
      charSet: "traditional",
      colorMode: "truecolor",
      invert: false,
      contours: true,
    },
  },
  {
    id: "block-art",
    label: "Block Art",
    caption: "Dense quadrant blocks",
    swatchKind: "blockart",
    swatchLines: [
      "▄▀▀███▀▀▄ ▄▀",
      "████████▀▄██",
      "  ▀▀███▀▀▀  ",
    ],
    apply: {
      profile: "natural",
      charSet: "blocks",
      colorMode: "blockart",
      invert: false,
      contours: false,
    },
  },
  {
    id: "anime",
    label: "Anime",
    caption: "Crisp cel edges",
    swatchKind: "anime",
    swatchLines: [
      "  _/====\\_  ",
      " / #*++*# \\ ",
      " \\_\\----/_/ ",
    ],
    apply: {
      profile: "anime",
      charSet: "traditional",
      colorMode: "truecolor",
      invert: false,
      contours: true,
    },
  },
  {
    id: "ui-crisp",
    label: "UI / Crisp",
    caption: "Clean line structure",
    swatchKind: "ui",
    swatchLines: [
      "+----------+",
      "| [==]  .. |",
      "+----------+",
    ],
    apply: {
      profile: "ui",
      charSet: "line-art",
      colorMode: "truecolor",
      invert: false,
      contours: true,
    },
  },
];

export const CHAR_SETS: { value: CharSet; label: string }[] = [
  { value: "traditional", label: "Traditional" },
  { value: "basic", label: "Basic" },
  { value: "blocks", label: "Blocks" },
  { value: "line-art", label: "Line art" },
];

export const COLOR_MODES: { value: ColorMode; label: string }[] = [
  { value: "none", label: "None" },
  { value: "16", label: "16" },
  { value: "256", label: "256" },
  { value: "truecolor", label: "True" },
  { value: "blockart", label: "Block" },
];

export const PROFILES: { value: ProfileName; label: string }[] = [
  { value: "classic", label: "Classic" },
  { value: "natural", label: "Natural" },
  { value: "anime", label: "Anime" },
  { value: "ui", label: "UI" },
];

export const DISCORD_MAX_CHARS = 2000;
export const DISCORD_CODEBLOCK_OVERHEAD = 8; // "```\n" + "\n```"
export const DISCORD_PAYLOAD_BUDGET = 1990; // keeps total <= 1998 < 2000

export function discordCodeblockChars(cols: number, rows: number): number {
  const c = Math.max(1, Math.floor(cols));
  const r = Math.max(1, Math.floor(rows));
  return r * (c + 1) - 1 + DISCORD_CODEBLOCK_OVERHEAD;
}

export function fitDiscordGrid(
  srcW: number,
  srcH: number,
  maxCols = 120,
  maxRows = 60,
): { cols: number; rows: number } {
  const aspect = srcW > 0 && srcH > 0 ? srcW / srcH : 16 / 9;
  const targetRatio = Math.max(0.1, aspect * 2.0);
  let bestCols = 64;
  let bestRows = 28;
  let bestScore = -1;

  for (let r = 1; r <= maxRows; r += 1) {
    const cBudget = Math.floor((DISCORD_PAYLOAD_BUDGET + 1) / r) - 1;
    if (cBudget < 1) break;
    const cLim = Math.min(maxCols, cBudget);
    const cIdeal = Math.round(r * targetRatio);
    const c = Math.max(1, Math.min(cLim, cIdeal));
    const ratio = c / r;
    const relErr = Math.abs(ratio - targetRatio) / targetRatio;
    const score = (c * r) / (1 + 4 * relErr * relErr);
    if (score > bestScore) {
      bestScore = score;
      bestCols = c;
      bestRows = r;
    }
  }
  return { cols: bestCols, rows: bestRows };
}

export function clampDiscordGrid(
  cols: number,
  rows: number,
  changed: "cols" | "rows",
): { cols: number; rows: number } {
  let c = Math.max(12, Math.min(240, Math.round(cols)));
  let r = Math.max(6, Math.min(120, Math.round(rows)));
  if (discordCodeblockChars(c, r) < DISCORD_MAX_CHARS) {
    return { cols: c, rows: r };
  }
  if (changed === "cols") {
    r = Math.max(1, Math.floor((DISCORD_PAYLOAD_BUDGET + 1) / (c + 1)));
  } else {
    c = Math.max(1, Math.floor((DISCORD_PAYLOAD_BUDGET + 1) / r) - 1);
  }
  return { cols: c, rows: r };
}

export const DEFAULT_RENDER_OPTIONS: RenderOptions = {
  inputPath: "",
  cols: 100,
  rows: 40,
  discord: false,
  charSet: "traditional",
  colorMode: "truecolor",
  profile: "natural",
  invert: false,
  contours: true,
  contourThresh: 0.055,
  fast: false,
  edgeThresh: 0.18,
  blur: 1.0,
  temporal: 0.0,
  scaleMode: "fit",
  fps: 30,
};

export function matchPresetId(options: RenderOptions): string | null {
  for (const preset of PRESETS) {
    const a = preset.apply;
    if (
      options.profile === a.profile &&
      options.charSet === a.charSet &&
      options.colorMode === a.colorMode &&
      options.invert === a.invert &&
      options.contours === a.contours
    ) {
      return preset.id;
    }
  }
  return null;
}
