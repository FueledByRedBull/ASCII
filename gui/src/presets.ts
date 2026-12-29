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

export const DEFAULT_RENDER_OPTIONS: RenderOptions = {
  inputPath: "",
  cols: 100,
  rows: 40,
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
