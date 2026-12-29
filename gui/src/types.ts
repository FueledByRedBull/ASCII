export type CharSet = "traditional" | "basic" | "blocks" | "line-art";
export type ColorMode = "none" | "16" | "256" | "truecolor" | "blockart";
export type ProfileName = "classic" | "natural" | "anime" | "ui";
export type ScaleMode = "fit" | "fill" | "stretch";
export type ViewMode = "rendered" | "compare" | "text";
export type ExportFormat = "png" | "jpg" | "bmp" | "txt" | "mp4" | "gif" | "areplay";

export interface SampleMedia {
  name: string;
  path: string;
  kind: "image" | "gif" | "video" | string;
  sizeBytes: number;
}

export interface AppInfo {
  enginePath: string | null;
  engineAvailable: boolean;
  supportsClassicProfile: boolean;
  supportsInvert: boolean;
  supportsPng: boolean | null;
  samples: SampleMedia[];
}

export interface RenderOptions {
  inputPath: string;
  cols: number;
  rows: number;
  discord: boolean;
  charSet: CharSet;
  colorMode: ColorMode;
  profile: ProfileName | null;
  invert: boolean;
  contours: boolean;
  contourThresh: number;
  fast: boolean;
  edgeThresh: number;
  blur: number;
  temporal: number;
  scaleMode: ScaleMode;
  fps: number;
}

export interface PreviewResponse {
  renderedDataUrl: string;
  renderedFormat: string;
  asciiText: string | null;
  textCols: number | null;
  textRows: number | null;
  elapsedMs: number;
  engineWallMs: number | null;
  cliCommand: string;
  warnings: string[];
  isVideo: boolean;
  fileSizeBytes: number;
}

export interface ExportResponse {
  outputPath: string;
  fileSizeBytes: number;
  elapsedMs: number;
  cliCommand: string;
  warnings: string[];
}

export interface ToastItem {
  id: number;
  kind: "info" | "success" | "error";
  message: string;
  detail?: string;
}
