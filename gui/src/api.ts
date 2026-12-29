import { invoke } from "@tauri-apps/api/core";
import { getMockSamples, renderMockOriginalDataUrl, renderMockPreview } from "./asciiMock";
import type {
  AppInfo,
  ExportResponse,
  PreviewResponse,
  RenderOptions,
} from "./types";

export function isTauriRuntime(): boolean {
  return (
    typeof window !== "undefined" &&
    "__TAURI_INTERNALS__" in (window as unknown as Record<string, unknown>)
  );
}

export async function getAppInfo(): Promise<AppInfo> {
  if (!isTauriRuntime()) {
    return {
      enginePath: null,
      engineAvailable: false,
      supportsClassicProfile: true,
      supportsInvert: true,
      supportsPng: true,
      samples: getMockSamples(),
    };
  }
  return invoke<AppInfo>("get_app_info");
}

export async function readImageDataUrl(path: string): Promise<string> {
  if (!isTauriRuntime()) {
    return renderMockOriginalDataUrl(path);
  }
  return invoke<string>("read_image_data_url", { path });
}

export async function renderPreview(options: RenderOptions): Promise<PreviewResponse> {
  if (!isTauriRuntime()) {
    return renderMockPreview(options);
  }
  return invoke<PreviewResponse>("render_preview", { options });
}

export async function exportMedia(
  options: RenderOptions,
  outputPath: string,
): Promise<ExportResponse> {
  if (!isTauriRuntime()) {
    await new Promise((r) => setTimeout(r, 260));
    return {
      outputPath,
      fileSizeBytes: 184320,
      elapsedMs: 260,
      cliCommand: `ascii-engine.exe ${options.inputPath} -o ${outputPath}`,
      warnings: [],
    };
  }
  return invoke<ExportResponse>("export_media", {
    request: { options, outputPath },
  });
}

export async function pickInputFile(): Promise<string | null> {
  if (!isTauriRuntime()) {
    return getMockSamples()[1]?.path ?? null;
  }
  return invoke<string | null>("pick_input_file");
}

export async function pickExportFile(
  defaultName: string,
  defaultExt: string,
): Promise<string | null> {
  if (!isTauriRuntime()) {
    return `${defaultName}`;
  }
  return invoke<string | null>("pick_export_file", {
    defaultName,
    defaultExt,
  });
}
