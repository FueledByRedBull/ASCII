import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import {
  exportMedia,
  getAppInfo,
  isTauriRuntime,
  pickExportFile,
  pickInputFile,
  readImageDataUrl,
  renderPreview,
} from "./api";
import { CanvasStage } from "./components/CanvasStage";
import { Inspector } from "./components/Inspector";
import { Toast } from "./components/Toast";
import {
  clampDiscordGrid,
  DEFAULT_RENDER_OPTIONS,
  DISCORD_MAX_CHARS,
  discordCodeblockChars,
  fitDiscordGrid,
  type PresetDefinition,
} from "./presets";
import type {
  AppInfo,
  ExportFormat,
  PreviewResponse,
  RenderOptions,
  SampleMedia,
  ToastItem,
  ViewMode,
} from "./types";

function fileNameFromPath(path: string): string {
  const parts = path.replace(/\\/g, "/").split("/");
  return parts[parts.length - 1] || path;
}

function inferKind(path: string): "image" | "gif" | "video" {
  const lower = path.toLowerCase();
  if (lower.endsWith(".gif")) return "gif";
  if (/\.(mp4|mov|mkv|avi|webm|m4v|wmv)$/.test(lower)) return "video";
  return "image";
}

function stemFromPath(path: string): string {
  const name = fileNameFromPath(path);
  const idx = name.lastIndexOf(".");
  return idx > 0 ? name.slice(0, idx) : name;
}

export function App() {
  const [appInfo, setAppInfo] = useState<AppInfo | null>(null);
  const [options, setOptions] = useState<RenderOptions>(DEFAULT_RENDER_OPTIONS);
  const [viewMode, setViewMode] = useState<ViewMode>("rendered");
  const [exportFormat, setExportFormat] = useState<ExportFormat>("png");
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [sourceSize, setSourceSize] = useState<{ w: number; h: number } | null>(null);
  const [isRendering, setIsRendering] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [toast, setToast] = useState<ToastItem | null>(null);
  const [textCopied, setTextCopied] = useState(false);
  const [cliCopied, setCliCopied] = useState(false);

  const reqSeqRef = useRef(0);
  const toastIdRef = useRef(0);
  const debounceRef = useRef<number | null>(null);

  const paperMode = options.invert;

  const showToast = useCallback(
    (kind: ToastItem["kind"], message: string, detail?: string) => {
      toastIdRef.current += 1;
      setToast({ id: toastIdRef.current, kind, message, detail });
    },
    [],
  );

  // Sync adaptive dark <-> classic paper theme on root element
  useEffect(() => {
    document.documentElement.setAttribute(
      "data-theme",
      paperMode ? "paper" : "dark",
    );
  }, [paperMode]);

  // Initial app discovery and default sample load
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const info = await getAppInfo();
        if (cancelled) return;
        setAppInfo(info);
        if (info.samples.length > 0) {
          const preferred =
            info.samples.find((s) =>
              s.name.toLowerCase().includes("kitten"),
            ) ?? info.samples[0];
          setOptions((prev) =>
            prev.inputPath ? prev : { ...prev, inputPath: preferred.path },
          );
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Load original image bytes for Before/After slider, thumbnail, and aspect-matched Discord sizing
  useEffect(() => {
    const path = options.inputPath;
    if (!path) {
      setOriginalUrl(null);
      setSourceSize(null);
      return;
    }
    const kind = inferKind(path);
    if (kind === "video") {
      setOriginalUrl(null);
      setSourceSize(null);
      return;
    }
    let cancelled = false;
    readImageDataUrl(path)
      .then((url) => {
        if (cancelled) return;
        setOriginalUrl(url);
        const img = new Image();
        img.onload = () => {
          if (cancelled) return;
          const dims = { w: img.naturalWidth, h: img.naturalHeight };
          setSourceSize(dims);
          setOptions((prev) => {
            if (!prev.discord) return prev;
            const fitted = fitDiscordGrid(dims.w, dims.h);
            return fitted.cols === prev.cols && fitted.rows === prev.rows
              ? prev
              : { ...prev, ...fitted };
          });
        };
        img.src = url;
      })
      .catch(() => {
        if (!cancelled) {
          setOriginalUrl(null);
          setSourceSize(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [options.inputPath]);

  // Debounced preview render with stale-response discard
  useEffect(() => {
    if (!options.inputPath) {
      setPreview(null);
      setIsRendering(false);
      return;
    }

    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
    }

    const seq = ++reqSeqRef.current;
    setIsRendering(true);

    debounceRef.current = window.setTimeout(async () => {
      try {
        const res = await renderPreview(options);
        if (seq !== reqSeqRef.current) return;
        setPreview(res);
        setError(null);
      } catch (err) {
        if (seq !== reqSeqRef.current) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (seq === reqSeqRef.current) {
          setIsRendering(false);
        }
      }
    }, 120);

    return () => {
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
      }
    };
  }, [options]);

  // Native Tauri drag-drop events (real filesystem paths on Windows)
  useEffect(() => {
    if (!isTauriRuntime()) return;
    let unlisten: (() => void) | undefined;
    (async () => {
      try {
        unlisten = await getCurrentWebview().onDragDropEvent((event) => {
          if (event.payload.type === "over") {
            setIsDragOver(true);
          } else if (event.payload.type === "drop") {
            setIsDragOver(false);
            const first = event.payload.paths[0];
            if (first) {
              setOptions((prev) => ({ ...prev, inputPath: first }));
              setError(null);
            }
          } else {
            setIsDragOver(false);
          }
        });
      } catch {
        // Fallback HTML drag listeners remain active
      }
    })();
    return () => {
      if (unlisten) unlisten();
    };
  }, []);

  const handleOpenFile = useCallback(async () => {
    try {
      const picked = await pickInputFile();
      if (picked) {
        setOptions((prev) => ({ ...prev, inputPath: picked }));
        setError(null);
      }
    } catch (err) {
      showToast(
        "error",
        "Could not open file picker",
        err instanceof Error ? err.message : String(err),
      );
    }
  }, [showToast]);

  const handleSelectSample = useCallback((sample: SampleMedia) => {
    setOptions((prev) => ({ ...prev, inputPath: sample.path }));
    setError(null);
  }, []);

  const handleUpdateOptions = useCallback(
    (patch: Partial<RenderOptions>) => {
      setOptions((prev) => {
        const next: RenderOptions = { ...prev, ...patch };
        if (patch.discord === true && !prev.discord) {
          const fitted = fitDiscordGrid(sourceSize?.w ?? 16, sourceSize?.h ?? 9);
          next.cols = fitted.cols;
          next.rows = fitted.rows;
        } else if (next.discord) {
          if (patch.cols !== undefined && patch.rows === undefined) {
            const clamped = clampDiscordGrid(next.cols, next.rows, "cols");
            next.cols = clamped.cols;
            next.rows = clamped.rows;
          } else if (patch.rows !== undefined && patch.cols === undefined) {
            const clamped = clampDiscordGrid(next.cols, next.rows, "rows");
            next.cols = clamped.cols;
            next.rows = clamped.rows;
          } else if (discordCodeblockChars(next.cols, next.rows) >= DISCORD_MAX_CHARS) {
            const clamped = clampDiscordGrid(next.cols, next.rows, "cols");
            next.cols = clamped.cols;
            next.rows = clamped.rows;
          }
        }
        return next;
      });
    },
    [sourceSize],
  );

  const handleSelectPreset = useCallback((preset: PresetDefinition) => {
    setOptions((prev) => ({ ...prev, ...preset.apply }));
  }, []);

  const handleCopyText = useCallback(async () => {
    const text = preview?.asciiText;
    if (!text) return;
    try {
      const trimmed = text.replace(/\r\n/g, "\n").replace(/\n+$/, "");
      const payload = options.discord ? `\`\`\`\n${trimmed}\n\`\`\`` : text;
      await navigator.clipboard.writeText(payload);
      setTextCopied(true);
      if (options.discord) {
        showToast(
          "success",
          "Copied for Discord",
          `${payload.length.toLocaleString()} / ${DISCORD_MAX_CHARS.toLocaleString()} chars · wrapped in code block`,
        );
      } else {
        showToast("success", "Copied ASCII text to clipboard");
      }
      window.setTimeout(() => setTextCopied(false), 1800);
    } catch {
      showToast("error", "Clipboard access denied");
    }
  }, [options.discord, preview?.asciiText, showToast]);

  const handleCopyCli = useCallback(async () => {
    const cmd = preview?.cliCommand;
    if (!cmd) return;
    try {
      await navigator.clipboard.writeText(cmd);
      setCliCopied(true);
      showToast("success", "Copied CLI command");
      window.setTimeout(() => setCliCopied(false), 1800);
    } catch {
      showToast("error", "Clipboard access denied");
    }
  }, [preview?.cliCommand, showToast]);

  const handleExport = useCallback(async () => {
    if (!options.inputPath) return;
    const defaultName = `${stemFromPath(options.inputPath)}-ascii.${exportFormat}`;
    try {
      const dest = await pickExportFile(defaultName, exportFormat);
      if (!dest) return;
      setIsExporting(true);
      const res = await exportMedia(options, dest);
      const kb = Math.max(1, Math.round(res.fileSizeBytes / 1024));
      showToast(
        "success",
        `Exported ${fileNameFromPath(res.outputPath)}`,
        `${kb} KB · ${res.elapsedMs} ms`,
      );
      setError(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      showToast("error", "Export failed", msg);
    } finally {
      setIsExporting(false);
    }
  }, [exportFormat, options, showToast]);

  // Keyboard shortcuts (instant, no animation)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      const isEditing =
        tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "o") {
        e.preventDefault();
        handleOpenFile();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        handleExport();
      } else if (!isEditing && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === "1") setViewMode("rendered");
        else if (e.key === "2") setViewMode("compare");
        else if (e.key === "3") setViewMode("text");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleExport, handleOpenFile]);

  const inputName = useMemo(
    () => (options.inputPath ? fileNameFromPath(options.inputPath) : ""),
    [options.inputPath],
  );
  const inputKind = useMemo(
    () => (options.inputPath ? inferKind(options.inputPath) : "image"),
    [options.inputPath],
  );

  return (
    <div
      className={`studio-shell${isDragOver ? " is-drag-over" : ""}`}
      onDragOver={(e) => {
        if (!isTauriRuntime()) {
          e.preventDefault();
          setIsDragOver(true);
        }
      }}
      onDragLeave={() => {
        if (!isTauriRuntime()) setIsDragOver(false);
      }}
      onDrop={(e) => {
        if (!isTauriRuntime()) {
          e.preventDefault();
          setIsDragOver(false);
        }
      }}
    >
      <CanvasStage
        viewMode={viewMode}
        onChangeView={setViewMode}
        hasInput={Boolean(options.inputPath)}
        isRendering={isRendering}
        isExporting={isExporting}
        error={error}
        preview={preview}
        originalUrl={originalUrl}
        samples={appInfo?.samples ?? []}
        exportFormat={exportFormat}
        onChangeExportFormat={setExportFormat}
        onOpenFile={handleOpenFile}
        onSelectSample={handleSelectSample}
        onExport={handleExport}
        onCopyText={handleCopyText}
        textCopied={textCopied}
        isDragOver={isDragOver}
        cols={options.cols}
        rows={options.rows}
        discordMode={options.discord}
        paperMode={paperMode}
      />

      <Inspector
        appInfo={appInfo}
        options={options}
        inputName={inputName}
        inputKind={inputKind}
        originalThumbUrl={originalUrl}
        cliCommand={preview?.cliCommand ?? ""}
        warnings={preview?.warnings ?? []}
        onOpenFile={handleOpenFile}
        onSelectSample={handleSelectSample}
        onUpdateOptions={handleUpdateOptions}
        onSelectPreset={handleSelectPreset}
        onCopyCli={handleCopyCli}
        cliCopied={cliCopied}
      />

      <Toast toast={toast} onDismiss={() => setToast(null)} />
    </div>
  );
}

export default App;
