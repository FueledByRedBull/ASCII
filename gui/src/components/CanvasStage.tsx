import { useState } from "react";
import { discordCodeblockChars } from "../presets";
import type {
  ExportFormat,
  PreviewResponse,
  SampleMedia,
  ViewMode,
} from "../types";
import { CompareSlider } from "./CompareSlider";
import {
  IconAlert,
  IconCheck,
  IconCopy,
  IconDownload,
  IconFolder,
  IconImage,
  IconZoomIn,
} from "./Icons";
import { SegmentedControl } from "./SegmentedControl";

interface CanvasStageProps {
  viewMode: ViewMode;
  onChangeView: (view: ViewMode) => void;
  hasInput: boolean;
  isRendering: boolean;
  isExporting: boolean;
  error: string | null;
  preview: PreviewResponse | null;
  originalUrl: string | null;
  samples: SampleMedia[];
  exportFormat: ExportFormat;
  onChangeExportFormat: (format: ExportFormat) => void;
  onOpenFile: () => void;
  onSelectSample: (sample: SampleMedia) => void;
  onExport: () => void;
  onCopyText: () => void;
  textCopied: boolean;
  isDragOver: boolean;
  cols: number;
  rows: number;
  discordMode: boolean;
  paperMode: boolean;
}

const VIEW_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: "rendered", label: "Rendered" },
  { value: "compare", label: "Compare" },
  { value: "text", label: "Plain text" },
];

const EXPORT_FORMATS: { value: ExportFormat; label: string }[] = [
  { value: "png", label: "PNG image" },
  { value: "jpg", label: "JPEG image" },
  { value: "bmp", label: "BMP image" },
  { value: "txt", label: "Plain text (.txt)" },
  { value: "mp4", label: "MP4 video" },
  { value: "gif", label: "Animated GIF" },
  { value: "areplay", label: "Replay (.areplay)" },
];

export function CanvasStage({
  viewMode,
  onChangeView,
  hasInput,
  isRendering,
  isExporting,
  error,
  preview,
  originalUrl,
  samples,
  exportFormat,
  onChangeExportFormat,
  onOpenFile,
  onSelectSample,
  onExport,
  onCopyText,
  textCopied,
  isDragOver,
  cols,
  rows,
  discordMode,
  paperMode,
}: CanvasStageProps) {
  const [actualSize, setActualSize] = useState(false);

  const canCopyText = Boolean(preview?.asciiText);
  const timingMs = preview?.engineWallMs ?? preview?.elapsedMs ?? null;

  return (
    <main className="stage" aria-label="Preview canvas">
      {/* Floating translucent top toolbar */}
      <header className="stage-toolbar">
        <div className="stage-toolbar__brand">
          <span className="brand-mark" aria-hidden="true">
            #
          </span>
          <h1 className="brand-title">ASCII Studio</h1>
        </div>

        <div className="stage-toolbar__center">
          <SegmentedControl
            options={VIEW_OPTIONS}
            value={viewMode}
            onChange={onChangeView}
            ariaLabel="Canvas view mode"
            size="md"
          />
        </div>

        <div className="stage-toolbar__actions">
          {viewMode === "rendered" && preview && (
            <button
              type="button"
              className={`toolbar-btn${actualSize ? " is-active" : ""}`}
              onClick={() => setActualSize((s) => !s)}
              aria-pressed={actualSize}
              title={actualSize ? "Fit image to window" : "Inspect at 100% scale"}
            >
              <IconZoomIn width={14} height={14} />
              <span>{actualSize ? "100%" : "Fit"}</span>
            </button>
          )}
          <button
            type="button"
            className="toolbar-btn"
            onClick={onCopyText}
            disabled={!canCopyText}
            title={
              canCopyText
                ? discordMode
                  ? "Copy Discord code block (<2,000 chars) to clipboard"
                  : "Copy plain ASCII text to clipboard"
                : "Available for still image previews"
            }
          >
            {textCopied ? (
              <IconCheck width={14} height={14} />
            ) : (
              <IconCopy width={14} height={14} />
            )}
            <span>
              {textCopied
                ? "Copied"
                : discordMode
                  ? "Copy Discord"
                  : "Copy ASCII"}
            </span>
          </button>
        </div>
      </header>

      {/* Main canvas viewport */}
      <div
        className={`stage-viewport${actualSize && viewMode === "rendered" ? " is-actual" : ""}`}
      >
        {!hasInput ? (
          <div className="empty-drop">
            <div className="empty-drop__icon" aria-hidden="true">
              <IconImage width={24} height={24} />
            </div>
            <h2 className="empty-drop__title">Open an image or video</h2>
            <p className="empty-drop__body">
              Drop a local photo, GIF, or video onto this window to convert it
              into crisp ASCII art.
            </p>
            <div className="empty-drop__actions">
              <button
                type="button"
                className="primary-btn"
                onClick={onOpenFile}
              >
                <IconFolder width={15} height={15} />
                <span>Choose file…</span>
              </button>
              {samples.length > 0 && (
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => onSelectSample(samples[0])}
                >
                  <span>Try sample</span>
                </button>
              )}
            </div>
          </div>
        ) : preview ? (
          <div
            className={`canvas-frame${paperMode ? " is-paper" : ""}${
              isRendering ? " is-updating" : ""
            }`}
          >
            {viewMode === "rendered" && (
              <img
                src={preview.renderedDataUrl}
                alt="Rendered ASCII preview"
                className={`rendered-img${actualSize ? " is-actual" : ""}`}
                draggable={false}
              />
            )}

            {viewMode === "compare" && (
              <CompareSlider
                originalUrl={originalUrl}
                renderedUrl={preview.renderedDataUrl}
                originalLabel="Original"
                renderedLabel="ASCII"
                isVideo={preview.isVideo}
              />
            )}

            {viewMode === "text" && (
              <div className="text-view">
                {preview.asciiText ? (
                  <pre className="ascii-pre">{preview.asciiText}</pre>
                ) : (
                  <div className="text-view__empty">
                    <p>
                      Plain text preview is skipped for videos and GIFs to keep
                      controls fast.
                    </p>
                    <button
                      type="button"
                      className="secondary-btn"
                      onClick={() => {
                        onChangeExportFormat("txt");
                        onExport();
                      }}
                    >
                      <IconDownload width={14} height={14} />
                      <span>Export .txt frames</span>
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        ) : error ? (
          <div className="error-panel" role="alert">
            <IconAlert width={18} height={18} />
            <div className="error-panel__copy">
              <strong>Render failed</strong>
              <span>{error}</span>
            </div>
          </div>
        ) : (
          <div className="loading-stage" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            <span>Rendering preview…</span>
          </div>
        )}

        {error && preview && (
          <div className="error-banner" role="alert">
            <IconAlert width={14} height={14} />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Drag-and-drop overlay */}
      {isDragOver && (
        <div className="drop-overlay" aria-hidden="true">
          <div className="drop-overlay__card">
            <IconFolder width={22} height={22} />
            <span>Release to open media</span>
          </div>
        </div>
      )}

      {/* Floating translucent bottom export pill */}
      <footer className="export-pill" aria-label="Export controls">
        <div className="export-pill__status" role="status" aria-live="polite">
          {isRendering || isExporting ? (
            <span className="spinner spinner--sm" aria-hidden="true" />
          ) : (
            <span
              className={`status-dot${error ? " is-error" : preview ? " is-ready" : ""}`}
              aria-hidden="true"
            />
          )}
          <span className="export-pill__meta">
            {isExporting
              ? "Exporting…"
              : isRendering
                ? "Rendering…"
                : error
                  ? "Error"
                  : preview
                    ? `${cols} × ${rows}${
                        discordMode
                          ? ` · ${discordCodeblockChars(cols, rows).toLocaleString()} / 2,000 chars`
                          : ""
                      }${timingMs !== null ? ` · ${timingMs} ms` : ""}`
                    : "Ready"}
          </span>
        </div>

        <div className="export-pill__controls">
          <label className="sr-only" htmlFor="export-format">
            Export format
          </label>
          <select
            id="export-format"
            className="format-select"
            value={exportFormat}
            onChange={(e) =>
              onChangeExportFormat(e.target.value as ExportFormat)
            }
            disabled={isExporting}
          >
            {EXPORT_FORMATS.map((f) => (
              <option key={f.value} value={f.value}>
                {f.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="export-btn"
            onClick={onExport}
            disabled={!hasInput || isExporting}
          >
            <IconDownload width={14} height={14} />
            <span>Export</span>
          </button>
        </div>
      </footer>
    </main>
  );
}
