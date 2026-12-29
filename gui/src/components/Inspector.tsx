import { useState } from "react";
import {
  CHAR_SETS,
  COLOR_MODES,
  discordCodeblockChars,
  matchPresetId,
  type PresetDefinition,
} from "../presets";
import type {
  AppInfo,
  RenderOptions,
  SampleMedia,
  ScaleMode,
} from "../types";
import { Accordion } from "./Accordion";
import {
  IconCheck,
  IconCopy,
  IconFilm,
  IconFolder,
  IconImage,
  IconTerminal,
} from "./Icons";
import { PresetGrid } from "./PresetGrid";
import { SegmentedControl } from "./SegmentedControl";
import { SliderControl } from "./SliderControl";

interface InspectorProps {
  appInfo: AppInfo | null;
  options: RenderOptions;
  inputName: string;
  inputKind: "image" | "gif" | "video" | string;
  originalThumbUrl: string | null;
  cliCommand: string;
  warnings: string[];
  onOpenFile: () => void;
  onSelectSample: (sample: SampleMedia) => void;
  onUpdateOptions: (patch: Partial<RenderOptions>) => void;
  onSelectPreset: (preset: PresetDefinition) => void;
  onCopyCli: () => void;
  cliCopied: boolean;
}

const SCALE_OPTIONS: { value: ScaleMode; label: string }[] = [
  { value: "fit", label: "Fit" },
  { value: "fill", label: "Fill" },
  { value: "stretch", label: "Stretch" },
];

export function Inspector({
  appInfo,
  options,
  inputName,
  inputKind,
  originalThumbUrl,
  cliCommand,
  warnings,
  onOpenFile,
  onSelectSample,
  onUpdateOptions,
  onSelectPreset,
  onCopyCli,
  cliCopied,
}: InspectorProps) {
  const [fineOpen, setFineOpen] = useState(false);
  const activePresetId = matchPresetId(options);
  const samples = (appInfo?.samples ?? []).slice(0, 6);

  return (
    <aside className="inspector" aria-label="Render controls">
      <div className="inspector__scroll">
        {/* Input */}
        <section className="panel-group" aria-labelledby="group-input">
          <div className="panel-group__head">
            <h2 id="group-input" className="panel-group__title">
              Input
            </h2>
            <button
              type="button"
              className="ghost-btn"
              onClick={onOpenFile}
            >
              <IconFolder width={13} height={13} />
              <span>Open</span>
            </button>
          </div>

          <button
            type="button"
            className="source-card"
            onClick={onOpenFile}
            title="Choose a different image or video"
          >
            <div className="source-card__thumb">
              {originalThumbUrl ? (
                <img src={originalThumbUrl} alt="" draggable={false} />
              ) : inputKind === "video" || inputKind === "gif" ? (
                <IconFilm width={18} height={18} />
              ) : (
                <IconImage width={18} height={18} />
              )}
            </div>
            <div className="source-card__meta">
              <div className="source-card__name">
                {inputName || "No file selected"}
              </div>
              <div className="source-card__sub">
                {inputName
                  ? inputKind === "video"
                    ? "Video · first frame preview"
                    : inputKind === "gif"
                      ? "Animated GIF · first frame"
                      : "Still image"
                  : "Drop media anywhere or click to open"}
              </div>
            </div>
          </button>

          {samples.length > 0 && (
            <div className="sample-strip" aria-label="Local sample media">
              {samples.map((sample) => {
                const selected = sample.path === options.inputPath;
                const shortName = sample.name
                  .replace(/\.[^.]+$/, "")
                  .replace(/[-_]+/g, " ")
                  .trim();
                return (
                  <button
                    key={sample.path}
                    type="button"
                    className={`sample-chip${selected ? " is-active" : ""}`}
                    onClick={() => onSelectSample(sample)}
                    title={sample.name}
                    aria-pressed={selected}
                  >
                    {sample.kind === "video" || sample.kind === "gif" ? (
                      <IconFilm width={12} height={12} />
                    ) : (
                      <IconImage width={12} height={12} />
                    )}
                    <span>{shortName}</span>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Presets */}
        <section className="panel-group" aria-labelledby="group-presets">
          <div className="panel-group__head">
            <h2 id="group-presets" className="panel-group__title">
              Presets
            </h2>
          </div>
          <PresetGrid
            activePresetId={activePresetId}
            onSelect={onSelectPreset}
          />
        </section>

        {/* Grid */}
        <section className="panel-group" aria-labelledby="group-grid">
          <div className="panel-group__head">
            <h2 id="group-grid" className="panel-group__title">
              Grid
            </h2>
            <span className="panel-group__readout">
              {options.cols} × {options.rows}
              {options.discord
                ? ` · ${discordCodeblockChars(options.cols, options.rows).toLocaleString()} / 2k`
                : ""}
            </span>
          </div>
          <div className="controls-stack">
            <SliderControl
              label="Columns"
              min={16}
              max={options.discord ? 120 : 240}
              step={2}
              value={options.cols}
              onChange={(cols) => onUpdateOptions({ cols })}
            />
            <SliderControl
              label="Rows"
              min={8}
              max={options.discord ? 60 : 120}
              step={1}
              value={options.rows}
              onChange={(rows) => onUpdateOptions({ rows })}
            />
            <label className="toggle-row">
              <span className="toggle-row__label">Discord (&lt;2,000 chars)</span>
              <input
                type="checkbox"
                checked={options.discord}
                onChange={(e) => onUpdateOptions({ discord: e.target.checked })}
                className="studio-switch"
              />
            </label>
          </div>
        </section>

        {/* Style */}
        <section className="panel-group" aria-labelledby="group-style">
          <div className="panel-group__head">
            <h2 id="group-style" className="panel-group__title">
              Style
            </h2>
          </div>

          <div className="field-block">
            <span className="field-label">Character set</span>
            <SegmentedControl
              options={CHAR_SETS}
              value={options.charSet}
              onChange={(charSet) => onUpdateOptions({ charSet })}
              ariaLabel="Character set"
              size="sm"
              fullWidth
            />
          </div>

          <div className="field-block">
            <span className="field-label">Color mode</span>
            <SegmentedControl
              options={COLOR_MODES}
              value={options.colorMode}
              onChange={(colorMode) => onUpdateOptions({ colorMode })}
              ariaLabel="Color mode"
              size="sm"
              fullWidth
            />
          </div>

          <div className="toggle-list">
            <label className="toggle-row">
              <span className="toggle-row__label">Invert (light paper)</span>
              <input
                type="checkbox"
                checked={options.invert}
                onChange={(e) => onUpdateOptions({ invert: e.target.checked })}
                className="studio-switch"
              />
            </label>
            <label className="toggle-row">
              <span className="toggle-row__label">Contours</span>
              <input
                type="checkbox"
                checked={options.contours}
                onChange={(e) =>
                  onUpdateOptions({ contours: e.target.checked })
                }
                className="studio-switch"
              />
            </label>
            <label className="toggle-row">
              <span className="toggle-row__label">Fast preview</span>
              <input
                type="checkbox"
                checked={options.fast}
                onChange={(e) => onUpdateOptions({ fast: e.target.checked })}
                className="studio-switch"
              />
            </label>
          </div>
        </section>

        {/* Fine tuning */}
        <section className="panel-group panel-group--last">
          <Accordion
            title="Fine tuning"
            open={fineOpen}
            onToggle={() => setFineOpen((o) => !o)}
          >
            <div className="controls-stack">
              <SliderControl
                label="Edge threshold"
                min={0}
                max={1}
                step={0.02}
                value={options.edgeThresh}
                displayValue={options.edgeThresh.toFixed(2)}
                onChange={(edgeThresh) => onUpdateOptions({ edgeThresh })}
              />
              {options.contours && (
                <SliderControl
                  label="Contour occupancy"
                  min={0.01}
                  max={0.3}
                  step={0.005}
                  value={options.contourThresh}
                  displayValue={options.contourThresh.toFixed(3)}
                  onChange={(contourThresh) =>
                    onUpdateOptions({ contourThresh })
                  }
                />
              )}
              <SliderControl
                label="Blur sigma"
                min={0.1}
                max={4.0}
                step={0.1}
                value={options.blur}
                displayValue={options.blur.toFixed(1)}
                onChange={(blur) => onUpdateOptions({ blur })}
              />
              <SliderControl
                label="Temporal smoothing"
                min={0}
                max={1}
                step={0.05}
                value={options.temporal}
                displayValue={options.temporal.toFixed(2)}
                onChange={(temporal) => onUpdateOptions({ temporal })}
              />
              <div className="field-block">
                <span className="field-label">Scale mode</span>
                <SegmentedControl
                  options={SCALE_OPTIONS}
                  value={options.scaleMode}
                  onChange={(scaleMode) => onUpdateOptions({ scaleMode })}
                  ariaLabel="Scale mode"
                  size="sm"
                  fullWidth
                />
              </div>
              <SliderControl
                label="Target FPS (video)"
                min={1}
                max={60}
                step={1}
                value={options.fps}
                displayValue={`${options.fps}`}
                onChange={(fps) => onUpdateOptions({ fps })}
              />

              {cliCommand && (
                <div className="cli-box">
                  <div className="cli-box__head">
                    <span className="cli-box__label">
                      <IconTerminal width={12} height={12} />
                      <span>Command</span>
                    </span>
                    <button
                      type="button"
                      className="cli-box__copy"
                      onClick={onCopyCli}
                    >
                      {cliCopied ? (
                        <>
                          <IconCheck width={12} height={12} />
                          <span>Copied</span>
                        </>
                      ) : (
                        <>
                          <IconCopy width={12} height={12} />
                          <span>Copy</span>
                        </>
                      )}
                    </button>
                  </div>
                  <code className="cli-box__code">{cliCommand}</code>
                </div>
              )}
            </div>
          </Accordion>

          {warnings.length > 0 && (
            <div className="inline-note" role="note">
              {warnings[0]}
            </div>
          )}
        </section>
      </div>
    </aside>
  );
}
