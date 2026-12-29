import { PRESETS, type PresetDefinition } from "../presets";

interface PresetGridProps {
  activePresetId: string | null;
  onSelect: (preset: PresetDefinition) => void;
}

export function PresetGrid({ activePresetId, onSelect }: PresetGridProps) {
  return (
    <div className="preset-grid" role="group" aria-label="Render presets">
      {PRESETS.map((preset) => {
        const active = preset.id === activePresetId;
        return (
          <button
            key={preset.id}
            type="button"
            className={`preset-card${active ? " is-active" : ""}`}
            aria-pressed={active}
            onClick={() => onSelect(preset)}
            title={preset.caption}
          >
            <div
              className={`preset-swatch preset-swatch--${preset.swatchKind}`}
              aria-hidden="true"
            >
              {preset.swatchLines.map((line, idx) => (
                <div key={idx} className="preset-swatch__line">
                  {line}
                </div>
              ))}
            </div>
            <span className="preset-card__label">{preset.label}</span>
          </button>
        );
      })}
    </div>
  );
}
