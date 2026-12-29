import { useId } from "react";

interface SliderControlProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  displayValue?: string;
  onChange: (value: number) => void;
}

export function SliderControl({
  label,
  value,
  min,
  max,
  step = 1,
  displayValue,
  onChange,
}: SliderControlProps) {
  const id = useId();
  const pct = max > min ? ((value - min) / (max - min)) * 100 : 0;

  return (
    <div className="slider-row">
      <div className="slider-row__head">
        <label htmlFor={id} className="slider-row__label">
          {label}
        </label>
        <span className="slider-row__value">{displayValue ?? value}</span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="studio-range"
        style={{ ["--range-pct" as string]: `${Math.max(0, Math.min(100, pct))}%` }}
      />
    </div>
  );
}
