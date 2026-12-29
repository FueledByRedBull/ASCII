import { useId } from "react";
import { motion, useReducedMotion } from "motion/react";

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
}

interface SegmentedControlProps<T extends string> {
  options: SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  ariaLabel: string;
  size?: "sm" | "md";
  fullWidth?: boolean;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
  size = "md",
  fullWidth = false,
}: SegmentedControlProps<T>) {
  const groupId = useId();
  const reduced = useReducedMotion();

  return (
    <div
      className={`segmented segmented--${size}${fullWidth ? " segmented--full" : ""}`}
      role="radiogroup"
      aria-label={ariaLabel}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            className={`segmented__btn${active ? " is-active" : ""}`}
            onClick={() => onChange(opt.value)}
          >
            {active && (
              <motion.span
                layoutId={`seg-pill-${groupId}`}
                className="segmented__pill"
                transition={
                  reduced
                    ? { duration: 0 }
                    : { type: "spring", bounce: 0, duration: 0.32 }
                }
              />
            )}
            <span className="segmented__label">{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}
