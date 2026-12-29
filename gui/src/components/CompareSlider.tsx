import { useCallback, useRef, useState } from "react";
import { IconCompare } from "./Icons";

interface CompareSliderProps {
  originalUrl: string | null;
  renderedUrl: string;
  originalLabel?: string;
  renderedLabel?: string;
  isVideo?: boolean;
}

export function CompareSlider({
  originalUrl,
  renderedUrl,
  originalLabel = "Original",
  renderedLabel = "ASCII",
  isVideo = false,
}: CompareSliderProps) {
  const [split, setSplit] = useState(50);
  const [dragging, setDragging] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const activePointerId = useRef<number | null>(null);
  const grabOffsetRef = useRef(0);

  const clampSplit = (pct: number) => Math.max(0, Math.min(100, pct));

  const updateFromClientX = useCallback((clientX: number, offsetPx = 0) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - offsetPx - rect.left) / rect.width) * 100;
    setSplit(clampSplit(pct));
  }, []);

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (activePointerId.current !== null) return;
      const el = containerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const handleX = rect.left + (split / 100) * rect.width;
      const isNearHandle = Math.abs(e.clientX - handleX) <= 22;
      grabOffsetRef.current = isNearHandle ? e.clientX - handleX : 0;

      activePointerId.current = e.pointerId;
      e.currentTarget.setPointerCapture(e.pointerId);
      setDragging(true);
      updateFromClientX(e.clientX, grabOffsetRef.current);
    },
    [split, updateFromClientX],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (activePointerId.current !== e.pointerId) return;
      updateFromClientX(e.clientX, grabOffsetRef.current);
    },
    [updateFromClientX],
  );

  const handlePointerUp = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if (activePointerId.current !== e.pointerId) return;
    activePointerId.current = null;
    grabOffsetRef.current = 0;
    setDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  }, []);

  const handleKeyDown = useCallback((e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 10 : 2;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplit((s) => clampSplit(s - step));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplit((s) => clampSplit(s + step));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplit(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplit(100);
    }
  }, []);

  if (!originalUrl) {
    return (
      <div className="compare-empty">
        <p className="compare-empty__title">
          {isVideo
            ? "Split comparison is available for still images."
            : "Original image preview unavailable."}
        </p>
        <img
          src={renderedUrl}
          alt="Rendered ASCII output"
          className="compare-empty__img"
          draggable={false}
        />
      </div>
    );
  }

  const rightInset = 100 - split;

  return (
    <div
      ref={containerRef}
      className={`compare-stage${dragging ? " is-dragging" : ""}`}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      aria-label="Before and after comparison"
    >
      <img
        src={renderedUrl}
        alt="Rendered ASCII result"
        className="compare-stage__img compare-stage__img--base"
        draggable={false}
      />

      <div
        className="compare-stage__overlay"
        style={{ clipPath: `inset(0 ${rightInset}% 0 0)` }}
      >
        <img
          src={originalUrl}
          alt="Original source image"
          className="compare-stage__img"
          draggable={false}
        />
      </div>

      <span className="compare-stage__tag compare-stage__tag--left">
        {originalLabel}
      </span>
      <span className="compare-stage__tag compare-stage__tag--right">
        {renderedLabel}
      </span>

      <div
        className="compare-stage__divider"
        style={{ left: `${split}%` }}
        role="slider"
        tabIndex={0}
        aria-label="Comparison split position"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(split)}
        onKeyDown={handleKeyDown}
      >
        <div className="compare-stage__knob">
          <IconCompare width={14} height={14} />
        </div>
      </div>
    </div>
  );
}
