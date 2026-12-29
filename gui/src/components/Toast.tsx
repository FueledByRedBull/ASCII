import { useEffect, useRef } from "react";
import type { ToastItem } from "../types";
import { IconAlert, IconCheck, IconX } from "./Icons";

interface ToastProps {
  toast: ToastItem | null;
  onDismiss: () => void;
}

export function Toast({ toast, onDismiss }: ToastProps) {
  const timerRef = useRef<number | null>(null);
  const pausedRef = useRef(false);
  const remainingRef = useRef(2500);
  const startedRef = useRef(0);

  useEffect(() => {
    if (!toast) return;
    remainingRef.current = toast.kind === "error" ? 4500 : 2500;
    pausedRef.current = false;

    const schedule = () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      startedRef.current = Date.now();
      timerRef.current = window.setTimeout(onDismiss, remainingRef.current);
    };

    schedule();

    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, [toast, onDismiss]);

  const handleMouseEnter = () => {
    if (!toast || pausedRef.current) return;
    pausedRef.current = true;
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    remainingRef.current = Math.max(
      600,
      remainingRef.current - (Date.now() - startedRef.current),
    );
  };

  const handleMouseLeave = () => {
    if (!toast || !pausedRef.current) return;
    pausedRef.current = false;
    startedRef.current = Date.now();
    timerRef.current = window.setTimeout(onDismiss, remainingRef.current);
  };

  if (!toast) return null;

  return (
    <div
      key={toast.id}
      className={`studio-toast studio-toast--${toast.kind}`}
      role={toast.kind === "error" ? "alert" : "status"}
      aria-live={toast.kind === "error" ? "assertive" : "polite"}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
    >
      <span className="studio-toast__icon" aria-hidden="true">
        {toast.kind === "error" ? (
          <IconAlert width={14} height={14} />
        ) : (
          <IconCheck width={14} height={14} />
        )}
      </span>
      <div className="studio-toast__copy">
        <div className="studio-toast__message">{toast.message}</div>
        {toast.detail && (
          <div className="studio-toast__detail">{toast.detail}</div>
        )}
      </div>
      <button
        type="button"
        className="studio-toast__close"
        onClick={onDismiss}
        aria-label="Dismiss notification"
      >
        <IconX width={13} height={13} />
      </button>
    </div>
  );
}
