import type { ReactNode } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { IconChevronDown } from "./Icons";

interface AccordionProps {
  title: string;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}

export function Accordion({ title, open, onToggle, children }: AccordionProps) {
  const reduced = useReducedMotion();

  return (
    <div className={`accordion${open ? " is-open" : ""}`}>
      <button
        type="button"
        className="accordion__trigger"
        aria-expanded={open}
        onClick={onToggle}
      >
        <span className="accordion__title">{title}</span>
        <IconChevronDown
          width={14}
          height={14}
          className="accordion__chevron"
        />
      </button>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="content"
            initial={reduced ? { opacity: 0 } : { opacity: 0, height: 0 }}
            animate={
              reduced ? { opacity: 1 } : { opacity: 1, height: "auto" }
            }
            exit={reduced ? { opacity: 0 } : { opacity: 0, height: 0 }}
            transition={
              reduced
                ? { duration: 0.14 }
                : { duration: 0.24, ease: [0.23, 1, 0.32, 1] }
            }
            className="accordion__panel"
          >
            <div className="accordion__inner">{children}</div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
