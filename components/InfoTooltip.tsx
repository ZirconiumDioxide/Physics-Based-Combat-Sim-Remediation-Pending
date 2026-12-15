'use client';

import { HelpCircle } from 'lucide-react';
import {
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';
import {
  TECHNICAL_TOOLTIPS,
  type TechnicalTooltipKey,
} from '../lib/uiLabels';

interface InfoTooltipProps {
  /** Key in TECHNICAL_TOOLTIPS glossary (optional if title/body provided directly). */
  term?: TechnicalTooltipKey;
  /** Custom tooltip heading (overrides glossary title). */
  title?: string;
  /** Custom plain-English explanation (overrides glossary body). */
  body?: string;
  /** Optional supplemental line (e.g. Volatility σ or conservative rank readout). */
  detail?: string;
  /** Optional trigger children; if omitted, renders a crisp `?` icon button. */
  children?: ReactNode;
  /** Extra classes on the trigger span/button. */
  className?: string;
  /** Optional data-testid for automated tooltip verification. */
  testId?: string;
}

const VIEWPORT_MARGIN = 12;
const TOOLTIP_OFFSET = 8;

export function InfoTooltip({
  term,
  title,
  body,
  detail,
  children,
  className = '',
  testId,
}: InfoTooltipProps) {
  const entry = term ? TECHNICAL_TOOLTIPS[term] : undefined;
  const resolvedTitle = title ?? entry?.title ?? '';
  const resolvedBody = body ?? entry?.body ?? '';

  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number } | null>(
    null,
  );
  const triggerRef = useRef<HTMLSpanElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const tooltipId = useId();

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    const tip = tooltipRef.current;
    if (!trigger || !tip) return;

    const tr = trigger.getBoundingClientRect();
    const tipRect = tip.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    // Prefer above the trigger, flip below if near the top edge
    let top = tr.top - tipRect.height - TOOLTIP_OFFSET;
    if (top < VIEWPORT_MARGIN) {
      top = tr.bottom + TOOLTIP_OFFSET;
    }
    if (top + tipRect.height > vh - VIEWPORT_MARGIN) {
      top = Math.max(VIEWPORT_MARGIN, vh - tipRect.height - VIEWPORT_MARGIN);
    }

    // Center horizontally on trigger, then clamp strictly within viewport bounds
    let left = tr.left + tr.width / 2 - tipRect.width / 2;
    if (left < VIEWPORT_MARGIN) {
      left = VIEWPORT_MARGIN;
    } else if (left + tipRect.width > vw - VIEWPORT_MARGIN) {
      left = Math.max(VIEWPORT_MARGIN, vw - tipRect.width - VIEWPORT_MARGIN);
    }

    setCoords({ top: Math.round(top), left: Math.round(left) });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
  }, [open, updatePosition, resolvedTitle, resolvedBody, detail]);

  useEffect(() => {
    if (!open) return;
    const onScrollOrResize = () => updatePosition();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('resize', onScrollOrResize);
    window.addEventListener('scroll', onScrollOrResize, true);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('resize', onScrollOrResize);
      window.removeEventListener('scroll', onScrollOrResize, true);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [open, updatePosition]);

  if (!resolvedTitle && !resolvedBody) {
    return <>{children}</>;
  }

  return (
    <>
      <span
        ref={triggerRef}
        tabIndex={0}
        role="button"
        aria-label={resolvedTitle ? `About ${resolvedTitle}` : 'More info'}
        aria-describedby={open ? tooltipId : undefined}
        data-testid={testId}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            e.stopPropagation();
            setOpen((v) => !v);
          }
        }}
        className={`inline-flex items-center gap-0.5 align-middle focus:outline-none focus-visible:ring-1 focus-visible:ring-amber-400/80 rounded-sm cursor-help ${
          children
            ? 'border-b border-dotted border-slate-500/70 hover:border-amber-400/80'
            : 'text-slate-400 hover:text-amber-300'
        } ${className}`}
      >
        {children ?? <HelpCircle className="h-3 w-3 shrink-0" />}
      </span>

      {open &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={tooltipRef}
            id={tooltipId}
            role="tooltip"
            data-testid="info-tooltip-popover"
            style={
              coords
                ? { top: coords.top, left: coords.left }
                : { top: -9999, left: -9999 }
            }
            className="pointer-events-none fixed z-[100] w-[264px] max-w-[calc(100vw-24px)] rounded-md border border-white/15 bg-[#10141c]/96 px-3 py-2 text-left shadow-2xl"
          >
            {resolvedTitle && (
              <div className="mb-1 text-[11px] font-semibold tracking-wide text-amber-300">
                {resolvedTitle}
              </div>
            )}
            <p className="text-[11px] leading-relaxed text-slate-200">
              {resolvedBody}
            </p>
            {detail && (
              <div className="mt-1.5 border-t border-white/10 pt-1 font-mono text-[10px] tabular-nums text-slate-400">
                {detail}
              </div>
            )}
          </div>,
          document.body,
        )}
    </>
  );
}
