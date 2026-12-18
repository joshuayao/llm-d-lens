// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import React, { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { AlertCircle, AlertTriangle, Check, ChevronDown, CircleHelp } from 'lucide-react';
import { cn } from '../lib/cn';

const fieldBase =
    'w-full rounded-lg border bg-white dark:bg-slate-900 border-[#cbd5e1] dark:border-slate-700 hover:border-[#94a3b8] dark:hover:border-slate-600 ' +
    'px-3 py-2 text-sm text-theme-text placeholder:text-theme-muted transition-colors focus:bg-white dark:focus:bg-slate-900 ' +
    'focus:outline-none focus:ring-2 focus:ring-[#037ffc]/30 focus:border-[#037ffc] dark:focus:ring-sky-400/40 dark:focus:border-sky-400 ' +
    'disabled:opacity-50 disabled:cursor-not-allowed';

const fieldVariants = {
    toolbar: 'h-8 rounded-lg border-[#cbd5e1] bg-transparent py-1.5 text-xs dark:border-transparent dark:bg-transparent hover:bg-theme-bg/70 focus:bg-theme-bg focus:ring-1 focus:ring-sky-500/30 focus:border-sky-500/40',
};

const enabledOptions = list => [...(list?.querySelectorAll('[role="option"]:not(:disabled)') || [])];

/** Custom dropdown with the same trigger and popup as StorageVolumeSelect. options: [{ value, label, detail?, disabled? }] */
export function PickerSelect({ value, onChange, options, placeholder = 'Select', disabled = false, className, title, ...props }) {
    const [open, setOpen] = useState(false);
    const rootRef = useRef(null), triggerRef = useRef(null), listRef = useRef(null);
    const selected = options.find(option => option.value === value);
    const close = () => { setOpen(false); triggerRef.current?.focus(); };
    useEffect(() => {
        if (!open) return undefined;
        const items = enabledOptions(listRef.current);
        (items.find(item => item.getAttribute('aria-selected') === 'true') || items[0])?.focus();
        const onPointerDown = event => { if (!rootRef.current?.contains(event.target)) setOpen(false); };
        const onKeyDown = event => { if (event.key === 'Escape') { setOpen(false); triggerRef.current?.focus(); } };
        document.addEventListener('pointerdown', onPointerDown);
        document.addEventListener('keydown', onKeyDown);
        return () => { document.removeEventListener('pointerdown', onPointerDown); document.removeEventListener('keydown', onKeyDown); };
    }, [open]);
    const onListKeyDown = event => {
        const items = enabledOptions(listRef.current);
        const index = items.indexOf(document.activeElement);
        const target = { ArrowDown: items[Math.min(index + 1, items.length - 1)], ArrowUp: items[Math.max(index - 1, 0)], Home: items[0], End: items.at(-1) }[event.key];
        if (target) { event.preventDefault(); target.focus(); } else if (event.key === 'Tab') setOpen(false);
    };
    return (
        <div ref={rootRef} className={cn('relative', className)}>
            <button ref={triggerRef} type="button" disabled={disabled} title={title} aria-haspopup="listbox" aria-expanded={open} onClick={() => setOpen(current => !current)}
                onKeyDown={event => { if (!open && (event.key === 'ArrowDown' || event.key === 'ArrowUp')) { event.preventDefault(); setOpen(true); } }} {...props}
                className="flex h-10 w-full items-center justify-between gap-2 rounded-lg border border-slate-700 bg-slate-950 px-3 text-left text-sm text-slate-200 outline-none transition hover:border-slate-600 focus:border-cyan-400 focus:ring-2 focus:ring-cyan-500/10 disabled:cursor-not-allowed disabled:opacity-60">
                <span className={cn('truncate', !selected && 'text-slate-500')}>{selected ? selected.label : placeholder}</span>
                <ChevronDown size={15} className={cn('shrink-0 text-slate-500 transition', open && 'rotate-180')} aria-hidden="true" />
            </button>
            {open && (
                <div ref={listRef} role="listbox" onKeyDown={onListKeyDown} className="absolute z-30 mt-1 max-h-56 w-full overflow-auto rounded-lg border border-slate-700 bg-slate-950 py-1 shadow-xl">
                    {options.map(option => (
                        <button key={option.value} type="button" role="option" aria-selected={option.value === value} disabled={option.disabled}
                            onClick={() => { onChange(option.value); close(); }}
                            className={cn('flex w-full items-start gap-2 px-3 py-2 text-left text-sm hover:bg-slate-800/80 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent',
                                option.value === value ? 'bg-cyan-500/10 text-cyan-100' : 'text-slate-200')}>
                            <span className="min-w-0 flex-1">
                                <span className="block truncate">{option.label}</span>
                                {option.detail && <span className="mt-0.5 block truncate text-[10px] text-slate-500">{option.detail}</span>}
                            </span>
                            {option.value === value && <Check size={14} className="mt-0.5 shrink-0 text-cyan-300" aria-hidden="true" />}
                        </button>
                    ))}
                    {!options.length && <div className="px-3 py-3 text-xs text-slate-500">No options available</div>}
                </div>
            )}
        </div>
    );
}

function isStructuredHelp(value) {
    return Boolean(
        value
        && typeof value === 'object'
        && !Array.isArray(value)
        && !React.isValidElement(value)
        && ('text' in value || 'formula' in value)
    );
}

export function Label({ className, children, help, helpFormula, required = false, ...props }) {
    const hasHelp = Boolean(help || helpFormula);
    const label = (
        <label
            className={cn('block text-xs font-semibold text-slate-600 dark:text-slate-400', hasHelp ? 'mb-0' : 'mb-1.5', className)}
            {...props}
        >
            {children}
            {required && (
                <span className="ml-0.5 text-rose-500" aria-hidden="true">*</span>
            )}
        </label>
    );
    if (!hasHelp) return label;
    return (
        <div className="relative mb-1.5 flex items-center gap-1.5">
            {label}
            <HelpTooltip label={`${typeof children === 'string' ? children : 'Field'} help`} formula={helpFormula}>
                {help}
            </HelpTooltip>
        </div>
    );
}

export const Input = React.forwardRef(function Input({ className, error, icon: Icon, variant, ...props }, ref) {
    if (!Icon) {
        return (
            <input
                ref={ref}
                className={cn(fieldBase, fieldVariants[variant], error && 'border-red-500 focus:border-red-500 focus:ring-red-500/40', className)}
                {...props}
            />
        );
    }
    return (
        <div className="relative">
            <Icon
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-theme-muted"
                aria-hidden="true"
            />
            <input
                ref={ref}
                className={cn(
                    fieldBase,
                    fieldVariants[variant],
                    'pl-9',
                    error && 'border-red-500 focus:border-red-500 focus:ring-red-500/40',
                    className
                )}
                {...props}
            />
        </div>
    );
});

export const Select = React.forwardRef(function Select({ className, error, children, icon: Icon, variant, ...props }, ref) {
    const decorated = Icon || variant === 'toolbar';
    const select = (
        <select
            ref={ref}
            className={cn(fieldBase, fieldVariants[variant], 'pr-8', decorated && 'appearance-none', Icon && 'pl-9',
                error && 'border-red-500 focus:border-red-500 focus:ring-red-500/40', className)}
            {...props}
        >
            {children}
        </select>
    );
    if (!decorated) return select;
    return (
        <div className="relative">
            {Icon && <Icon className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-theme-muted" aria-hidden="true" />}
            {select}
            <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3 w-3 -translate-y-1/2 text-theme-muted" aria-hidden="true" />
        </div>
    );
});

export const Textarea = React.forwardRef(function Textarea({ className, error, rows = 4, ...props }, ref) {
    return (
        <textarea
            ref={ref}
            rows={rows}
            className={cn(fieldBase, 'font-mono text-xs leading-relaxed', error && 'border-red-500 focus:border-red-500 focus:ring-red-500/40', className)}
            {...props}
        />
    );
});

export const Checkbox = React.forwardRef(function Checkbox(
    { className, label, variant = 'default', description, icon: Icon, iconClassName, badge, ...props },
    ref,
) {
    if (variant === 'tile') {
        const checked = Boolean(props.checked);
        const disabled = Boolean(props.disabled);
        const iconTone = disabled
            ? 'text-theme-muted'
            : iconClassName || (checked ? 'text-[var(--brand-accent)]' : 'text-theme-muted');
        return (
            <label
                className={cn(
                    'group block cursor-pointer select-none',
                    disabled && 'cursor-not-allowed opacity-60',
                    className,
                )}
            >
                <input
                    ref={ref}
                    type="checkbox"
                    className="peer sr-only"
                    {...props}
                />
                <span
                    className={cn(
                        'flex min-h-28 flex-col items-center justify-center gap-2.5 rounded-xl border p-5 text-center transition-all peer-focus-visible:ring-2 peer-focus-visible:ring-[var(--brand-accent)]/40',
                        checked
                            ? 'border-[var(--brand-accent)] bg-[color-mix(in_srgb,var(--brand-accent)_8%,var(--bg-card))] shadow-sm ring-1 ring-[color-mix(in_srgb,var(--brand-accent)_30%,transparent)]'
                            : disabled
                                ? 'border-theme-border bg-theme-bg/40'
                                : 'border-theme-border bg-theme-bg/40 hover:border-[color-mix(in_srgb,var(--brand-accent)_45%,var(--border-color))] hover:bg-theme-bg/70',
                    )}
                >
                    {Icon && (
                        <Icon
                            size={40}
                            className={cn('shrink-0', iconTone)}
                        />
                    )}
                    <span className="text-sm font-medium text-theme-text">{label}</span>
                    {badge}
                </span>
            </label>
        );
    }
    if (variant === 'card') {
        const checked = Boolean(props.checked);
        const disabled = Boolean(props.disabled);
        const iconTone = disabled
            ? 'text-theme-muted'
            : iconClassName || (checked ? 'text-[var(--brand-accent)]' : 'text-theme-muted');
        return (
            <label
                className={cn(
                    'group relative flex cursor-pointer select-none items-start gap-3.5 rounded-xl border p-3.5 transition-all',
                    checked
                        ? 'border-[var(--brand-accent)] bg-[color-mix(in_srgb,var(--brand-accent)_8%,var(--bg-card))] shadow-sm ring-1 ring-[color-mix(in_srgb,var(--brand-accent)_30%,transparent)]'
                        : 'border-theme-border bg-theme-bg/40 hover:border-[color-mix(in_srgb,var(--brand-accent)_45%,var(--border-color))] hover:bg-theme-bg/70',
                    disabled && 'cursor-not-allowed opacity-60',
                    className,
                )}
            >
                <input
                    ref={ref}
                    type="checkbox"
                    className="peer sr-only"
                    {...props}
                />
                <span
                    aria-hidden="true"
                    className={cn(
                        'mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-md border transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-[var(--brand-accent)]/40',
                        checked
                            ? 'border-[var(--brand-accent)] bg-[var(--brand-accent)] text-white'
                            : 'border-slate-300 bg-theme-card text-transparent group-hover:border-[var(--brand-accent)]/60 dark:border-slate-600',
                    )}
                >
                    <Check size={13} strokeWidth={2.75} />
                </span>
                {Icon && (
                    <span
                        aria-hidden="true"
                        className={cn(
                            'mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-lg border transition-colors',
                            checked
                                ? 'border-[color-mix(in_srgb,var(--brand-accent)_35%,transparent)] bg-[color-mix(in_srgb,var(--brand-accent)_14%,transparent)]'
                                : 'border-theme-border bg-theme-card',
                            iconTone,
                        )}
                    >
                        <Icon size={15} />
                    </span>
                )}
                <span className="min-w-0 flex-1 space-y-1">
                    <span className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-sm font-medium text-theme-text">{label}</span>
                        {badge}
                    </span>
                    {description && (
                        <span className="block text-xs leading-relaxed text-theme-muted">{description}</span>
                    )}
                </span>
            </label>
        );
    }
    const box = (
        <input
            ref={ref}
            type="checkbox"
            className={cn(
                'h-4 w-4 shrink-0 rounded border-slate-300 dark:border-slate-600 accent-emerald-600',
                'focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/40 dark:focus-visible:ring-[var(--brand-accent)]/40',
                className
            )}
            {...props}
        />
    );
    if (!label) return box;
    return (
        <label className="inline-flex items-center gap-2 text-sm text-theme-text cursor-pointer select-none">
            {box}
            <span>{label}</span>
        </label>
    );
});

export const Radio = React.forwardRef(function Radio(
    { className, label, variant = 'default', icon: Icon, iconClassName, badge, ...props },
    ref,
) {
    if (variant === 'card') {
        const checked = Boolean(props.checked);
        const disabled = Boolean(props.disabled);
        return (
            <label
                onClick={(event) => { if (disabled) event.preventDefault(); }}
                className={cn('block select-none', disabled ? 'cursor-not-allowed' : 'cursor-pointer', className)}
            >
                <input ref={ref} type="radio" className="peer sr-only" {...props} />
                <span className={cn(
                    'flex items-center gap-3 rounded-lg border px-4 py-3 transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-[var(--brand-accent)]/40',
                    checked
                        ? 'border-[var(--brand-accent)] bg-[color-mix(in_srgb,var(--brand-accent)_8%,var(--bg-card))] ring-1 ring-[color-mix(in_srgb,var(--brand-accent)_30%,transparent)]'
                        : disabled
                            ? 'border-theme-border bg-theme-bg/40 opacity-60'
                            : 'border-theme-border bg-theme-bg/40 hover:border-[color-mix(in_srgb,var(--brand-accent)_45%,var(--border-color))] hover:bg-theme-bg/70',
                )}>
                    {Icon && (
                        <Icon className={cn(
                            'h-6 w-6 shrink-0',
                            disabled ? 'text-theme-muted grayscale' : (iconClassName || 'text-theme-text'),
                        )} />
                    )}
                    <span className={cn(
                        'min-w-0 flex-1 text-sm font-medium',
                        disabled && !checked ? 'text-theme-muted' : 'text-theme-text',
                    )}>
                        {label}
                    </span>
                    {badge}
                </span>
            </label>
        );
    }
    const input = (
        <input
            ref={ref}
            type="radio"
            className={cn(
                'h-4 w-4 shrink-0 border-slate-300 accent-emerald-600 dark:border-slate-600',
                'focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/40 dark:focus-visible:ring-[var(--brand-accent)]/40',
                className,
            )}
            {...props}
        />
    );
    if (!label) return input;
    return (
        <label className={cn('inline-flex items-center gap-2 text-sm text-theme-text select-none', props.disabled ? 'cursor-not-allowed opacity-60' : 'cursor-pointer')}>
            {input}
            <span>{label}</span>
        </label>
    );
});

export function HelpTooltip({
    label,
    children,
    formula,
    trigger,
    className,
    iconSize = 14,
    tooltipClassName,
    align,
    placement = 'bottom',
    asSpan = false,
    nonInteractive = false,
}) {
    const helpId = React.useId();
    const useSpanTrigger = Boolean(asSpan || nonInteractive);
    const structured = isStructuredHelp(children);
    const body = structured ? children.text : children;
    const resolvedFormula = formula ?? (structured ? children.formula : undefined);
    const hasFormula = typeof resolvedFormula === 'string' && resolvedFormula.trim().length > 0;
    const widthClassName = hasFormula ? 'w-72 max-w-[min(22rem,85vw)]' : 'w-64 max-w-[min(18rem,80vw)]';
    const positioningClassName = align
        ? cn(
            placement === 'top' ? 'bottom-full pb-1.5' : 'top-full pt-1.5',
            align === 'end' ? 'right-0' : align === 'center' ? 'left-1/2 -translate-x-1/2' : 'left-0',
            widthClassName,
            tooltipClassName,
        )
        : (tooltipClassName ?? (hasFormula ? 'left-0 top-full pt-1 w-72 max-w-[min(22rem,85vw)]' : 'inset-x-0 top-full pt-1'));

    return (
        <span className={cn('group inline-flex', align && 'relative', className)}>
            {trigger ? React.cloneElement(trigger, { 'aria-describedby': helpId }) : useSpanTrigger ? (
                <span
                    tabIndex={0}
                    aria-label={label}
                    aria-describedby={helpId}
                    onClick={(e) => e.stopPropagation()}
                    onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') e.stopPropagation(); }}
                    className="inline-flex cursor-help rounded-full p-0.5 text-theme-muted hover:text-theme-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/40 dark:focus-visible:ring-[var(--brand-accent)]/40"
                >
                    <CircleHelp size={iconSize} aria-hidden="true" />
                </span>
            ) : (
                <button
                    type="button"
                    aria-label={label}
                    aria-describedby={helpId}
                    className="inline-flex rounded-full p-0.5 text-theme-muted hover:text-theme-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/40 dark:focus-visible:ring-[var(--brand-accent)]/40"
                >
                    <CircleHelp size={iconSize} aria-hidden="true" />
                </button>
            )}
            <span
                className={cn(
                    'invisible pointer-events-none absolute z-50 whitespace-normal group-hover:visible group-focus-within:visible group-hover:pointer-events-auto group-focus-within:pointer-events-auto',
                    positioningClassName,
                )}
            >
                <span
                    id={helpId}
                    role="tooltip"
                    className="lens-help-tooltip block rounded-lg border border-theme-border bg-theme-card p-3 text-xs font-sans font-normal normal-case tracking-normal leading-relaxed text-left text-theme-text shadow-lg"
                >
                    {body}
                    {hasFormula && (
                        <span className="lens-help-formula mt-2 block border-t border-theme-border pt-2">
                            <span className="mb-1 block text-[10px] font-semibold uppercase tracking-wider text-theme-text/70">
                                Formula
                            </span>
                            <code className="block whitespace-pre-wrap break-words rounded border border-theme-border/60 bg-theme-bg/70 px-2 py-1 font-mono text-[11px] leading-snug text-theme-text">
                                {resolvedFormula}
                            </code>
                        </span>
                    )}
                </span>
            </span>
        </span>
    );
}

const ALERT_MAX_LENGTH = 90;

function truncateAlertMessage(raw) {
    const collapsed = String(raw ?? '').replace(/\s+/g, ' ').trim();
    if (!collapsed) return '';
    if (collapsed.length <= ALERT_MAX_LENGTH) return collapsed;
    return `${collapsed.slice(0, ALERT_MAX_LENGTH - 3).trimEnd()}...`;
}

/**
 * Normalize, deduplicate, sort critical-first, and cap chart/panel alert items.
 * Preserves the first (richer) message on dedup key collision while upgrading severity to 'critical'.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function normalizeChartAlerts(alerts, maxItems = 5) {
    if (!Array.isArray(alerts) || alerts.length === 0) return [];
    const limit = Number.isFinite(Number(maxItems)) ? Math.max(0, Math.floor(Number(maxItems))) : 5;
    if (limit === 0) return [];

    const byKey = new Map();
    for (let i = 0; i < alerts.length; i += 1) {
        const item = alerts[i];
        if (!item || typeof item !== 'object') continue;
        const severity = item.severity === 'critical' || item.severity === 'warning' ? item.severity : null;
        if (!severity) continue;
        const message = truncateAlertMessage(item.message);
        if (!message) continue;
        const dedupKey = (typeof item.key === 'string' && item.key.trim())
            ? item.key.trim()
            : message.toLowerCase();
        const existing = byKey.get(dedupKey);
        if (existing) {
            if (severity === 'critical' && existing.severity !== 'critical') {
                existing.severity = 'critical';
            }
        } else {
            byKey.set(dedupKey, { severity, message, key: dedupKey, _idx: i });
        }
    }

    const sorted = Array.from(byKey.values()).sort((a, b) => {
        if (a.severity !== b.severity) return a.severity === 'critical' ? -1 : 1;
        return a._idx - b._idx;
    });

    return sorted.slice(0, limit).map(({ severity, message, key }) => ({ severity, message, key }));
}

function isNodeInside(container, target) {
    if (!container || !target) return false;
    if (typeof container.contains === 'function') return container.contains(target);
    let cur = target;
    while (cur) {
        if (cur === container) return true;
        cur = cur.parentNode || null;
    }
    return false;
}

function computeAlertPopoverStyle(triggerEl, itemCount = 1) {
    const vw = (typeof window !== 'undefined' && Number.isFinite(window.innerWidth) && window.innerWidth > 0)
        ? window.innerWidth
        : 1280;
    const vh = (typeof window !== 'undefined' && Number.isFinite(window.innerHeight) && window.innerHeight > 0)
        ? window.innerHeight
        : 800;
    const rect = typeof triggerEl?.getBoundingClientRect === 'function'
        ? triggerEl.getBoundingClientRect()
        : { left: 8, right: 28, top: 8, bottom: 28, width: 20, height: 20 };
    const popWidth = Math.min(288, Math.max(200, vw - 16));
    const estHeight = Math.min(280, 44 + itemCount * 24);
    const left = Math.min(Math.max(8, rect.left), Math.max(8, vw - popWidth - 8));
    const spaceBelow = vh - rect.bottom - 8;
    const openUp = spaceBelow < estHeight && rect.top > spaceBelow;
    const top = openUp
        ? Math.max(8, rect.top - estHeight - 6)
        : Math.min(Math.max(8, vh - estHeight - 8), rect.bottom + 6);
    return { left: `${Math.round(left)}px`, top: `${Math.round(top)}px` };
}

/**
 * Compact red/amber exclamation icon badge with portal popover listing chart/panel issues.
 */
export function AlertTooltip({ alerts, label = 'Chart issues', iconSize = 13, className, maxItems = 5 }) {
    const items = normalizeChartAlerts(alerts, maxItems);
    const tipId = React.useId();
    const triggerRef = useRef(null);
    const popoverRef = useRef(null);
    const [hovered, setHovered] = useState(false);
    const [focused, setFocused] = useState(false);
    const [pinned, setPinned] = useState(false);
    const [position, setPosition] = useState(null);

    const open = items.length > 0 && (hovered || focused || pinned);
    const itemCount = items.length;

    const updatePosition = () => {
        setPosition(computeAlertPopoverStyle(triggerRef.current, itemCount));
    };

    useEffect(() => {
        if (!open) return undefined;
        if (typeof window === 'undefined' || typeof window.addEventListener !== 'function') return undefined;

        const onKeyDown = (event) => {
            if (event?.key === 'Escape') {
                setHovered(false);
                setFocused(false);
                setPinned(false);
            }
        };
        const onMouseDown = (event) => {
            const target = event?.target;
            if (!isNodeInside(triggerRef.current, target) && !isNodeInside(popoverRef.current, target)) {
                setHovered(false);
                setFocused(false);
                setPinned(false);
            }
        };
        const onViewportChange = () => {
            setPosition(computeAlertPopoverStyle(triggerRef.current, itemCount));
        };

        window.addEventListener('keydown', onKeyDown);
        window.addEventListener('mousedown', onMouseDown);
        window.addEventListener('resize', onViewportChange);
        window.addEventListener('scroll', onViewportChange, true);
        return () => {
            if (typeof window.removeEventListener === 'function') {
                window.removeEventListener('keydown', onKeyDown);
                window.removeEventListener('mousedown', onMouseDown);
                window.removeEventListener('resize', onViewportChange);
                window.removeEventListener('scroll', onViewportChange, true);
            }
        };
    }, [open, itemCount]);

    if (items.length === 0) return null;

    const topSeverity = items.some((a) => a.severity === 'critical') ? 'critical' : 'warning';
    const ariaLabel = `${label}: ${items.length} ${topSeverity === 'critical' ? 'critical ' : ''}issue${items.length === 1 ? '' : 's'}`;
    const canPortal = open && typeof document !== 'undefined' && Boolean(document.body);

    return (
        <>
            <button
                ref={triggerRef}
                type="button"
                data-chart-alert={topSeverity}
                data-chart-alert-count={items.length}
                aria-label={ariaLabel}
                aria-expanded={open}
                aria-describedby={open ? tipId : undefined}
                onMouseEnter={() => {
                    updatePosition();
                    setHovered(true);
                }}
                onMouseLeave={() => setHovered(false)}
                onFocus={() => {
                    updatePosition();
                    setFocused(true);
                }}
                onBlur={() => setFocused(false)}
                onClick={(e) => {
                    e.stopPropagation();
                    updatePosition();
                    setPinned((prev) => !prev);
                }}
                onKeyDown={(e) => {
                    if (e.key === 'Escape' && open) {
                        e.stopPropagation();
                        setHovered(false);
                        setFocused(false);
                        setPinned(false);
                    }
                }}
                className={cn(
                    'inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full border transition-colors focus-visible:outline-none focus-visible:ring-2',
                    topSeverity === 'critical'
                        ? 'text-rose-600 dark:text-rose-400 bg-rose-500/10 border-rose-500/30 hover:bg-rose-500/20 focus-visible:ring-rose-500/40'
                        : 'text-amber-600 dark:text-amber-400 bg-amber-500/10 border-amber-500/30 hover:bg-amber-500/20 focus-visible:ring-amber-500/40',
                    className,
                )}
            >
                {topSeverity === 'critical' ? (
                    <AlertCircle size={iconSize} aria-hidden="true" />
                ) : (
                    <AlertTriangle size={iconSize} aria-hidden="true" />
                )}
            </button>
            {canPortal && createPortal(
                <div
                    ref={popoverRef}
                    id={tipId}
                    role="tooltip"
                    data-chart-alert-popover={topSeverity}
                    style={position || { left: '8px', top: '8px' }}
                    onMouseEnter={() => setHovered(true)}
                    onMouseLeave={() => setHovered(false)}
                    className="fixed z-50 w-72 max-w-[min(22rem,88vw)] rounded-lg border border-theme-border bg-theme-card p-2.5 text-left text-xs text-theme-text shadow-xl"
                >
                    <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-theme-muted">
                        Issues ({items.length})
                    </div>
                    <ul className="space-y-1">
                        {items.map((item) => (
                            <li key={item.key} className="flex items-start gap-1.5 leading-snug text-theme-text">
                                <span
                                    aria-hidden="true"
                                    className={cn(
                                        'mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full',
                                        item.severity === 'critical' ? 'bg-rose-500' : 'bg-amber-500',
                                    )}
                                />
                                <span>{item.message}</span>
                            </li>
                        ))}
                    </ul>
                </div>,
                document.body,
            )}
        </>
    );
}

export const IssueBadge = AlertTooltip;
