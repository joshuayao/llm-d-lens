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

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Loader2, ZoomIn, ZoomOut } from 'lucide-react';
import { cn } from '../../lib/cn';
import { AlertTooltip, HelpTooltip, normalizeChartAlerts } from '../FormControls';

const DEFAULT_FALLBACK_MARGINS = { left: 56, right: 16, top: 12, bottom: 28 };
const EMPTY_ZOOM_ENTRIES = {};
const SNAP_FULL_RATIO = 0.995;
const ZOOM_OUT_SNAP_FULL_RATIO = 0.98;
const MIN_BOX_DRAG_PX = 6;
const MIN_PAN_DRAG_PX = 4;
const X_AXIS_STRIP_HEIGHT_PX = 34;

function toFiniteTime(value) {
    if (value === null || value === undefined || typeof value === 'boolean') return null;
    if (typeof value === 'string' && value.trim() === '') return null;
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : null;
}

function normalizeFullDomain(domain) {
    if (!Array.isArray(domain) || domain.length < 2) return null;
    const lo = toFiniteTime(domain[0]);
    const hi = toFiniteTime(domain[1]);
    if (lo === null || hi === null || hi <= lo) return null;
    return [lo, hi];
}

function domainsEqual(a, b) {
    if (a === b) return true;
    if (!Array.isArray(a) || !Array.isArray(b)) return false;
    return a[0] === b[0] && a[1] === b[1];
}

/**
 * Compute finite numeric time bounds `[minT, maxT]` from `explicitDomain` or `data`.
 * Returns `null` when no valid non-degenerate range (`maxT > minT`) exists.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function computeTimeExtent(data, timeKey = 't', explicitDomain = null) {
    const explicit = normalizeFullDomain(explicitDomain);
    if (explicit) return explicit;
    if (!Array.isArray(data) || data.length === 0) return null;
    let minT = Infinity;
    let maxT = -Infinity;
    for (let i = 0; i < data.length; i += 1) {
        const t = toFiniteTime(data[i]?.[timeKey]);
        if (t === null) continue;
        if (t < minT) minT = t;
        if (t > maxT) maxT = t;
    }
    if (!Number.isFinite(minT) || !Number.isFinite(maxT) || maxT <= minT) return null;
    return [minT, maxT];
}

/** Resolve minimum zoom span so time-axis ticks never collapse to zero width. */
// eslint-disable-next-line react-refresh/only-export-components
export function resolveMinTimeSpan(fullMin, fullMax) {
    const fullSpan = fullMax - fullMin;
    if (!Number.isFinite(fullSpan) || fullSpan <= 0) return 0;
    return Math.min(fullSpan, Math.max(fullSpan / 500, 0.05));
}

/**
 * Clamp `[nextMin, nextMax]` into `[fullMin, fullMax]`, preserving span when shifting
 * past bounds, enforcing `resolveMinTimeSpan`, and snapping to `null` (unzoomed) at >= 99.5% span.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function clampTimeViewDomain(nextMin, nextMax, fullMin, fullMax) {
    if (!Number.isFinite(fullMin) || !Number.isFinite(fullMax) || fullMax <= fullMin) return null;
    if (!Number.isFinite(nextMin) || !Number.isFinite(nextMax)) return null;
    const fullSpan = fullMax - fullMin;
    const minSpan = resolveMinTimeSpan(fullMin, fullMax);
    let lo = Math.min(nextMin, nextMax);
    let hi = Math.max(nextMin, nextMax);
    let span = hi - lo;
    if (span >= fullSpan * SNAP_FULL_RATIO) return null;
    if (span < minSpan) {
        const mid = (lo + hi) / 2;
        lo = mid - minSpan / 2;
        hi = mid + minSpan / 2;
        span = minSpan;
    }
    if (lo < fullMin) {
        lo = fullMin;
        hi = Math.min(fullMax, lo + span);
    }
    if (hi > fullMax) {
        hi = fullMax;
        lo = Math.max(fullMin, hi - span);
    }
    if ((hi - lo) >= fullSpan * SNAP_FULL_RATIO) return null;
    return [lo, hi];
}

/** Zoom around `anchorFraction` in `[0, 1]` using wheel `deltaY` (negative zooms in). */
// eslint-disable-next-line react-refresh/only-export-components
export function zoomTimeDomainAtAnchor(currentDomain, fullDomain, anchorFraction, deltaY) {
    const full = normalizeFullDomain(fullDomain);
    if (!full) return null;
    const [fullMin, fullMax] = full;
    const cur = normalizeFullDomain(currentDomain) ?? full;
    const [curMin, curMax] = cur;
    const curSpan = curMax - curMin;
    const fullSpan = fullMax - fullMin;
    const minSpan = resolveMinTimeSpan(fullMin, fullMax);
    const u = Math.min(1, Math.max(0, Number.isFinite(anchorFraction) ? anchorFraction : 0.5));
    const clampedDelta = Math.min(120, Math.max(-120, Number.isFinite(deltaY) ? deltaY : 0));
    if (clampedDelta === 0) {
        return normalizeFullDomain(currentDomain) ? [curMin, curMax] : null;
    }
    const factor = Math.exp(clampedDelta * 0.0025);
    const anchorT = curMin + u * curSpan;
    const nextSpan = Math.min(fullSpan, Math.max(minSpan, curSpan * factor));
    const snapRatio = clampedDelta > 0 ? ZOOM_OUT_SNAP_FULL_RATIO : SNAP_FULL_RATIO;
    if (nextSpan >= fullSpan * snapRatio) return null;
    const clamped = clampTimeViewDomain(anchorT - u * nextSpan, anchorT + (1 - u) * nextSpan, fullMin, fullMax);
    if (!clamped || (clamped[1] - clamped[0]) >= fullSpan * snapRatio) return null;
    return clamped;
}

/** Pan a zoomed `viewDomain` by `-deltaFraction * span`, clamped within `fullDomain`. */
// eslint-disable-next-line react-refresh/only-export-components
export function panTimeDomainByFraction(viewDomain, fullDomain, deltaFraction) {
    const view = normalizeFullDomain(viewDomain);
    const full = normalizeFullDomain(fullDomain);
    if (!view || !full) return null;
    const [vMin, vMax] = view;
    const [fullMin, fullMax] = full;
    const span = vMax - vMin;
    const fullSpan = fullMax - fullMin;
    if (span >= fullSpan * SNAP_FULL_RATIO) return null;
    const df = Number.isFinite(deltaFraction) ? deltaFraction : 0;
    const shift = -df * span;
    let nextMin = vMin + shift;
    let nextMax = vMax + shift;
    if (nextMin < fullMin) {
        nextMin = fullMin;
        nextMax = Math.min(fullMax, fullMin + span);
    }
    if (nextMax > fullMax) {
        nextMax = fullMax;
        nextMin = Math.max(fullMin, fullMax - span);
    }
    return [nextMin, nextMax];
}

/** Zoom into `[fracA, fracB]` relative to `currentDomain`, clamped to `fullDomain`. */
// eslint-disable-next-line react-refresh/only-export-components
export function boxZoomTimeDomain(currentDomain, fullDomain, fracA, fracB) {
    const full = normalizeFullDomain(fullDomain);
    if (!full) return null;
    const [fullMin, fullMax] = full;
    const cur = normalizeFullDomain(currentDomain) ?? full;
    const [curMin, curMax] = cur;
    const curSpan = curMax - curMin;
    const uA = Math.min(1, Math.max(0, Number.isFinite(fracA) ? fracA : 0));
    const uB = Math.min(1, Math.max(0, Number.isFinite(fracB) ? fracB : 0));
    const uMin = Math.min(uA, uB);
    const uMax = Math.max(uA, uB);
    return clampTimeViewDomain(curMin + uMin * curSpan, curMin + uMax * curSpan, fullMin, fullMax);
}

/**
 * Slice time-series rows to `viewDomain` in a single O(N) pass.
 * Returns `data` by reference when unzoomed (`!viewDomain`).
 */
// eslint-disable-next-line react-refresh/only-export-components
export function sliceTimeSeriesWithPadding(data, viewDomain, timeKey = 't', { includeBoundaryPadding = true } = {}) {
    const view = normalizeFullDomain(viewDomain);
    if (!view || !Array.isArray(data) || data.length === 0) return data;
    const [vMin, vMax] = view;
    let leftPad = null;
    let leftPadT = -Infinity;
    let rightPad = null;
    let rightPadT = Infinity;
    const inside = [];
    for (let i = 0; i < data.length; i += 1) {
        const row = data[i];
        const t = toFiniteTime(row?.[timeKey]);
        if (t === null) continue;
        if (t < vMin) {
            if (includeBoundaryPadding && t > leftPadT) {
                leftPadT = t;
                leftPad = row;
            }
        } else if (t > vMax) {
            if (includeBoundaryPadding && t < rightPadT) {
                rightPadT = t;
                rightPad = row;
            }
        } else {
            inside.push(row);
        }
    }
    if (!includeBoundaryPadding) return inside;
    const out = [];
    if (leftPad) out.push(leftPad);
    for (let i = 0; i < inside.length; i += 1) out.push(inside[i]);
    if (rightPad) out.push(rightPad);
    return out;
}

/** Intersect a vertical phase `ReferenceArea` `[x1, x2]` with `viewDomain`. */
// eslint-disable-next-line react-refresh/only-export-components
export function clampTimeRefArea(x1, x2, viewDomain) {
    const view = normalizeFullDomain(viewDomain);
    if (!view) return { x1, x2 };
    const [vMin, vMax] = view;
    const a = toFiniteTime(x1);
    const b = toFiniteTime(x2);
    if (a === null || b === null) return null;
    const c1 = Math.max(Math.min(a, b), vMin);
    const c2 = Math.min(Math.max(a, b), vMax);
    if (c2 <= c1) return null;
    return { x1: c1, x2: c2 };
}

/** Return true if a vertical `ReferenceLine` at `x` lies inside `viewDomain` (or unzoomed). */
// eslint-disable-next-line react-refresh/only-export-components
export function isTimeRefLineVisible(x, viewDomain) {
    const view = normalizeFullDomain(viewDomain);
    if (!view) return true;
    const [vMin, vMax] = view;
    const val = toFiniteTime(x);
    return val !== null && val >= vMin && val <= vMax;
}

function reconcileViewDomain(viewDomain, fullDomain, live) {
    const view = normalizeFullDomain(viewDomain);
    const full = normalizeFullDomain(fullDomain);
    if (!view || !full) return null;
    const [vMin, vMax] = view;
    const [fullMin, fullMax] = full;
    if (vMax <= fullMin || vMin >= fullMax) return null;
    if (live) {
        if (vMin >= fullMin && vMax <= fullMax) return viewDomain;
        return clampTimeViewDomain(Math.max(vMin, fullMin), Math.min(vMax, fullMax), fullMin, fullMax);
    }
    if (vMin >= fullMin && vMax <= fullMax && (vMax - vMin) < (fullMax - fullMin) * SNAP_FULL_RATIO) {
        return viewDomain;
    }
    return clampTimeViewDomain(vMin, vMax, fullMin, fullMax);
}

function buildZoomController({
    fullDomain,
    viewDomain,
    defaultDomain,
    mode,
    setMode,
    setViewDomain,
    zoomAt,
    zoomIn,
    zoomOut,
    panBy,
    boxZoom,
    reset,
    live,
}) {
    const canZoom = Boolean(fullDomain && fullDomain[1] > fullDomain[0]);
    const isZoomed = Boolean(viewDomain);
    return {
        fullDomain,
        viewDomain,
        isZoomed,
        canZoom,
        mode: isZoomed && mode === 'pan' ? 'pan' : 'box',
        setMode,
        setViewDomain,
        zoomAt,
        zoomIn,
        zoomOut,
        panBy,
        boxZoom,
        reset,
        xDomain: viewDomain ?? defaultDomain,
        sliceData: (data, timeKey = 't', opts) => sliceTimeSeriesWithPadding(data, viewDomain, timeKey, opts),
        clampArea: (x1, x2) => clampTimeRefArea(x1, x2, viewDomain),
        isLineVisible: (x) => isTimeRefLineVisible(x, viewDomain),
        live: Boolean(live),
    };
}

/**
 * React hook managing time-axis zoom/pan/box-select state for a single chart.
 * When `live` is true, unzoomed charts auto-follow incoming data while zoomed windows stay locked.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function useTimeAxisZoom({ fullDomain, defaultDomain = ['dataMin', 'dataMax'], resetKey = undefined, live = false } = {}) {
    const normalizedFull = normalizeFullDomain(fullDomain);
    const [zoomState, setZoomState] = useState({ viewDomain: null, mode: 'box' });
    const [prevResetKey, setPrevResetKey] = useState(resetKey);

    const resetChanged = !Object.is(prevResetKey, resetKey);
    if (resetChanged) {
        setPrevResetKey(resetKey);
        if (zoomState.viewDomain !== null || zoomState.mode !== 'box') {
            setZoomState({ viewDomain: null, mode: 'box' });
        }
    }

    const effectiveViewDomain = resetChanged ? null : reconcileViewDomain(zoomState.viewDomain, normalizedFull, live);
    const effectiveMode = effectiveViewDomain && !resetChanged && zoomState.mode === 'pan' ? 'pan' : 'box';
    if (!resetChanged && (!domainsEqual(effectiveViewDomain, zoomState.viewDomain) || effectiveMode !== zoomState.mode)) {
        setZoomState({ viewDomain: effectiveViewDomain, mode: effectiveMode });
    }

    const fullDomainRef = useRef(normalizedFull);
    const liveRef = useRef(Boolean(live));
    useEffect(() => {
        fullDomainRef.current = normalizedFull;
        liveRef.current = Boolean(live);
    });

    const setMode = useCallback((nextOrFn) => {
        setZoomState((prev) => {
            const fd = fullDomainRef.current;
            const curView = reconcileViewDomain(prev.viewDomain, fd, liveRef.current);
            if (!curView) {
                return prev.viewDomain === null && prev.mode === 'box'
                    ? prev
                    : { viewDomain: null, mode: 'box' };
            }
            const rawMode = typeof nextOrFn === 'function' ? nextOrFn(prev.mode) : nextOrFn;
            const nextMode = rawMode === 'pan' ? 'pan' : 'box';
            if (nextMode === prev.mode && domainsEqual(curView, prev.viewDomain)) return prev;
            return { viewDomain: curView, mode: nextMode };
        });
    }, [setZoomState]);

    const applyViewDomain = useCallback((computeNext) => {
        setZoomState((prev) => {
            const fd = fullDomainRef.current;
            const curView = reconcileViewDomain(prev.viewDomain, fd, liveRef.current);
            const nextView = fd ? computeNext(curView, fd, liveRef.current) : null;
            const nextMode = nextView && curView ? prev.mode : 'box';
            if (domainsEqual(nextView, prev.viewDomain) && nextMode === prev.mode) return prev;
            return { viewDomain: nextView, mode: nextMode };
        });
    }, [setZoomState]);

    const setViewDomain = useCallback((nextOrUpdater) => {
        applyViewDomain((curView, fd, isLive) => {
            const rawNext = typeof nextOrUpdater === 'function' ? nextOrUpdater(curView) : nextOrUpdater;
            if (!rawNext) return null;
            return reconcileViewDomain(rawNext, fd, isLive);
        });
    }, [applyViewDomain]);

    const zoomAt = useCallback((anchorFraction, deltaY) => {
        applyViewDomain((curView, fd) => zoomTimeDomainAtAnchor(curView, fd, anchorFraction, deltaY));
    }, [applyViewDomain]);

    const zoomIn = useCallback(() => {
        applyViewDomain((curView, fd) => zoomTimeDomainAtAnchor(curView, fd, 0.5, -120));
    }, [applyViewDomain]);

    const zoomOut = useCallback(() => {
        applyViewDomain((curView, fd) => zoomTimeDomainAtAnchor(curView, fd, 0.5, 120));
    }, [applyViewDomain]);

    const panBy = useCallback((deltaFraction) => {
        applyViewDomain((curView, fd) => panTimeDomainByFraction(curView, fd, deltaFraction));
    }, [applyViewDomain]);

    const boxZoom = useCallback((fracA, fracB) => {
        applyViewDomain((curView, fd) => boxZoomTimeDomain(curView, fd, fracA, fracB));
    }, [applyViewDomain]);

    const reset = useCallback(() => {
        setZoomState((prev) => (prev.viewDomain === null && prev.mode === 'box' ? prev : { viewDomain: null, mode: 'box' }));
    }, [setZoomState]);

    const fullMin = normalizedFull ? normalizedFull[0] : null;
    const fullMax = normalizedFull ? normalizedFull[1] : null;
    const viewMin = effectiveViewDomain ? effectiveViewDomain[0] : null;
    const viewMax = effectiveViewDomain ? effectiveViewDomain[1] : null;
    const liveFlag = Boolean(live);

    return useMemo(() => {
        const fd = fullMin !== null && fullMax !== null ? [fullMin, fullMax] : null;
        const vd = viewMin !== null && viewMax !== null ? [viewMin, viewMax] : null;
        return {
            fullDomain: fd,
            viewDomain: vd,
            isZoomed: Boolean(vd),
            canZoom: Boolean(fd && fd[1] > fd[0]),
            mode: effectiveMode,
            setMode,
            setViewDomain,
            zoomAt,
            zoomIn,
            zoomOut,
            panBy,
            boxZoom,
            reset,
            xDomain: vd ?? defaultDomain,
            sliceData: (data, timeKey = 't', opts) => sliceTimeSeriesWithPadding(data, vd, timeKey, opts),
            clampArea: (x1, x2) => clampTimeRefArea(x1, x2, vd),
            isLineVisible: (x) => isTimeRefLineVisible(x, vd),
            live: liveFlag,
        };
    }, [fullMin, fullMax, viewMin, viewMax, defaultDomain, effectiveMode, setMode, setViewDomain, zoomAt, zoomIn, zoomOut, panBy, boxZoom, reset, liveFlag]);
}

/**
 * Single-hook map manager for dynamic chart lists (e.g. `.map()` role or residency cards)
 * without violating Rules of Hooks.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function useTimeAxisZoomMap({ resetKey = undefined } = {}) {
    const [entries, setEntries] = useState(EMPTY_ZOOM_ENTRIES);
    const [prevResetKey, setPrevResetKey] = useState(resetKey);

    const resetChanged = !Object.is(prevResetKey, resetKey);
    if (resetChanged) {
        setPrevResetKey(resetKey);
        if (Object.keys(entries).length > 0) setEntries(EMPTY_ZOOM_ENTRIES);
    }
    const activeEntries = resetChanged ? EMPTY_ZOOM_ENTRIES : entries;

    const specsRef = useRef({});

    const updateEntry = useCallback((key, updater) => {
        setEntries((prev) => {
            const current = prev[key] || { viewDomain: null, mode: 'box' };
            const spec = specsRef.current[key] || { fullDomain: null, live: false };
            const curView = reconcileViewDomain(current.viewDomain, spec.fullDomain, spec.live);
            const curMode = curView && current.mode === 'pan' ? 'pan' : 'box';
            const rawNext = updater({ viewDomain: curView, mode: curMode }, spec);
            if (!rawNext) return prev;
            const nextView = rawNext.viewDomain ?? null;
            const nextMode = nextView ? (rawNext.mode === 'pan' ? 'pan' : 'box') : 'box';
            if (domainsEqual(nextView, current.viewDomain) && nextMode === current.mode) {
                return prev;
            }
            return { ...prev, [key]: { viewDomain: nextView, mode: nextMode } };
        });
    }, []);

    const forChart = useCallback((key, { fullDomain, defaultDomain = ['dataMin', 'dataMax'], live = false } = {}) => {
        const normalizedFull = normalizeFullDomain(fullDomain);
        specsRef.current[key] = { fullDomain: normalizedFull, live: Boolean(live) };
        const entry = activeEntries[key] || { viewDomain: null, mode: 'box' };
        const effectiveViewDomain = reconcileViewDomain(entry.viewDomain, normalizedFull, live);
        const effectiveMode = effectiveViewDomain && entry.mode === 'pan' ? 'pan' : 'box';

        return buildZoomController({
            fullDomain: normalizedFull,
            viewDomain: effectiveViewDomain,
            defaultDomain,
            mode: effectiveMode,
            setMode: (nextModeOrFn) => updateEntry(key, (cur) => {
                if (!cur.viewDomain) return { viewDomain: null, mode: 'box' };
                const rawMode = typeof nextModeOrFn === 'function' ? nextModeOrFn(cur.mode) : nextModeOrFn;
                return { viewDomain: cur.viewDomain, mode: rawMode === 'pan' ? 'pan' : 'box' };
            }),
            setViewDomain: (nextOrUpdater) => updateEntry(key, (cur, spec) => {
                const rawNext = typeof nextOrUpdater === 'function' ? nextOrUpdater(cur.viewDomain) : nextOrUpdater;
                return {
                    ...cur,
                    viewDomain: rawNext && spec.fullDomain ? reconcileViewDomain(rawNext, spec.fullDomain, spec.live) : null,
                };
            }),
            zoomAt: (anchorFraction, deltaY) => updateEntry(key, (cur, spec) => {
                if (!spec.fullDomain) return { viewDomain: null, mode: 'box' };
                return { ...cur, viewDomain: zoomTimeDomainAtAnchor(cur.viewDomain, spec.fullDomain, anchorFraction, deltaY) };
            }),
            zoomIn: () => updateEntry(key, (cur, spec) => {
                if (!spec.fullDomain) return { viewDomain: null, mode: 'box' };
                return { ...cur, viewDomain: zoomTimeDomainAtAnchor(cur.viewDomain, spec.fullDomain, 0.5, -120) };
            }),
            zoomOut: () => updateEntry(key, (cur, spec) => {
                if (!spec.fullDomain) return { viewDomain: null, mode: 'box' };
                return { ...cur, viewDomain: zoomTimeDomainAtAnchor(cur.viewDomain, spec.fullDomain, 0.5, 120) };
            }),
            panBy: (deltaFraction) => updateEntry(key, (cur, spec) => {
                if (!spec.fullDomain) return { viewDomain: null, mode: 'box' };
                return { ...cur, viewDomain: panTimeDomainByFraction(cur.viewDomain, spec.fullDomain, deltaFraction) };
            }),
            boxZoom: (fracA, fracB) => updateEntry(key, (cur, spec) => {
                if (!spec.fullDomain) return { viewDomain: null, mode: 'box' };
                return { ...cur, viewDomain: boxZoomTimeDomain(cur.viewDomain, spec.fullDomain, fracA, fracB) };
            }),
            reset: () => updateEntry(key, () => ({ viewDomain: null, mode: 'box' })),
            live,
        });
    }, [activeEntries, updateEntry]);

    return useMemo(() => ({ forChart }), [forChart]);
}

/** Compact zoom-out/zoom-in buttons and zoomed-only Box/Pan mode + Reset controls. */
export function TimeAxisZoomControls({ zoom, className }) {
    if (!zoom?.canZoom) return null;
    const isZoomed = Boolean(zoom.isZoomed);
    const mode = isZoomed && zoom.mode === 'pan' ? 'pan' : 'box';
    const buttonBase = 'px-2 py-0.5 rounded-md text-[10px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/50';
    const stepButtonBase = 'inline-flex items-center justify-center rounded-md p-1 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/50';
    const activeCls = 'bg-white dark:bg-slate-700 text-slate-900 dark:text-white shadow-sm';
    const inactiveCls = 'text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200';
    const enabledStepCls = 'text-slate-600 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-700 hover:text-slate-900 dark:hover:text-white';
    const disabledStepCls = 'text-slate-400 dark:text-slate-500 opacity-40 cursor-not-allowed';

    return (
        <div className={cn('inline-flex items-center gap-1.5', className)}>
            <div
                role="group"
                aria-label="Time axis zoom controls"
                className="inline-flex items-center rounded-lg border border-theme-border bg-slate-100 dark:bg-slate-900 p-0.5 gap-0.5"
            >
                <button
                    type="button"
                    aria-label="Zoom out time axis"
                    title="Zoom out time axis"
                    disabled={!isZoomed}
                    onClick={() => (zoom.zoomOut ? zoom.zoomOut() : zoom.zoomAt?.(0.5, 120))}
                    className={cn(stepButtonBase, isZoomed ? enabledStepCls : disabledStepCls)}
                >
                    <ZoomOut className="h-3 w-3" aria-hidden="true" />
                </button>
                <button
                    type="button"
                    aria-label="Zoom in time axis"
                    title="Zoom in time axis"
                    onClick={() => (zoom.zoomIn ? zoom.zoomIn() : zoom.zoomAt?.(0.5, -120))}
                    className={cn(stepButtonBase, enabledStepCls)}
                >
                    <ZoomIn className="h-3 w-3" aria-hidden="true" />
                </button>
            </div>
            {isZoomed && (
                <>
                    <div
                        role="group"
                        aria-label="Time axis zoom mode"
                        className="inline-flex items-center rounded-lg border border-theme-border bg-slate-100 dark:bg-slate-900 p-0.5 gap-0.5"
                    >
                        <button
                            type="button"
                            aria-pressed={mode === 'box'}
                            title="Drag on chart to zoom into selected time range"
                            onClick={() => zoom.setMode?.('box')}
                            className={cn(buttonBase, mode === 'box' ? activeCls : inactiveCls)}
                        >
                            Box
                        </button>
                        <button
                            type="button"
                            aria-pressed={mode === 'pan'}
                            title="Drag on chart to pan left/right across timeline"
                            onClick={() => zoom.setMode?.('pan')}
                            className={cn(buttonBase, mode === 'pan' ? activeCls : inactiveCls)}
                        >
                            Pan
                        </button>
                    </div>
                    <button
                        type="button"
                        aria-label="Reset time axis zoom"
                        title={zoom.live ? 'Reset to live timeline' : 'Reset to full timeline'}
                        onClick={() => zoom.reset?.()}
                        className="inline-flex items-center rounded-lg border border-theme-border bg-theme-card px-2 py-0.5 text-[10px] font-medium text-theme-text hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/50"
                    >
                        Reset
                    </button>
                </>
            )}
        </div>
    );
}

/**
 * Interactive viewport wrapper providing passive-false wheel zoom, Box/Pan drag,
 * Shift+drag inversion, middle-drag and bottom X-axis strip pan, and double-click reset.
 */
export function TimeAxisZoomViewport({ zoom, className, fallbackMargins, suppressClickRef, children }) {
    const viewportRef = useRef(null);
    const zoomRef = useRef(zoom);
    const fallbackRef = useRef(fallbackMargins);
    const suppressRef = useRef(suppressClickRef);
    const dragCleanupRef = useRef(null);
    const [selectionBox, setSelectionBox] = useState(null);

    useEffect(() => {
        zoomRef.current = zoom;
        fallbackRef.current = fallbackMargins;
        suppressRef.current = suppressClickRef;
    });

    const measurePlotRect = useCallback(() => {
        const viewportEl = viewportRef.current;
        if (!viewportEl || typeof viewportEl.getBoundingClientRect !== 'function') return null;
        const viewportRect = viewportEl.getBoundingClientRect();
        if (!viewportRect || viewportRect.width <= 0 || viewportRect.height <= 0) return null;

        const plotEl = typeof viewportEl.querySelector === 'function'
            ? (
                viewportEl.querySelector('[data-zoom-plot="true"]')
                || viewportEl.querySelector('.recharts-cartesian-grid-bg')
                || viewportEl.querySelector('.recharts-cartesian-grid')
            )
            : null;
        if (plotEl && typeof plotEl.getBoundingClientRect === 'function') {
            const rect = plotEl.getBoundingClientRect();
            if (rect && rect.width > 0 && rect.height > 0) {
                return { viewportRect, plotRect: rect };
            }
        }

        const m = { ...DEFAULT_FALLBACK_MARGINS, ...(fallbackRef.current || {}) };
        const left = viewportRect.left + m.left;
        const right = Math.max(left + 1, viewportRect.right - m.right);
        const top = viewportRect.top + m.top;
        const bottom = Math.max(top + 1, viewportRect.bottom - m.bottom);
        return {
            viewportRect,
            plotRect: {
                left,
                right,
                top,
                bottom,
                width: right - left,
                height: bottom - top,
            },
        };
    }, []);

    useEffect(() => {
        if (typeof window === 'undefined') return undefined;
        const el = viewportRef.current;
        if (!el || typeof el.addEventListener !== 'function') return undefined;

        const onWheel = (event) => {
            const currentZoom = zoomRef.current;
            if (!currentZoom?.canZoom) return;
            if (!Number.isFinite(event.deltaY) || event.deltaY === 0) return;
            const measured = measurePlotRect();
            if (!measured) return;
            const { viewportRect, plotRect } = measured;
            const { clientX, clientY } = event;
            if (!Number.isFinite(clientX) || !Number.isFinite(clientY)) return;
            const visibleLeft = Math.max(plotRect.left, viewportRect.left);
            const visibleRight = Math.min(plotRect.right, viewportRect.right);
            const visibleTop = Math.max(plotRect.top, viewportRect.top);
            const visibleBottom = Math.min(plotRect.bottom, viewportRect.bottom);
            if (visibleRight <= visibleLeft || visibleBottom <= visibleTop) return;
            if (
                clientX < visibleLeft
                || clientX > visibleRight
                || clientY < visibleTop
                || clientY > visibleBottom
            ) {
                return;
            }
            event.preventDefault?.();
            const u = Math.min(1, Math.max(0, (clientX - plotRect.left) / plotRect.width));
            currentZoom.zoomAt(u, event.deltaY);
        };

        el.addEventListener('wheel', onWheel, { passive: false });
        return () => {
            if (typeof el.removeEventListener === 'function') {
                el.removeEventListener('wheel', onWheel, { passive: false });
            }
        };
    }, [measurePlotRect]);

    useEffect(() => () => {
        dragCleanupRef.current?.();
        dragCleanupRef.current = null;
    }, []);

    const handleMouseDown = (event) => {
        if (typeof window === 'undefined') return;
        const currentZoom = zoomRef.current;
        if (!currentZoom?.canZoom) return;
        const measured = measurePlotRect();
        if (!measured) return;
        const { viewportRect, plotRect } = measured;
        const { clientX, clientY, button, shiftKey } = event;
        if (!Number.isFinite(clientX) || !Number.isFinite(clientY)) return;
        const visibleLeft = Math.max(plotRect.left, viewportRect.left);
        const visibleRight = Math.min(plotRect.right, viewportRect.right);
        const visibleTop = Math.max(plotRect.top, viewportRect.top);
        const visibleBottom = Math.min(plotRect.bottom, viewportRect.bottom);
        if (visibleRight <= visibleLeft) return;
        if (clientX < visibleLeft || clientX > visibleRight) return;

        const inPlot = visibleBottom > visibleTop && clientY >= visibleTop && clientY <= visibleBottom;
        const inAxisStrip = clientY > plotRect.bottom
            && clientY <= plotRect.bottom + X_AXIS_STRIP_HEIGHT_PX
            && clientY <= viewportRect.bottom;
        if (!inPlot && !inAxisStrip) return;

        let action = null;
        if (button === 1 || (button === 0 && inAxisStrip)) {
            action = 'pan';
        } else if (button === 0 && inPlot) {
            if (!currentZoom.isZoomed) {
                action = 'box';
            } else {
                action = currentZoom.mode === 'pan' ? (shiftKey ? 'box' : 'pan') : (shiftKey ? 'pan' : 'box');
            }
        }
        if (!action) return;
        if (action === 'pan' && !currentZoom.isZoomed) return;

        event.preventDefault?.();
        dragCleanupRef.current?.();

        const clampPlotX = (rawX) => Math.min(visibleRight, Math.max(visibleLeft, rawX));
        const startX = clampPlotX(clientX);
        let lastX = clientX;
        let didPanDrag = false;

        const selTop = Math.max(0, visibleTop - viewportRect.top);
        const selBottom = Math.min(viewportRect.height, visibleBottom - viewportRect.top);
        const selHeight = Math.max(0, selBottom - selTop);

        if (action === 'box' && selHeight > 0) {
            setSelectionBox({
                left: startX - viewportRect.left,
                width: 0,
                top: selTop,
                height: selHeight,
            });
        }

        const onMouseMove = (moveEvent) => {
            const moveX = moveEvent?.clientX;
            if (!Number.isFinite(moveX)) return;
            if (action === 'box') {
                const curX = clampPlotX(moveX);
                if (selHeight > 0) {
                    setSelectionBox({
                        left: Math.min(startX, curX) - viewportRect.left,
                        width: Math.abs(curX - startX),
                        top: selTop,
                        height: selHeight,
                    });
                }
            } else {
                const dx = moveX - lastX;
                if (Math.abs(moveX - clientX) >= MIN_PAN_DRAG_PX) didPanDrag = true;
                lastX = moveX;
                if (dx !== 0) {
                    zoomRef.current?.panBy(dx / plotRect.width);
                }
            }
        };

        const cleanup = () => {
            if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
                window.removeEventListener('mousemove', onMouseMove);
                window.removeEventListener('mouseup', onMouseUp);
            }
            dragCleanupRef.current = null;
        };

        const onMouseUp = (upEvent) => {
            cleanup();
            if (action === 'box') {
                setSelectionBox(null);
                const endX = clampPlotX(Number.isFinite(upEvent?.clientX) ? upEvent.clientX : lastX);
                if (Math.abs(endX - startX) >= MIN_BOX_DRAG_PX) {
                    const u1 = (startX - plotRect.left) / plotRect.width;
                    const u2 = (endX - plotRect.left) / plotRect.width;
                    zoomRef.current?.boxZoom(u1, u2);
                    const sRef = suppressRef.current;
                    if (sRef) {
                        sRef.current = true;
                        setTimeout(() => { sRef.current = false; }, 0);
                    }
                }
            } else if (didPanDrag) {
                const sRef = suppressRef.current;
                if (sRef) {
                    sRef.current = true;
                    setTimeout(() => { sRef.current = false; }, 0);
                }
            }
        };

        dragCleanupRef.current = cleanup;
        if (typeof window.addEventListener === 'function') {
            window.addEventListener('mousemove', onMouseMove);
            window.addEventListener('mouseup', onMouseUp);
        }
    };

    const handleDoubleClick = () => {
        const currentZoom = zoomRef.current;
        if (currentZoom?.canZoom && currentZoom?.isZoomed) {
            currentZoom.reset();
        }
    };

    const cursorCls = zoom?.canZoom
        ? (zoom.isZoomed && zoom.mode === 'pan' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair')
        : '';

    return (
        <div
            ref={viewportRef}
            onMouseDown={handleMouseDown}
            onDoubleClick={handleDoubleClick}
            className={cn('relative select-none', cursorCls, className)}
        >
            {children}
            {selectionBox && (
                <div
                    data-zoom-selection="true"
                    className="pointer-events-none absolute z-20 border-x border-sky-600/70 bg-sky-500/15 dark:border-sky-400/70 dark:bg-sky-400/20"
                    style={{
                        left: `${selectionBox.left}px`,
                        width: `${selectionBox.width}px`,
                        top: `${selectionBox.top}px`,
                        height: `${selectionBox.height}px`,
                    }}
                />
            )}
        </div>
    );
}

// Chart panel shell. Successor to common/ChartCard, theme-aware. In dark mode
// it keeps ChartCard's translucent "glass" surface so the page's dotted grid
// and glow blobs bleed through. Put filter controls in `actions`; keep them in
// one row above the plot.
export function ChartContainer({
    title,
    subtitle,
    help,
    helpFormula,
    formula,
    helpAlign = 'start',
    alerts,
    actions,
    zoom,
    computing = false,
    loading = false,
    computingLabel = 'Computing…',
    className,
    children,
}) {
    const resolvedFormula = helpFormula ?? formula;
    const hasHelp = Boolean(help || resolvedFormula);
    const showZoomControls = Boolean(zoom?.canZoom);
    const isComputing = Boolean(computing || loading);
    const resolvedAlerts = isComputing ? [] : normalizeChartAlerts(alerts);
    const hasAlerts = resolvedAlerts.length > 0;
    return (
        <div
            aria-busy={isComputing ? 'true' : undefined}
            className={cn(
                'relative hover:z-30 focus-within:z-30',
                'bg-theme-card dark:bg-slate-900/50 border border-theme-border dark:border-slate-800/80',
                'backdrop-blur-xl rounded-2xl p-6 shadow-2xl transition-all',
                className
            )}
        >
            {(title || hasHelp || hasAlerts || actions || showZoomControls) && (
                <div className="flex items-start justify-between gap-4 mb-5">
                    <div className="min-w-0">
                        {(title || hasHelp || hasAlerts) && (
                            <div className="flex items-center gap-1.5">
                                {title && (
                                    <h3 className="text-slate-600 dark:text-slate-300 text-xs font-bold uppercase tracking-wider font-mono">
                                        {title}
                                    </h3>
                                )}
                                {hasHelp && (
                                    <HelpTooltip
                                        label={`${typeof title === 'string' ? title : 'Chart'} help`}
                                        align={helpAlign}
                                        iconSize={13}
                                        formula={resolvedFormula}
                                    >
                                        {help}
                                    </HelpTooltip>
                                )}
                                {hasAlerts && (
                                    <AlertTooltip
                                        alerts={resolvedAlerts}
                                        label={`${typeof title === 'string' ? title : 'Chart'} issues`}
                                    />
                                )}
                            </div>
                        )}
                        {subtitle && <p className="text-[11px] text-theme-muted mt-1">{subtitle}</p>}
                    </div>
                    {(actions || showZoomControls) && (
                        <div className="flex items-center gap-2 shrink-0 flex-wrap justify-end">
                            {actions}
                            {showZoomControls && <TimeAxisZoomControls zoom={zoom} />}
                        </div>
                    )}
                </div>
            )}
            {isComputing ? (
                <div className="relative min-h-[140px] overflow-hidden rounded-xl">
                    <div aria-hidden="true" className="opacity-35 blur-[2px] pointer-events-none select-none transition-all">
                        {children}
                    </div>
                    <div
                        role="status"
                        aria-live="polite"
                        data-computing-overlay="true"
                        className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-2 rounded-lg bg-theme-card/70 backdrop-blur-[2px] px-4 py-6 text-center"
                    >
                        <Loader2 className="h-5 w-5 animate-spin text-emerald-500" aria-hidden="true" />
                        <span className="text-xs font-medium text-theme-text">{computingLabel}</span>
                    </div>
                </div>
            ) : (
                children
            )}
        </div>
    );
}
