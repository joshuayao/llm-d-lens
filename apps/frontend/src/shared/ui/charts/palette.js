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

// The single categorical palette for every chart in Prism.
//
// Validated (OKLCH lightness band, chroma floor, CVD adjacent-pair separation,
// normal-vision floor, WCAG contrast) against both the light (#ffffff) and dark
// (#0f172a) chart surfaces. Do not add, reorder, or substitute steps without
// re-running the validation.
//
// Rules (see .agents/skills/ui/SKILL.md):
//  - Assign hues in this fixed order; never cycle or randomize.
//  - Color follows the entity: a series keeps its color when filters change.
//  - More than 5 series? Fold the tail into "Other" or split into small
//    multiples; do not invent a 6th hue.
import { useSyncExternalStore } from 'react';

export const CHART_SERIES = [
    '#059669', // emerald — brand; baseline / primary series
    '#0284c7', // sky
    '#d97706', // amber
    '#7c3aed', // violet
    '#db2777', // pink
];

// McKinsey consulting Light Mode line/stroke series (Scale A: Sky Blue -> Royal Blue-Purple -> Navy -> Black -> Indigo).
// All colors satisfy WCAG 1.4.11 >= 3:1 non-text contrast on #FFFFFF.
export const SIMULATION_LIGHT_LINE_SERIES = Object.freeze([
    '#0095D9', // Vibrant McKinsey Sky Blue
    '#2251FF', // Electric Royal Blue-Purple
    '#16325C', // Consulting Navy
    '#111827', // Carbon Black (line/stroke contrast)
    '#5E60CE', // Indigo Blue-Purple
]);

export const SIMULATION_LIGHT_LINE_SERIES_EXTENDED = Object.freeze([
    ...SIMULATION_LIGHT_LINE_SERIES,
    '#64748B', // Cool Blue-Slate
    '#007A87', // Petrol Teal
    '#B45309', // Warm Consulting Ochre
]);

// McKinsey consulting Light Mode area/bar/region-fill series (Scale B: chromatic blues/slates first, Black pushed to index 7).
export const SIMULATION_LIGHT_CHART_SERIES = Object.freeze([
    '#0095D9', // Vibrant McKinsey Sky Blue
    '#2251FF', // Electric Royal Blue-Purple
    '#16325C', // Consulting Navy
    '#5E60CE', // Indigo Blue-Purple
    '#64748B', // Cool Blue-Slate
]);

export const SIMULATION_LIGHT_CHART_SERIES_EXTENDED = Object.freeze([
    ...SIMULATION_LIGHT_CHART_SERIES,
    '#0284C7', // Deep Sky Cerulean (6th+ area/bar)
    '#007A87', // Petrol Teal (7th+ area/bar)
    '#111827', // Carbon Black (index 7, after first 7 filled colors)
    '#B45309', // Warm Consulting Ochre (index 8)
]);

const SIMULATION_DARK_CHART_SERIES = Object.freeze([...CHART_SERIES]);
const SIMULATION_DARK_CHART_SERIES_EXTENDED = Object.freeze([
    ...CHART_SERIES,
    '#14b8a6',
    '#818cf8',
    '#f97316',
    '#94a3b8',
]);

export const SIMULATION_DARK_CHART_PALETTE = Object.freeze({
    theme: 'dark',
    series: SIMULATION_DARK_CHART_SERIES,
    extended: SIMULATION_DARK_CHART_SERIES_EXTENDED,
    areaSeries: SIMULATION_DARK_CHART_SERIES,
    areaExtended: SIMULATION_DARK_CHART_SERIES_EXTENDED,
    lineSeries: SIMULATION_DARK_CHART_SERIES,
    lineExtended: SIMULATION_DARK_CHART_SERIES_EXTENDED,
    primaryFill: CHART_SERIES[0],
    tertiaryLabelInk: CHART_SERIES[2],
    thresholdStroke: '#94a3b8',
    throughputQps: Object.freeze({
        completed: CHART_SERIES[2],
        goodput: CHART_SERIES[0],
        arrived: CHART_SERIES[1],
    }),
    latencyStats: Object.freeze({
        min: CHART_SERIES[0],
        p50: CHART_SERIES[0],
        mean: CHART_SERIES[3],
        p90: CHART_SERIES[1],
        p99: CHART_SERIES[4],
        max: CHART_SERIES[4],
    }),
    status: Object.freeze({
        healthy: '#10b981',
        queueing: CHART_SERIES[1],
        kv_pressure: CHART_SERIES[2],
        evicting: CHART_SERIES[4],
        error: CHART_SERIES[4],
        slo: '#94a3b8',
        sloAlert: '#94a3b8',
        unknown: '#64748b',
    }),
    cacheTier: Object.freeze({
        cold: 'var(--color-rose-500, rgb(248, 81, 73))',
        partial: 'var(--color-amber-500, rgb(245, 158, 11))',
        warm: 'var(--color-emerald-500, rgb(16, 185, 129))',
    }),
    phase: Object.freeze({
        warmupStroke: CHART_SERIES[2],
    }),
    heatmapStops: Object.freeze([
        Object.freeze([14, 165, 233]),
        Object.freeze([16, 185, 129]),
        Object.freeze([245, 158, 11]),
        Object.freeze([244, 63, 94]),
    ]),
    topology: Object.freeze({
        canvasBg: '#0B1220',
        cardBg: '#111A2B',
        cardBorder: '#334E73',
        cardHeaderText: '#E6EDF6',
        cardSubText: '#94A3B8',
        memoryBg: '#162338',
        memoryBorder: '#2C4466',
        memoryText: '#BFDBFE',
        numaDashedBorder: '#475569',
        cpuBg: '#1D4E89',
        cpuBorder: '#3B82F6',
        cpuText: '#F8FAFC',
        cpuSubText: '#BFDBFE',
        pciBarBg: '#1E293B',
        pciBarText: '#E2E8F0',
        pciBoxBg: '#0F172A',
        pciBoxBorder: '#334155',
        accelAllocBg: '#0284C7',
        accelAllocBorder: '#38BDF8',
        accelAllocText: '#F8FAFC',
        accelAllocSubText: '#E0F2FE',
        accelIdleBg: '#1E293B',
        accelIdleBorder: '#475569',
        accelIdleText: '#CBD5E1',
        accelIdleSubText: '#94A3B8',
        nicRdmaBg: '#B45309',
        nicRdmaBorder: '#F59E0B',
        nicRdmaText: '#FEF3C7',
        nicRdmaSubText: '#FDE68A',
        nicTcpBg: '#0F766E',
        nicTcpBorder: '#2DD4BF',
        nicTcpText: '#F0FDFA',
        nicTcpSubText: '#99F6E4',
        nicMixedBg: '#4338CA',
        nicMixedBorder: '#818CF8',
        nicMixedText: '#EEF2FF',
        nicMixedSubText: '#C7D2FE',
        linkPciStroke: '#60A5FA',
        linkRdmaStroke: '#F59E0B',
        linkTcpStroke: '#2DD4BF',
        linkMixedStroke: '#818CF8',
        fabricRdmaBg: 'rgba(217, 119, 6, 0.16)',
        fabricRdmaBorder: '#F59E0B',
        fabricRdmaText: '#FCD34D',
        fabricRdmaSubText: '#FDE68A',
        fabricTcpBg: 'rgba(13, 148, 136, 0.16)',
        fabricTcpBorder: '#2DD4BF',
        fabricTcpText: '#5EEAD4',
        fabricTcpSubText: '#99F6E4',
        fabricMixedBg: 'rgba(99, 102, 241, 0.18)',
        fabricMixedBorder: '#818CF8',
        fabricMixedText: '#C7D2FE',
        fabricMixedSubText: '#E0E7FF',
        controlBg: '#162338',
        controlBorder: '#3B82F6',
        controlText: '#E6EDF6',
        controlSubText: '#94A3B8',
        controlLinkStroke: '#64748B',
        numaDomainBg: 'rgba(15, 23, 42, 0.45)',
        rcHeaderBg: '#162338',
        rcHeaderBorder: '#3B82F6',
        rcHeaderText: '#DBEAFE',
    }),
});

export const SIMULATION_LIGHT_CHART_PALETTE = Object.freeze({
    theme: 'light',
    series: SIMULATION_LIGHT_CHART_SERIES,
    extended: SIMULATION_LIGHT_CHART_SERIES_EXTENDED,
    areaSeries: SIMULATION_LIGHT_CHART_SERIES,
    areaExtended: SIMULATION_LIGHT_CHART_SERIES_EXTENDED,
    lineSeries: SIMULATION_LIGHT_LINE_SERIES,
    lineExtended: SIMULATION_LIGHT_LINE_SERIES_EXTENDED,
    primaryFill: '#0095D9',
    tertiaryLabelInk: '#0369A1',
    thresholdStroke: '#475569',
    throughputQps: Object.freeze({
        completed: '#0095D9',
        goodput: '#2251FF',
        arrived: '#111827',
    }),
    latencyStats: Object.freeze({
        min: '#64748B',
        p50: '#0095D9',
        mean: '#2251FF',
        p90: '#16325C',
        p99: '#111827',
        max: '#5E60CE',
    }),
    status: Object.freeze({
        healthy: '#0095D9',
        queueing: '#2251FF',
        kv_pressure: '#16325C',
        evicting: '#B91C1C',
        error: '#B91C1C',
        slo: '#475569',
        sloAlert: '#475569',
        unknown: '#64748B',
    }),
    cacheTier: Object.freeze({
        cold: '#16325C',
        partial: '#2251FF',
        warm: '#0095D9',
    }),
    phase: Object.freeze({
        warmupStroke: '#B45309',
    }),
    heatmapStops: Object.freeze([
        Object.freeze([0, 149, 217]),
        Object.freeze([34, 81, 255]),
        Object.freeze([25, 57, 183]),
        Object.freeze([22, 50, 92]),
    ]),
    topology: Object.freeze({
        canvasBg: '#F8FAFC',
        cardBg: '#FFFFFF',
        cardBorder: '#93C5FD',
        cardHeaderText: '#0F294A',
        cardSubText: '#475569',
        memoryBg: '#EDF4FC',
        memoryBorder: '#BFDBFE',
        memoryText: '#1E3A5F',
        numaDashedBorder: '#94A3B8',
        cpuBg: '#16529A',
        cpuBorder: '#12427D',
        cpuText: '#FFFFFF',
        cpuSubText: '#DBEAFE',
        pciBarBg: '#0F294A',
        pciBarText: '#F8FAFC',
        pciBoxBg: '#F8FAFC',
        pciBoxBorder: '#CBD5E1',
        accelAllocBg: '#0095D9',
        accelAllocBorder: '#0284C7',
        accelAllocText: '#FFFFFF',
        accelAllocSubText: '#E0F2FE',
        accelIdleBg: '#E2E8F0',
        accelIdleBorder: '#94A3B8',
        accelIdleText: '#334155',
        accelIdleSubText: '#64748B',
        nicRdmaBg: '#F59E0B',
        nicRdmaBorder: '#D97706',
        nicRdmaText: '#1E293B',
        nicRdmaSubText: '#451A03',
        nicTcpBg: '#007A87',
        nicTcpBorder: '#0E5A63',
        nicTcpText: '#FFFFFF',
        nicTcpSubText: '#CCFBF1',
        nicMixedBg: '#4F46E5',
        nicMixedBorder: '#4338CA',
        nicMixedText: '#FFFFFF',
        nicMixedSubText: '#E0E7FF',
        linkPciStroke: '#3B6EA5',
        linkRdmaStroke: '#D97706',
        linkTcpStroke: '#007A87',
        linkMixedStroke: '#4F46E5',
        fabricRdmaBg: '#FEF3C7',
        fabricRdmaBorder: '#D97706',
        fabricRdmaText: '#92400E',
        fabricRdmaSubText: '#78350F',
        fabricTcpBg: '#E6F4F6',
        fabricTcpBorder: '#007A87',
        fabricTcpText: '#0E5A63',
        fabricTcpSubText: '#155E75',
        fabricMixedBg: '#EEF2FF',
        fabricMixedBorder: '#4F46E5',
        fabricMixedText: '#3730A3',
        fabricMixedSubText: '#4338CA',
        controlBg: '#EDF4FC',
        controlBorder: '#60A5FA',
        controlText: '#0F294A',
        controlSubText: '#475569',
        controlLinkStroke: '#94A3B8',
        numaDomainBg: '#F8FAFC',
        rcHeaderBg: '#FFFFFF',
        rcHeaderBorder: '#60A5FA',
        rcHeaderText: '#1E3A5F',
    }),
});

export function getSimulationChartPalette(theme) {
    return theme === 'light' ? SIMULATION_LIGHT_CHART_PALETTE : SIMULATION_DARK_CHART_PALETTE;
}

export function interpolateHeatmapColor(value, stops = SIMULATION_DARK_CHART_PALETTE.heatmapStops) {
    const activeStops = Array.isArray(stops) && stops.length >= 2
        ? stops
        : SIMULATION_DARK_CHART_PALETTE.heatmapStops;
    const ratio = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
    const position = ratio * (activeStops.length - 1);
    const startIndex = Math.min(Math.floor(position), activeStops.length - 2);
    const progress = position - startIndex;
    const startStop = activeStops[startIndex];
    const endStop = activeStops[startIndex + 1];
    const rgb = startStop.map((channel, index) => (
        Math.round(channel + (endStop[index] - channel) * progress)
    ));
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

export function buildHeatmapGradient(stops = SIMULATION_DARK_CHART_PALETTE.heatmapStops) {
    const activeStops = Array.isArray(stops) && stops.length >= 2
        ? stops
        : SIMULATION_DARK_CHART_PALETTE.heatmapStops;
    return `linear-gradient(90deg, ${activeStops.map(([r, g, b]) => `rgb(${r}, ${g}, ${b})`).join(', ')})`;
}

const themeListeners = new Set();
let themeObserver = null;
let observedRoot = null;

export function readSimulationTheme() {
    if (typeof document === 'undefined') return 'dark';
    const root = document.documentElement;
    if (typeof root?.classList?.contains !== 'function') return 'dark';
    return root.classList.contains('dark') ? 'dark' : 'light';
}

function subscribeSimulationTheme(listener) {
    themeListeners.add(listener);
    if (typeof document !== 'undefined' && typeof MutationObserver === 'function' && document.documentElement) {
        const root = document.documentElement;
        if (themeObserver && observedRoot !== root) {
            themeObserver.disconnect();
            themeObserver = null;
            observedRoot = null;
        }
        if (!themeObserver) {
            themeObserver = new MutationObserver(() => {
                for (const cb of themeListeners) cb();
            });
            themeObserver.observe(root, { attributes: true, attributeFilter: ['class'] });
            observedRoot = root;
        }
    }
    return () => {
        themeListeners.delete(listener);
        if (themeListeners.size === 0 && themeObserver) {
            themeObserver.disconnect();
            themeObserver = null;
            observedRoot = null;
        }
    };
}

export function useSimulationTheme() {
    return useSyncExternalStore(subscribeSimulationTheme, readSimulationTheme, readSimulationTheme);
}

export function useSimulationChartPalette() {
    return getSimulationChartPalette(useSimulationTheme());
}
