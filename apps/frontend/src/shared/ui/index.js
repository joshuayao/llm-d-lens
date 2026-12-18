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

// Prism UI primitives. The contract for using (and extending) these lives in
// .agents/skills/ui/SKILL.md — read it before adding UI.

export { Button, RefreshButton } from './Button';
export { Badge, StatusChip } from './Badge';
export { Modal } from './Modal';
export { SideDrawer } from './SideDrawer';
export { Input, Select, Textarea, Checkbox, Radio, Label, HelpTooltip, AlertTooltip, IssueBadge, normalizeChartAlerts } from './FormControls';
export { Panel, WorkspaceHeader, SummaryStrip } from './Panel';
export { StatCard, StatCardRow } from './StatCard';
export { Spinner, LoadingState } from './Spinner';
export { EmptyState } from './EmptyState';
export { PageHeader, ShareLinkButton } from './PageHeader';
export { ModuleHeader } from './ModuleHeader';
export { ModulePage } from './ModulePage';
export { WellLitHeader } from './WellLitHeader';
export { ToggleGroup } from './ToggleGroup';
export { SectionLabel } from './SectionLabel';
export { AsyncState } from './AsyncState';
export { MultiSelectDropdown } from './MultiSelectDropdown';
export { StorageVolumeSelect } from './StorageVolumeSelect';

export {
    ChartContainer,
    TimeAxisZoomControls,
    TimeAxisZoomViewport,
    useTimeAxisZoom,
    useTimeAxisZoomMap,
    computeTimeExtent,
    resolveMinTimeSpan,
    clampTimeViewDomain,
    zoomTimeDomainAtAnchor,
    panTimeDomainByFraction,
    boxZoomTimeDomain,
    sliceTimeSeriesWithPadding,
    clampTimeRefArea,
    isTimeRefLineVisible,
} from './charts/ChartContainer';
export { ChartTooltip, ChartTooltipRow } from './charts/ChartTooltip';
export { ChartLegend } from './charts/ChartLegend';
export {
    CHART_SERIES,
    SIMULATION_LIGHT_LINE_SERIES,
    SIMULATION_LIGHT_LINE_SERIES_EXTENDED,
    SIMULATION_LIGHT_CHART_SERIES,
    SIMULATION_LIGHT_CHART_SERIES_EXTENDED,
    SIMULATION_DARK_CHART_PALETTE,
    SIMULATION_LIGHT_CHART_PALETTE,
    getSimulationChartPalette,
    interpolateHeatmapColor,
    buildHeatmapGradient,
    readSimulationTheme,
    useSimulationTheme,
    useSimulationChartPalette,
} from './charts/palette';
