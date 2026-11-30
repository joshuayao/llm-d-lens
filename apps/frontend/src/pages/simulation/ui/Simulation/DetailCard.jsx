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

import React from 'react';
import { cn } from '../../../../shared/lib/cn';
import { HelpTooltip } from '../../../../shared/ui';

export function DetailCard({ label, value, accent = 'text-theme-text', detail, help, helpFormula }) {
    const hasHelp = Boolean(help || helpFormula);
    return (
        <div className="rounded-xl border border-theme-border bg-theme-card dark:border-slate-800 dark:bg-slate-900/60 p-4">
            <div className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-theme-muted">
                <span>{label}</span>
                {hasHelp && (
                    <HelpTooltip label={`${label} help`} align="start" iconSize={12} formula={helpFormula}>
                        {help}
                    </HelpTooltip>
                )}
            </div>
            <div className={cn('mt-1 break-words text-xl font-bold', accent)}>{value ?? '—'}</div>
            {detail && <div className="mt-1 text-[10px] text-theme-muted">{detail}</div>}
        </div>
    );
}
