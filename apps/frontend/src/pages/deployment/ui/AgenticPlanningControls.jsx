import { useEffect, useState } from 'react';
import { Sparkles } from 'lucide-react';
import { Badge, Checkbox, Panel, Select, Textarea } from '../../../shared/ui';
import { FormError } from '../../../shared/ui/FormError';
import { listAIProviders } from '../../ai-providers';
import { useAuth } from '../../auth';

export function usePlanningProviders(enabled) {
    const [state, setState] = useState({ items: [], loading: true, error: '' });
    useEffect(() => {
        if (!enabled) return;
        let current = true;
        let version = 0;
        const load = async () => {
            const request = ++version;
            setState(previous => ({ ...previous, loading: true, error: '' }));
            try {
                const items = await listAIProviders();
                if (current && request === version) setState({ items, loading: false, error: '' });
            } catch (failure) {
                if (current && request === version) setState({ items: [], loading: false, error: `Unable to load AI providers: ${failure.message}` });
            }
        };
        load();
        window.addEventListener('focus', load);
        return () => { current = false; window.removeEventListener('focus', load); };
    }, [enabled]);
    return state;
}

export function selectedPlanningProvider(providers, preferred) {
    if (providers.loading) return '';
    return providers.items.find(item => item.id === preferred)?.id || providers.items[0]?.id || '';
}

export default function AgenticPlanningControls({ enabled, onEnabledChange, providers, provider, onProviderChange, preference, onPreferenceChange }) {
    const auth = useAuth();
    return <Panel id="deployment-planner" tone="soft" aria-label="Planning mode" className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-sm font-medium"><Sparkles size={16} aria-hidden="true" />Deployment planner <Badge tone={enabled ? 'info' : 'neutral'}>{enabled ? 'Agentic' : 'Manual'}</Badge></div>
            <Checkbox role="switch" label="Try Agentic" checked={enabled} onChange={event => onEnabledChange(event.target.checked)} />
        </div>
        <p className="text-sm text-theme-muted">{enabled
            ? 'Agentic uses an AI provider to score and recommend joint optimization plans. Your workload, SLA, resource limits, and optimization requirements still apply.'
            : 'Manual planning is the default. Try Agentic to use an AI provider and add a user preference without changing your deployment settings.'}</p>
        {enabled && <>
            <div className="grid gap-4 md:grid-cols-[minmax(0,16rem)_minmax(0,1fr)]">
                <div>
                    <label className="block text-xs font-medium text-theme-text">AI provider
                        <Select className="mt-1.5" required disabled={providers.loading || !providers.items.length} value={provider} onChange={event => onProviderChange(event.target.value)}>
                            <option value="" disabled>{providers.loading ? 'Loading AI providers…' : providers.items.length ? 'Select an AI provider' : 'No AI provider available'}</option>
                            {providers.items.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
                        </Select>
                    </label>
                    {auth?.canView?.('ai-providers')
                        ? <a className="mt-2 inline-block text-xs text-[var(--brand-accent)] underline underline-offset-2" href="?view=ai-providers" target="_blank" rel="noopener noreferrer">Configure AI providers (opens in a new tab)</a>
                        : <p className="mt-2 text-xs text-theme-muted">Ask an administrator if you need to configure an AI provider.</p>}
                </div>
                <label className="block text-xs font-medium text-theme-text">User preference (optional)
                    <Textarea className="mt-1.5" rows={3} maxLength={1800} value={preference} placeholder="For example: prefer lower first-token latency when plans have similar throughput." onChange={event => onPreferenceChange(event.target.value)} />
                </label>
            </div>
            <FormError message={providers.error} />
            {!providers.loading && !providers.error && !providers.items.length && <p role="status" className="text-sm text-theme-muted">Configure an AI provider or switch back to Manual to generate a plan.</p>}
        </>}
    </Panel>;
}
