import { useState } from 'react';
import { Search } from 'lucide-react';
import { filterCatalogModels, taskLabel } from '@repo/shared/catalog';
import { Modal } from '../../../../shared/ui/Modal';
import { Input, Select } from '../../../../shared/ui/FormControls';
import { useModelCatalog } from '../../../../shared/lib/useModelCatalog';
import { FormError } from '../../../../shared/ui/FormError';
import { ModelCard } from '../../../model-market';

export function ModelPickerContent({ models, error, search = '', task = '', onSearchChange, onTaskChange, onSelect }) {
    const taskOptions = [...new Set(models.map((model) => model.modelType).filter(Boolean))]
        .sort((left, right) => taskLabel(left).localeCompare(taskLabel(right)));

    const visibleModels = filterCatalogModels(models, { search, task, sort: 'newest' });

    const hasFilters = Boolean(search.trim() || task);

    return (
        <div className="flex flex-col gap-4">
            <FormError message={error} />
            <div className="flex items-center gap-3">
                <div className="relative flex-1">
                    <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
                    <Input
                        value={search}
                        onChange={(event) => onSearchChange?.(event.target.value)}
                        placeholder="search"
                        className="pl-9 text-xs"
                    />
                </div>
                <span className="shrink-0 text-xs text-slate-500">{visibleModels.length} models</span>
            </div>

            <div>
                <Select
                    aria-label="Filter by task"
                    value={task}
                    onChange={(event) => onTaskChange?.(event.target.value)}
                    className="w-48 text-xs"
                >
                    <option value="">tasks</option>
                    {taskOptions.map((value) => (
                        <option key={value} value={value}>{taskLabel(value)}</option>
                    ))}
                </Select>
            </div>

            <div className="max-h-[60vh] overflow-y-auto pr-1">
                {visibleModels.length > 0 ? (
                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
                        {visibleModels.map((model) => (
                            <ModelCard key={model.id} model={model} onSelect={onSelect} />
                        ))}
                    </div>
                ) : (
                    <p className="py-8 text-center text-xs text-slate-500">
                        {hasFilters
                            ? `No models found${task ? ` for ${taskLabel(task)}` : ''}${search.trim() ? `${task ? ' and' : ' matching'} "${search.trim()}"` : ''}.`
                            : 'No models found.'}
                    </p>
                )}
            </div>
        </div>
    );
}

export function ModelMarketPickerModal({ onCancel, onSelect }) {
    const { models, error } = useModelCatalog();
    const [task, setTask] = useState('');
    const [search, setSearch] = useState('');

    return (
        <Modal
            isOpen
            onClose={onCancel}
            title="Browse Model Market"
            subtitle="Select a model from Model Market to download into your storage volume."
            size="2xl"
        >
            <ModelPickerContent
                models={models}
                error={error}
                search={search}
                task={task}
                onSearchChange={setSearch}
                onTaskChange={setTask}
                onSelect={onSelect}
            />
        </Modal>
    );
}

export default ModelMarketPickerModal;
