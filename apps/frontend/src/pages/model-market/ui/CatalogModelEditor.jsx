import { useState } from 'react';
import { INPUT_MODALITIES, OUTPUT_MODALITIES, defaultServing, modalityLabel } from '@repo/shared/catalog';
import { Button, Checkbox, Input, Modal } from '../../../shared/ui';
import { FormError } from '../../../shared/ui/FormError';
import { cn } from '../../../shared/lib/cn';
import { saveCatalogModel, deleteCatalogModel } from '../../../shared/lib/useModelCatalog';
import { servingArguments } from '../../deployment/api/agenticDeploymentBackend';
import ModelParametersForm from './ModelParametersForm';

const blankValues = {
    name: '', repository: '', revision: 'main', modelType: 'text-generation', dtype: 'BF16',
    weightGiB: '', contextLength: '', inputTypes: [], outputTypes: [], maxOutputTokens: '', parametersB: '',
};

// eslint-disable-next-line react-refresh/only-export-components
export function editorValues(model) {
    if (!model) return { ...blankValues, inputTypes: [], outputTypes: [] };
    const editing = model.source === 'custom';
    const inputTypes = editing ? model.inputTypesExplicit : model.inputTypes;
    const outputTypes = editing ? model.outputTypesExplicit : model.outputTypes;
    return {
        name: `${model.name}${editing ? '' : ' (custom)'}`, repository: model.repository || '',
        revision: model.revision || 'main', modelType: model.modelType || 'text-generation', dtype: model.dtype || 'BF16',
        weightGiB: model.weightGiB ?? '', contextLength: model.contextLength ?? '',
        inputTypes: Array.isArray(inputTypes) ? [...inputTypes] : [],
        outputTypes: Array.isArray(outputTypes) ? [...outputTypes] : [],
        maxOutputTokens: model.maxOutputTokens ?? '', parametersB: model.parametersB ?? '',
    };
}

const numberOrNull = value => (value === '' || value === null || value === undefined ? null : Number(value));
const modalitiesOrNull = value => (Array.isArray(value) && value.length ? value : null);

// eslint-disable-next-line react-refresh/only-export-components
export function editorPayload(values) {
    return {
        name: values.name,
        repository: values.repository,
        revision: values.revision,
        modelType: values.modelType,
        dtype: values.dtype,
        weightGiB: numberOrNull(values.weightGiB),
        contextLength: numberOrNull(values.contextLength),
        inputTypes: modalitiesOrNull(values.inputTypes),
        outputTypes: modalitiesOrNull(values.outputTypes),
        maxOutputTokens: numberOrNull(values.maxOutputTokens),
        parametersB: numberOrNull(values.parametersB),
        servingDefaults: values.servingDefaults,
    };
}

export default function CatalogModelEditor({ model, canDelete, onClose, onSaved }) {
    const editing = model?.source === 'custom';
    const [values, setValues] = useState(() => editorValues(model));
    const [serving, setServing] = useState(() => defaultServing(model));
    const [error, setError] = useState(''), [pending, setPending] = useState(false), [confirmDelete, setConfirmDelete] = useState(false);
    const submit = async event => {
        event.preventDefault(); setPending(true); setError('');
        try {
            servingArguments(serving);
            if (values.maxOutputTokens !== '' && values.contextLength !== '' && Number(values.maxOutputTokens) > Number(values.contextLength)) {
                throw new Error('Maximum output tokens cannot exceed maximum context.');
            }
            if (values.parametersB !== '' && !(Number(values.parametersB) > 0)) {
                throw new Error('Parameters must be greater than 0.');
            }
            const saved = await saveCatalogModel(model, editorPayload({ ...values, servingDefaults: serving }));
            onSaved(saved);
        } catch (failure) { setError(failure.message); }
        finally { setPending(false); }
    };
    const remove = async () => {
        setPending(true); setError('');
        try { await deleteCatalogModel(model); onSaved(null); }
        catch (failure) { setError(failure.message); }
        finally { setPending(false); }
    };
    const toggleModality = (key, type, checked) => setValues(current => {
        const list = current[key] || [];
        const next = checked ? (list.includes(type) ? list : [...list, type]) : list.filter(entry => entry !== type);
        return { ...current, [key]: next };
    });
    const resetModalities = key => setValues(current => ({ ...current, [key]: [] }));
    const fields = [
        ['name', 'Display name', 'sm:col-span-6'], ['repository', 'Hugging Face repository', 'sm:col-span-6'],
        ['revision', 'Model revision', 'sm:col-span-3'], ['modelType', 'Model type', 'sm:col-span-3'],
        ['dtype', 'Weight precision', 'sm:col-span-2'], ['weightGiB', 'Weight size (GiB)', 'sm:col-span-2'],
        ['contextLength', 'Maximum context (tokens)', 'sm:col-span-2'],
    ];
    const modalityGroups = [
        ['inputTypes', 'Input type', INPUT_MODALITIES, 'flex flex-wrap items-center gap-x-4 gap-y-2'],
        ['outputTypes', 'Output type', OUTPUT_MODALITIES, 'flex flex-wrap items-center gap-x-4 gap-y-2'],
    ];
    return <Modal
        isOpen
        onClose={pending ? undefined : onClose}
        title={editing ? 'Edit model defaults' : 'Add custom model'}
        size="xl"
        footer={
            <div className="flex w-full flex-col gap-2">
                <FormError message={error} />
                {confirmDelete && <p role="alert" className="text-sm text-theme-text">Delete this catalog entry? Cached weights and existing deployments will be retained.</p>}
                <div className="flex flex-wrap items-center gap-2">
                    {editing && canDelete && <Button type="button" variant={confirmDelete ? 'danger' : 'dangerOutline'} disabled={pending} onClick={() => confirmDelete ? remove() : setConfirmDelete(true)}>{confirmDelete ? 'Confirm deletion' : 'Delete model'}</Button>}
                    <div className="ml-auto flex items-center gap-2">
                        <Button type="button" variant="secondary" disabled={pending} onClick={onClose}>Cancel</Button>
                        <Button type="submit" form="catalog-model-form" isLoading={pending}>Save model</Button>
                    </div>
                </div>
            </div>
        }
    >
        <form id="catalog-model-form" onSubmit={submit} className="space-y-5">
            <fieldset disabled={pending} className="space-y-5">
                <section className="space-y-4">
                    <h4 className="text-sm font-semibold text-theme-text">Model details</h4>
                    <div className="grid gap-4 sm:grid-cols-6">{fields.map(([key, label, span]) => <label key={key} className={cn('block text-xs font-medium text-theme-muted', span)}>{label}<Input className="mt-1.5" value={values[key]} required={key !== 'contextLength'} type={['weightGiB', 'contextLength'].includes(key) ? 'number' : 'text'} min={key === 'contextLength' ? 256 : 0.001} step={key === 'weightGiB' ? 'any' : 1} pattern={key === 'repository' ? '[A-Za-z0-9_.\\-]+/[A-Za-z0-9_.\\-]+' : undefined} onChange={event => setValues(current => ({ ...current, [key]: event.target.value }))} /></label>)}</div>
                </section>
                <section className="space-y-4 border-t border-theme-border pt-5">
                    <h4 className="text-sm font-semibold text-theme-text">Model capabilities</h4>
                    <p className="text-xs text-theme-muted">Leave a modality group empty to derive it from the model type.</p>
                    {modalityGroups.map(([key, title, options, cols]) => {
                        const selected = values[key] || [];
                        return <div key={key} role="group" aria-label={title} className="space-y-2">
                            <div className="flex min-h-7 items-center justify-between gap-2">
                                <p className="text-xs font-semibold text-theme-text">{title}</p>
                                {selected.length > 0 && <Button type="button" variant="ghost" size="xs" onClick={() => resetModalities(key)}>Reset to model type</Button>}
                            </div>
                            <div className={cols}>
                                {options.map(type => <Checkbox key={type} label={modalityLabel(type)} checked={selected.includes(type)} onChange={event => toggleModality(key, type, event.target.checked)} />)}
                            </div>
                        </div>;
                    })}
                    <div className="grid gap-4 sm:grid-cols-2">
                        <label className="text-xs font-medium text-theme-text">Maximum output tokens<Input className="mt-1.5" type="number" min={1} max={1048576} step={1} value={values.maxOutputTokens} placeholder="Not listed" onChange={event => setValues(current => ({ ...current, maxOutputTokens: event.target.value }))} /></label>
                        <label className="text-xs font-medium text-theme-text">Parameters (B)<Input className="mt-1.5" type="number" min={0.001} max={100000} step="any" value={values.parametersB} placeholder="Not listed" onChange={event => setValues(current => ({ ...current, parametersB: event.target.value }))} /></label>
                    </div>
                </section>
                <section className="space-y-4 border-t border-theme-border pt-5">
                    <h4 className="text-sm font-semibold text-theme-text">Default model parameters</h4>
                    <p className="text-xs text-theme-muted">Defaults apply to new deployments. Existing plans and deployments keep their saved configuration.</p>
                    <ModelParametersForm value={serving} onChange={setServing} />
                </section>
            </fieldset>
        </form>
    </Modal>;
}
