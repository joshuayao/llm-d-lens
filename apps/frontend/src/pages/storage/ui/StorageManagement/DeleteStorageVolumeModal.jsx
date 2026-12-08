import { useSubmission } from '../../../../shared/lib/useSubmission';
import { useClipboard } from '../../../../shared/lib/useClipboard';
import { PASTE_SAFE_SCRIPT_HINT, wrapScriptForClipboard } from '../../../../shared/lib/clipboard';
import { downloadBlob } from '../../../../shared/lib/download';
import { useEffect, useRef, useState } from 'react';
import { Check, ChevronRight, ClipboardCopy, Download, RefreshCw } from 'lucide-react';
import { DeleteConfirmation } from '../../../../shared/ui/DeleteConfirmation';
import { Button } from '../../../../shared/ui/Button';
import { Checkbox } from '../../../../shared/ui/FormControls';
import {
    preflightStorageVolumeDelete,
    verifyStorageVolumeDelete,
} from './storageManagementBackend';
import { volumeLocation, volumeTitle } from './storagePresentation';

// Confirm first; if the kubeconfig cannot clean up, the same modal switches to
// the administrator cleanup script and a re-check.
export function DeleteStorageVolumeModal({ volume, onCancel, onDelete, onDeletedFromHandoff }) {
    const [step, setStep] = useState('confirm');
    const [selectedKeepModelFiles, setSelectedKeepModelFiles] = useState(true);
    const [selectedKeepKubernetesObjects, setSelectedKeepKubernetesObjects] = useState(false);
    const [preflight, setPreflight] = useState(null);
    const [verifyResult, setVerifyResult] = useState(null);
    const [manualConfirmed, setManualConfirmed] = useState(false);
    const { copied, copy } = useClipboard();
    const { pending: deleting, error, setError, run } = useSubmission('Failed to delete storage volume');
    const confirmRef = useRef(null);
    const lastVolumeIdRef = useRef(volume?.id);

    const modelCacheCount = volume?.modelCacheCount || 0;
    const hasModelCaches = modelCacheCount > 0;
    const ownedModelPaths = volume?.modelCacheOwnedPaths || [];
    const ownedPreview = ownedModelPaths.slice(0, 3).join(', ');
    const ownedExtra = Math.max(0, ownedModelPaths.length - 3);

    // Reset whenever a different volume is targeted (the modal can be reused).
    if (volume?.id !== lastVolumeIdRef.current) {
        lastVolumeIdRef.current = volume?.id;
        if (step !== 'confirm') setStep('confirm');
        setSelectedKeepModelFiles(true);
        setSelectedKeepKubernetesObjects(false);
        if (preflight !== null) setPreflight(null);
        if (verifyResult !== null) setVerifyResult(null);
        if (manualConfirmed) setManualConfirmed(false);
        if (error) setError('');
    }

    useEffect(() => {
        confirmRef.current?.focus();
    }, [step]);

    if (!volume) return null;

    const runDelete = async (options) => {
        if (deleting) return;
        await run(async () => {
            if (typeof onDeletedFromHandoff === 'function') {
                const result = await preflightStorageVolumeDelete(volume.id, options);
                if (result.allowed) {
                    await onDelete(options);
                    return;
                }
                setSelectedKeepModelFiles(options.keepModelFiles);
                setSelectedKeepKubernetesObjects(options.keepKubernetesObjects);
                setPreflight(result);
                setVerifyResult(null);
                setManualConfirmed(false);
                setStep('handoff');
                return;
            }
            await onDelete(options);
        });
    };

    const handleVerifyDelete = async (confirmCleanup = false) => {
        if (deleting) return;
        await run(async () => {
            const result = await verifyStorageVolumeDelete(volume.id, {
                keepModelFiles: selectedKeepModelFiles,
                keepKubernetesObjects: selectedKeepKubernetesObjects,
                confirmCleanup,
            });
            setVerifyResult(result);
            if (result.verified && result.deleted) {
                await onDeletedFromHandoff?.(volume.id);
            }
        });
    };

    const handleCopyScript = async () => {
        if (!preflight?.script) return;
        const ok = await copy(wrapScriptForClipboard(preflight.script));
        if (!ok) {
            setError('Could not copy the cleanup script. Download it instead.');
        }
    };

    const handleDownloadScript = () => {
        if (!preflight?.script) return;
        try {
            downloadBlob(
                new Blob([preflight.script], { type: 'text/x-shellscript' }),
                preflight.scriptFilename || 'lens-storage-cleanup.sh',
            );
        } catch {
            setError('Could not download the cleanup script. Copy it instead.');
        }
    };

    const backFromHandoff = () => {
        setStep('confirm');
        setVerifyResult(null);
        setManualConfirmed(false);
        setError('');
    };

    const submitConfirm = (event) => {
        event.preventDefault();
        runDelete({
            keepModelFiles: selectedKeepModelFiles,
            keepKubernetesObjects: selectedKeepKubernetesObjects,
        });
    };

    if (step === 'handoff' && preflight) {
        return (
            <DeleteConfirmation
                onCancel={onCancel}
                pending={deleting}
                error={error}
                size="lg"
                title="Delete storage volume"
                subtitle={volumeTitle(volume)}
                footer={
                    <>
                        <Button variant="secondary" onClick={backFromHandoff} disabled={deleting}>Back</Button>
                        <Button variant="secondary" onClick={onCancel} disabled={deleting}>Cancel</Button>
                        <Button variant="sky" onClick={() => handleVerifyDelete(false)} isLoading={deleting}>
                            {!deleting && <RefreshCw size={13} aria-hidden="true" />}
                            Re-check &amp; Delete
                        </Button>
                        {verifyResult?.canConfirmManually && (
                            <Button
                                variant="danger"
                                onClick={() => handleVerifyDelete(true)}
                                isLoading={deleting}
                                disabled={!manualConfirmed}
                            >
                                Confirm &amp; Delete Record
                            </Button>
                        )}
                    </>
                }
            >
                {preflight.script && (
                    <div className="space-y-2.5 rounded-lg border border-theme-border bg-theme-bg/40 px-3.5 py-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                            <p className="text-xs font-semibold text-theme-text">Cleanup script</p>
                            {preflight.scriptFilename && (
                                <span className="font-mono text-[11px] text-theme-muted">{preflight.scriptFilename}</span>
                            )}
                        </div>
                        <div className="flex flex-wrap gap-2">
                            <Button variant="outline" size="sm" onClick={handleCopyScript} disabled={deleting}>
                                {copied
                                    ? <Check size={13} className="text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                                    : <ClipboardCopy size={13} aria-hidden="true" />}
                                {copied ? 'Copied' : 'Copy'}
                            </Button>
                            <Button variant="outline" size="sm" onClick={handleDownloadScript} disabled={deleting}>
                                <Download size={13} aria-hidden="true" /> Download
                            </Button>
                        </div>
                        <p className="text-[11px] text-theme-muted">{PASTE_SAFE_SCRIPT_HINT}</p>
                        <details className="group border-t border-theme-border pt-2">
                            <summary className="flex cursor-pointer list-none items-center gap-1.5 text-xs font-medium text-theme-muted hover:text-theme-text [&::-webkit-details-marker]:hidden">
                                <ChevronRight size={13} className="shrink-0 transition-transform group-open:rotate-90" aria-hidden="true" />
                                Preview script
                            </summary>
                            <pre className="mt-2 max-h-56 overflow-auto rounded-lg border border-theme-border bg-theme-bg p-3 font-mono text-[11px] leading-relaxed text-theme-text">
                                <code>{preflight.script}</code>
                            </pre>
                        </details>
                    </div>
                )}

                {verifyResult && !verifyResult.deleted && (
                    <p role="status" className="text-xs text-theme-muted">{verifyResult.message}</p>
                )}

                {verifyResult?.canConfirmManually && (
                    <Checkbox
                        id="storage-delete-manual-confirm"
                        checked={manualConfirmed}
                        onChange={(event) => setManualConfirmed(event.target.checked)}
                        disabled={deleting}
                        label="I ran the cleanup script"
                    />
                )}
            </DeleteConfirmation>
        );
    }

    const keepsModelFiles = selectedKeepModelFiles;
    const keepsKubernetes = selectedKeepKubernetesObjects;

    return (
        <DeleteConfirmation
            onCancel={onCancel}
            pending={deleting}
            error={error}
            title="Delete storage volume"
            subtitle={volumeTitle(volume)}
            formId="delete-storage-volume-form"
            onSubmit={submitConfirm}
            confirmLabel={deleting ? 'Deleting' : 'Delete volume'}
            confirmRef={confirmRef}
        >
            <p className="text-sm text-theme-muted">
                Removes this volume from Lens.
                {hasModelCaches ? ` ${modelCacheCount} model cache record(s) will be removed.` : ''}
            </p>

            <div className="space-y-2">
                <label className="flex items-start gap-2.5 rounded-lg border border-theme-border bg-theme-bg/40 px-3 py-2.5">
                    <Checkbox
                        checked={keepsModelFiles}
                        onChange={(event) => setSelectedKeepModelFiles(event.target.checked)}
                        disabled={deleting || keepsKubernetes}
                    />
                    <span className="min-w-0">
                        <span className="block text-xs font-medium text-theme-text">Keep model files</span>
                        <span className="mt-0.5 block break-words text-[11px] text-theme-muted">
                            {keepsModelFiles
                                ? 'Imported or pre-existing models are also kept.'
                                : ownedModelPaths.length
                                    ? `Will delete ${ownedModelPaths.length} Lens-downloaded folder(s): ${ownedPreview}${ownedExtra ? ` (+${ownedExtra} more)` : ''}. Imported or pre-existing models are kept.`
                                    : 'No Lens-downloaded model files will be deleted. Imported or pre-existing models are kept.'}
                        </span>
                    </span>
                </label>

                <label className="flex items-start gap-2.5 rounded-lg border border-theme-border bg-theme-bg/40 px-3 py-2.5">
                    <Checkbox
                        checked={keepsKubernetes}
                        onChange={(event) => {
                            const checked = event.target.checked;
                            setSelectedKeepKubernetesObjects(checked);
                            if (checked) setSelectedKeepModelFiles(true);
                        }}
                        disabled={deleting}
                    />
                    <span className="min-w-0">
                        <span className="block text-xs font-medium text-theme-text">Keep PV and PVC</span>
                        <span className="mt-0.5 block text-[11px] text-theme-muted">
                            Re-register later without an administrator. Model files are kept.
                        </span>
                    </span>
                </label>
            </div>

            <p className="break-all font-mono text-[11px] text-theme-muted">{volumeLocation(volume)}</p>
        </DeleteConfirmation>
    );
}

export default DeleteStorageVolumeModal;
