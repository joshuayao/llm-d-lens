/** Copy text in secure contexts and legacy HTTP deployments. Reject on failure. */
export async function copyText(value) {
    if (globalThis.navigator?.clipboard?.writeText) {
        try {
            await navigator.clipboard.writeText(value);
            return;
        } catch {
            // Some browsers expose the API but deny access; try the HTTP fallback.
        }
    }
    const previousFocus = document.activeElement;
    const textarea = document.createElement('textarea');
    textarea.value = value;
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    try {
        document.body.appendChild(textarea);
        textarea.focus();
        textarea.select();
        if (!document.execCommand('copy')) throw new Error('Copy failed');
    } finally {
        textarea.remove();
        previousFocus?.focus?.();
    }
}

/** Short hint shown beside Copy/Download actions for admin shell scripts. */
export const PASTE_SAFE_SCRIPT_HINT = 'Run with bash, or use Copy. Copied scripts run in a child shell.';

/**
 * Wrap a generated admin/cleanup shell script so pasting it into an interactive
 * terminal cannot close that terminal. The script runs in a child bash through
 * a quoted here-document, so `exit`, `return` and `set -e` failures stay inside
 * the child. The delimiter is checked against every script line and retried
 * until it cannot terminate the here-document early.
 */
export function wrapScriptForClipboard(script, { random = Math.random } = {}) {
    const body = String(script ?? '').replace(/\r\n/g, '\n');
    const lines = new Set(body.split('\n').map((line) => line.trim()));
    let delimiter = '';
    let attempt = 0;
    do {
        attempt += 1;
        const suffix = String(random?.() ?? '').replace(/[^a-z0-9]/gi, '').slice(0, 10) || 'x';
        delimiter = `LENS_ADMIN_SCRIPT_${suffix}${attempt > 1 ? `_${attempt}` : ''}`;
    } while (lines.has(delimiter));
    const terminated = body.endsWith('\n') ? body : `${body}\n`;
    return `bash <<'${delimiter}'\n${terminated}${delimiter}\n`;
}
