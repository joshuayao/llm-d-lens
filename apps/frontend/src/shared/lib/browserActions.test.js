import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { copyText, wrapScriptForClipboard } from './clipboard.js';
import { downloadBlob } from './download.js';

function globals(t, values) {
    for (const [key, value] of Object.entries(values)) {
        const original = Object.getOwnPropertyDescriptor(globalThis, key);
        Object.defineProperty(globalThis, key, {value, configurable: true});
        t.after(() => original ? Object.defineProperty(globalThis, key, original) : delete globalThis[key]);
    }
}

test('copy uses clipboard API; denial can use fallback and restores focus', async (t) => {
    let copied;
    globals(t, {navigator: {clipboard: {writeText: async (text) => {copied = text;}}}});
    await copyText('endpoint');
    assert.equal(copied, 'endpoint');
    let removed = false;
    let restored = false;
    const area = {style: {}, focus() {}, select() {}, remove() {removed = true;}};
    globals(t, {document: {activeElement: {focus() {restored = true;}}, createElement: () => area, body: {appendChild() {}}, execCommand: () => true}});
    navigator.clipboard.writeText = async () => {throw new Error('denied');};
    await copyText('fallback');
    assert.equal(area.value, 'fallback');
    assert.equal(removed, true);
    assert.equal(restored, true);
    document.execCommand = () => false;
    await assert.rejects(copyText('failure'), /Copy failed/);
});
test('copy works without secure-context API and removes textarea on exceptions', async (t) => {
    let removed = false;
    globals(t, {navigator: {}, document: {createElement: () => ({style: {}, focus() {}, select() {}, remove() {removed = true;}}), body: {appendChild() {}}, execCommand() {throw new Error('unavailable');}}});
    await assert.rejects(copyText('endpoint'), /unavailable/);
    assert.equal(removed, true);
});
test('download delays URL revocation until browser can consume it and removes anchor', (t) => {
    t.mock.timers.enable({apis: ['setTimeout']});
    const revoked = [];
    let clicked = false;
    let removed = false;
    const anchor = {click() {clicked = true;}, remove() {removed = true;}};
    globals(t, {document: {createElement: () => anchor, body: {appendChild() {}}}});
    t.mock.method(URL, 'createObjectURL', () => 'blob:test');
    t.mock.method(URL, 'revokeObjectURL', url => revoked.push(url));
    downloadBlob(new Blob(['report']), 'report.md');
    assert.equal(anchor.download, 'report.md');
    assert.equal(clicked && removed, true);
    assert.deepEqual(revoked, []);
    t.mock.timers.tick(1000);
    assert.deepEqual(revoked, ['blob:test']);
});

test('wrapScriptForClipboard runs the script in a child bash and normalizes CRLF', () => {
    const wrapped = wrapScriptForClipboard('#!/bin/bash\r\nset -euo pipefail\r\nexit 3\r\n');

    assert.match(wrapped, /^bash <<'LENS_ADMIN_SCRIPT_[a-z0-9]+'\n/);
    assert.ok(wrapped.includes('#!/bin/bash\nset -euo pipefail\nexit 3\n'));
    assert.equal(wrapped.includes('\r'), false);
    const delimiter = /^bash <<'([^']+)'/.exec(wrapped)[1];
    assert.equal(wrapped.split('\n').filter((line) => line === delimiter).length, 1);
    assert.ok(wrapped.endsWith(`${delimiter}\n`));
});

test('wrapScriptForClipboard never reuses a delimiter that appears in the script', () => {
    // random() => 0 makes the first candidate LENS_ADMIN_SCRIPT_0; the script
    // already contains that line, so the wrapper must fall back.
    const script = 'echo before\nLENS_ADMIN_SCRIPT_0\necho after';
    const wrapped = wrapScriptForClipboard(script, { random: () => 0 });
    const delimiter = /^bash <<'([^']+)'/.exec(wrapped)[1];

    assert.equal(delimiter, 'LENS_ADMIN_SCRIPT_0_2');
    assert.notEqual(delimiter, 'LENS_ADMIN_SCRIPT_0');
    assert.ok(script.split('\n').includes('LENS_ADMIN_SCRIPT_0'));
});

test('a wrapped script exits inside the child bash and leaves the parent alive', () => {
    const wrapped = wrapScriptForClipboard('set -e\nfalse\nexit 1');
    const result = spawnSync('bash', ['-c', `${wrapped}\nprintf 'alive\\n'`], { encoding: 'utf8' });
    assert.equal(result.status, 0);
    assert.equal(result.stdout, 'alive\n');

    // Control: unwrapped, the same script exits the invoking shell first.
    const control = spawnSync('bash', ['-c', "set -e\nfalse\nexit 1\nprintf 'alive\\n'"], { encoding: 'utf8' });
    assert.equal(control.stdout, '');
});
