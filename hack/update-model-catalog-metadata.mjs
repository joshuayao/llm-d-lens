import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { readFile, writeFile } from 'node:fs/promises';

const execFileAsync = promisify(execFile);
const entriesPath = new URL('../packages/shared/src/catalog/modelCatalogEntries.json', import.meta.url);
const outputPath = new URL('../packages/shared/src/catalog/modelCatalogMetadata.json', import.meta.url);
const contextKeys = [
    'max_position_embeddings',
    'max_sequence_length',
    'max_seq_len',
    'max_context_length',
    'context_length',
    'model_max_length',
    'n_positions',
];
// Only explicit output-token keys published by the model repo count; max_length
// is a sequence/context length and must not be treated as an output limit.
const outputKeys = ['max_new_tokens', 'max_output_tokens'];
// Verified output limits from the Azure AI model catalog
// (https://ai.azure.com/catalog/models, AzureML asset-gallery API
// modelLimits.textLimits.maxOutputTokens). Used only when neither the repo's
// generation_config nor existing metadata provides a positive output limit.
const CURATED_OUTPUT_LIMITS = {
    'deepseek-ai/DeepSeek-V4-Flash': 128000,
    'openai/gpt-oss-20b': 131072,
    'openai/gpt-oss-120b': 131072,
    'microsoft/Phi-4-multimodal-instruct': 4096,
};
const bytesPerParameter = {
    BOOL: 1,
    U8: 1,
    I8: 1,
    F8_E4M3: 1,
    F8_E5M2: 1,
    F8_E4M3FN: 1,
    BF16: 2,
    F16: 2,
    I16: 2,
    U16: 2,
    F32: 4,
    I32: 4,
    U32: 4,
    F64: 8,
    I64: 8,
    U64: 8,
};
const concurrency = 8;
const maxAttempts = 3;

function contextLength(value) {
    if (!value || typeof value !== 'object') return null;
    for (const key of contextKeys) {
        const candidate = Number(value[key]);
        if (Number.isSafeInteger(candidate) && candidate > 0 && candidate < 10_000_000) return candidate;
    }
    for (const child of Object.values(value)) {
        const found = contextLength(child);
        if (found) return found;
    }
    return null;
}

function outputLimit(value) {
    if (!value || typeof value !== 'object') return null;
    for (const key of outputKeys) {
        if (!Object.hasOwn(value, key)) continue;
        const candidate = Number(value[key]);
        if (!Number.isSafeInteger(candidate) || candidate <= 0) continue;
        return candidate < 10_000_000 ? candidate : null;
    }
    return null;
}

function supportsOutputLimit(modelType) {
    return modelType !== 'feature-extraction' && modelType !== 'text-ranking';
}

function delay(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

async function curlJson(url, { allowNotFound = false } = {}) {
    let lastError;
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
        try {
            const { stdout } = await execFileAsync('curl', [
                '--silent',
                '--show-error',
                '--location',
                '--max-time',
                '45',
                '--write-out',
                '\n%{http_code}',
                url,
            ]);
            const separator = stdout.lastIndexOf('\n');
            const status = Number(stdout.slice(separator + 1));
            const body = stdout.slice(0, separator);
            if (status === 404 && allowNotFound) return null;
            if (status < 200 || status >= 300) {
                const error = new Error(`HTTP ${status}`);
                error.status = status;
                throw error;
            }
            return JSON.parse(body);
        } catch (error) {
            lastError = error;
            const status = error.status;
            const retryable = status === undefined
                ? !(error instanceof SyntaxError)
                : status === 408 || status === 429 || status >= 500;
            if (!retryable || attempt === maxAttempts) break;
            await delay(750 * 2 ** (attempt - 1));
        }
    }
    throw lastError;
}

async function metadataFor(repository, existing, modelType) {
    const escapedRepository = repository.split('/').map(encodeURIComponent).join('/');
    const api = await curlJson(`https://huggingface.co/api/models/${escapedRepository}?expand[]=safetensors`);

    let config = null;
    try {
        config = await curlJson(`https://huggingface.co/${escapedRepository}/raw/main/config.json`, { allowNotFound: true });
    } catch (error) {
        console.warn(`Unable to fetch config for ${repository}: ${error.message}`);
    }

    let generationConfig = null;
    try {
        generationConfig = await curlJson(`https://huggingface.co/${escapedRepository}/raw/main/generation_config.json`, { allowNotFound: true });
    } catch (error) {
        console.warn(`Unable to fetch generation config for ${repository}: ${error.message}`);
    }

    const parameters = Object.entries(api?.safetensors?.parameters || {});
    const totalFileSize = Number(api?.safetensors?.totalFileSize);
    const totalBytes = parameters.length ? parameters.reduce((total, [dtype, count]) =>
        total + Number(count) * (bytesPerParameter[dtype] ?? NaN), 0) : NaN;
    // Quantized checkpoints report logical counts under a wider dtype, so the
    // dtype-bytes sum overcounts them; prefer the repository's actual file size.
    const sizeBytes = Number.isFinite(totalFileSize) && totalFileSize > 0
        ? totalFileSize
        : totalBytes;
    const weightGiB = Number.isFinite(sizeBytes) && sizeBytes > 0
        ? Number((sizeBytes / 1024 ** 3).toFixed(1))
        : null;
    const totalParameters = api?.safetensors?.total;
    const parametersB = typeof totalParameters === 'number' && Number.isFinite(totalParameters) && totalParameters > 0
        ? Number((totalParameters / 1e9).toFixed(2))
        : null;
    const fetchedContext = contextLength(config);
    const allowOutputLimit = supportsOutputLimit(modelType);
    const fetchedOutputLimit = allowOutputLimit ? outputLimit(generationConfig) : null;
    const existingOutputLimit = typeof existing?.maxOutputTokens === 'number'
        && Number.isSafeInteger(existing.maxOutputTokens)
        && existing.maxOutputTokens > 0
        && existing.maxOutputTokens < 10_000_000
        ? existing.maxOutputTokens
        : null;
    const curatedOutputLimit = allowOutputLimit ? CURATED_OUTPUT_LIMITS[repository] ?? null : null;

    const merged = {
        weightGiB: weightGiB ?? existing?.weightGiB ?? null,
        contextLength: fetchedContext ?? existing?.contextLength ?? null,
        parametersB: parametersB ?? existing?.parametersB ?? null,
    };
    // Precedence: fetched max_new_tokens/max_output_tokens, then an existing
    // positive metadata value, then the verified curated fallback. Values
    // derived from removed keys (such as max_length) must be cleaned from the
    // metadata file once; never derive an output limit from the context length.
    const resolvedOutputLimit = fetchedOutputLimit ?? existingOutputLimit ?? curatedOutputLimit;
    if (allowOutputLimit && resolvedOutputLimit !== null) {
        merged.maxOutputTokens = resolvedOutputLimit;
    }
    if (Object.hasOwn(existing, 'inputTypes')) merged.inputTypes = existing.inputTypes;
    if (Object.hasOwn(existing, 'outputTypes')) merged.outputTypes = existing.outputTypes;
    for (const [key, value] of Object.entries(existing)) {
        if (key === 'maxOutputTokens' && !allowOutputLimit) continue;
        if (!Object.hasOwn(merged, key)) merged[key] = value;
    }
    return merged;
}

async function mapWithConcurrency(items, limit, worker) {
    const results = new Array(items.length);
    let next = 0;
    async function run() {
        while (next < items.length) {
            const index = next;
            next += 1;
            results[index] = await worker(items[index], index);
        }
    }
    await Promise.all(Array.from({ length: Math.min(limit, items.length) }, run));
    return results;
}

const entries = JSON.parse(await readFile(entriesPath, 'utf8'));
const repositories = [...new Set((Array.isArray(entries) ? entries : [])
    .map((entry) => entry?.repository)
    .filter((repository) => typeof repository === 'string' && repository.trim() !== ''))];
if (repositories.length === 0) {
    console.error('No repositories found in modelCatalogEntries.json');
    process.exit(1);
}

let existingMetadata = {};
try {
    const parsed = JSON.parse(await readFile(outputPath, 'utf8'));
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) existingMetadata = parsed;
} catch (error) {
    console.warn(`Unable to read existing metadata: ${error.message}`);
}

const modelTypeByRepository = new Map((Array.isArray(entries) ? entries : [])
    .filter((entry) => typeof entry?.repository === 'string')
    .map((entry) => [entry.repository, entry.modelType]));

const results = await mapWithConcurrency(repositories, concurrency, async (repository) => {
    const existing = existingMetadata[repository] && typeof existingMetadata[repository] === 'object'
        ? existingMetadata[repository]
        : {};
    const modelType = modelTypeByRepository.get(repository);
    try {
        return [repository, await metadataFor(repository, existing, modelType)];
    } catch (error) {
        console.warn(`Unable to fetch ${repository}: ${error.message}`);
        const fallback = {
            weightGiB: null,
            contextLength: null,
            parametersB: null,
            ...existing,
        };
        if (!supportsOutputLimit(modelType)) delete fallback.maxOutputTokens;
        return [repository, fallback];
    }
});

await writeFile(outputPath, `${JSON.stringify(Object.fromEntries(results), null, 2)}\n`);
