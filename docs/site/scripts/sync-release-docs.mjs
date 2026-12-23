#!/usr/bin/env node
// Generates Docusaurus release-version snapshots from local `vX.Y.Z` Git tags
// so the docs site can show a version dropdown with historical releases
// alongside the live `main` docs. No snapshot output is committed; every
// `start`/`build` regenerates the gitignored versioned trees from the tags.
//
// Usage: node scripts/sync-release-docs.mjs
//        npm run sync-release-docs --workspace @repo/docs
//
// Tags are discovered locally (no network). Each exact `vMAJOR.MINOR.PATCH`
// tag is resolved to its commit, its docs are extracted from Git into an
// isolated temporary directory (never the working tree), and that tag's own
// sync-external-docs.mjs regenerates its canonical pages. Deterministic
// rewrites keep historical navigation and images inside the frozen version:
//   - static images referenced as /img/... are copied to
//     static/img/versioned/<tag>/... and the references are rewritten.
//   - root-absolute internal doc links are prefixed with /<tag> when the
//     destination is a known doc route of that snapshot.
// Outputs (all gitignored):
//   docs/site/versioned_docs/version-<tag>/
//   docs/site/i18n/zh-CN/docusaurus-plugin-content-docs/version-<tag>/
//   docs/site/i18n/zh-CN/docusaurus-plugin-content-docs/version-<tag>.json
//   docs/site/versioned_sidebars/version-<tag>-sidebars.json
//   docs/site/static/img/versioned/<tag>/
//   docs/site/versions.json
//
// All tags are validated and staged before the managed outputs are replaced, so
// validation and staging failures leave the previous generated outputs
// untouched. Replacing the managed outputs deletes them before copying the new
// staged versions, so an interruption during that final replace can leave the
// gitignored outputs partial; they are disposable and regenerated on the next
// run. Deleting a local tag removes its stale generated version on the next
// run. Current docs are never modified.
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { cp, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const SITE_DIR = join(__dirname, '..');
const REPO_ROOT = join(SITE_DIR, '..', '..');

const TAG_PATTERN = /^v(\d+)\.(\d+)\.(\d+)$/;
const EN_DOCS_REL = 'docs/site/i18n/en/docusaurus-plugin-content-docs/current';
const ZH_DOCS_REL = 'docs/site/i18n/zh-CN/docusaurus-plugin-content-docs/current';
const ZH_CURRENT_JSON_REL = 'docs/site/i18n/zh-CN/docusaurus-plugin-content-docs/current.json';
const ZH_VERSION_DIR = 'i18n/zh-CN/docusaurus-plugin-content-docs';
const REQUIRED_TAG_PATHS = [
  EN_DOCS_REL,
  ZH_DOCS_REL,
  'docs/site/scripts/sync-external-docs.mjs',
  'docs/site/sidebars.ts',
  'CONTRIBUTING.md',
  'docs/design/agentic-deployment-design.md',
  'docs/site/static/img',
];
const REQUIRED_TAG_DIRS = [
  EN_DOCS_REL,
  ZH_DOCS_REL,
  'docs/site/static/img',
];
const GENERATED_EN_DOCS = [
  'architecture/agentic-deployment.md',
  'architecture/agentic-planning-evidence.md',
  'resources/contributing.md',
];

const IMAGE_REF_PATTERN = /(?<![A-Za-z0-9_.:/-])\/img\/([A-Za-z0-9._/-]*[A-Za-z0-9_-])/g;
const MARKDOWN_LINK_PATTERN = /\]\((\s*<?)(\/[^)\s>]*)([^)]*)\)/g;
const JSX_LINK_PATTERN = /(\b(?:href|to)\s*=\s*)(["'])(\/[^"']*)\2/g;
// Allow container/JSX indentation (for example fenced blocks indented inside
// <TabItem>) in addition to the up-to-three spaces CommonMark allows.
const FENCE_PATTERN = /^([ \t]*)(`{3,}|~{3,})(.*)$/;

function fail(message) {
  throw new Error(message);
}

function git(args, options = {}) {
  return execFileSync('git', args, {
    cwd: REPO_ROOT,
    maxBuffer: 256 * 1024 * 1024,
    ...options,
  });
}

function listReleaseTags() {
  const out = git(['for-each-ref', '--format=%(refname:lstrip=2)', 'refs/tags'], { encoding: 'utf8' });
  return [...new Set(
    out.split('\n').map((line) => line.trim()).filter((tag) => TAG_PATTERN.test(tag)),
  )];
}

function resolveTagCommit(tag) {
  try {
    return git(['rev-parse', '--verify', `${tag}^{commit}`], { encoding: 'utf8' }).trim();
  } catch {
    fail(`Could not resolve Git tag "${tag}" (try git fetch --tags)`);
  }
}

function commitPathExists(commit, path) {
  try {
    execFileSync('git', ['cat-file', '-e', `${commit}:${path}`], {
      cwd: REPO_ROOT,
      stdio: 'ignore',
    });
    return true;
  } catch {
    return false;
  }
}

function sortTagsDescending(tags) {
  const parsed = tags.map((tag) => {
    const match = TAG_PATTERN.exec(tag);
    if (!match) fail(`Invalid release tag: ${tag}`);
    const [, major, minor, patch] = match;
    return { tag, major: Number(major), minor: Number(minor), patch: Number(patch) };
  });
  return parsed
    .sort((a, b) => b.major - a.major || b.minor - a.minor || b.patch - a.patch)
    .map(({ tag }) => tag);
}

async function listFiles(root) {
  const out = [];
  async function walk(dir) {
    const entries = await readdir(dir, { withFileTypes: true });
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) await walk(full);
      else if (entry.isFile()) out.push(relative(root, full).split(sep).join('/'));
    }
  }
  await walk(root);
  return out;
}

async function loadMarkdown(root) {
  const files = await listFiles(root);
  const markdown = [];
  for (const rel of files) {
    if (!/\.mdx?$/.test(rel)) continue;
    const fullPath = join(root, rel);
    markdown.push({ rel, fullPath, content: await readFile(fullPath, 'utf8') });
  }
  return markdown;
}

function normalizeRoute(route) {
  let out = route.trim();
  if (!out.startsWith('/')) out = `/${out}`;
  if (out.length > 1) out = out.replace(/\/+$/, '') || '/';
  return out;
}

function frontmatterSlug(content) {
  const match = content.match(/^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/);
  if (!match) return null;
  const line = match[1].match(/^[ \t]*slug:[ \t]*(.+?)[ \t]*\r?$/m);
  if (!line) return null;
  let value = line[1].trim();
  if ((value.startsWith('"') && value.endsWith('"'))
      || (value.startsWith("'") && value.endsWith("'"))) {
    value = value.slice(1, -1);
  }
  return value;
}

function buildKnownRoutes(markdown) {
  const routes = new Set();
  for (const { rel, content } of markdown) {
    const noExt = rel.replace(/\.mdx?$/, '');
    const fromPath = normalizeRoute(`/${noExt}`);
    if (fromPath !== '/') routes.add(fromPath);
    if (/(?:^|\/)index$/.test(noExt)) {
      const dir = noExt.replace(/(?:^|\/)index$/, '');
      if (dir) {
        const indexRoute = normalizeRoute(`/${dir}`);
        if (indexRoute !== '/') routes.add(indexRoute);
      }
    }
    const slug = frontmatterSlug(content);
    if (slug) {
      const slugRoute = normalizeRoute(slug);
      if (slugRoute !== '/') routes.add(slugRoute);
    }
  }
  return routes;
}

function rewriteTarget(target, routes, tag) {
  if (!target.startsWith('/') || target.startsWith('//')) return target;
  const cut = target.search(/[?#]/);
  const pathPart = cut === -1 ? target : target.slice(0, cut);
  const suffix = cut === -1 ? '' : target.slice(cut);
  if (pathPart.startsWith('/img/')) return target;
  const normalized = normalizeRoute(pathPart);
  if (normalized === '/' || !routes.has(normalized)) return target;
  return `/${tag}${pathPart}${suffix}`;
}

function isEscaped(text, index) {
  let backslashes = 0;
  for (let cursor = index - 1; cursor >= 0 && text[cursor] === '\\'; cursor -= 1) {
    backslashes += 1;
  }
  return backslashes % 2 === 1;
}

// Apply transformLine only to text outside inline code spans. Backtick runs
// delimit code spans of matching length (CommonMark), including spans that
// continue across line breaks; unmatched backticks are literal text.
function mapOutsideInlineCode(text, transformSegment) {
  let out = '';
  let last = 0;
  let index = 0;
  while (index < text.length) {
    if (text[index] !== '`' || isEscaped(text, index)) {
      index += 1;
      continue;
    }
    let ticks = 0;
    while (text[index + ticks] === '`') ticks += 1;
    const openEnd = index + ticks;
    let scan = openEnd;
    let closeEnd = -1;
    while (scan < text.length) {
      if (text[scan] !== '`') {
        scan += 1;
        continue;
      }
      let run = 0;
      while (text[scan + run] === '`') run += 1;
      if (run === ticks) {
        closeEnd = scan + run;
        break;
      }
      scan += run;
    }
    if (closeEnd === -1) {
      index = openEnd;
      continue;
    }
    out += transformSegment(text.slice(last, index));
    out += text.slice(index, closeEnd);
    last = closeEnd;
    index = closeEnd;
  }
  out += transformSegment(text.slice(last));
  return out;
}

function parseFenceLine(line) {
  const match = FENCE_PATTERN.exec(line);
  if (!match) return null;
  const [, indent, marker, info] = match;
  // CommonMark: a backtick fence's info string cannot contain backticks.
  if (marker[0] === '`' && info.includes('`')) return null;
  return { indent: indent.length, marker, info };
}

function isFenceClose(candidate, fence) {
  return candidate.marker[0] === fence.marker
    && candidate.marker.length >= fence.length
    && !candidate.info.trim()
    && candidate.indent <= Math.max(3, fence.indent);
}

function rewriteMarkdownOutsideCode(content, transformLine) {
  const transformSegment = (segment) => segment
    .split('\n')
    .map(transformLine)
    .join('\n');
  const out = [];
  let fence = null;
  let block = [];
  const flushBlock = () => {
    if (block.length === 0) return;
    out.push(mapOutsideInlineCode(block.join('\n'), transformSegment));
    block = [];
  };
  for (const rawLine of content.split('\n')) {
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
    const candidate = parseFenceLine(line);
    if (candidate) {
      if (!fence) {
        flushBlock();
        fence = {
          marker: candidate.marker[0],
          length: candidate.marker.length,
          indent: candidate.indent,
        };
        out.push(rawLine);
        continue;
      }
      if (isFenceClose(candidate, fence)) {
        fence = null;
        out.push(rawLine);
        continue;
      }
    }
    if (fence) {
      out.push(rawLine);
      continue;
    }
    if (!line.trim()) {
      block.push(rawLine);
      flushBlock();
      continue;
    }
    block.push(rawLine);
  }
  flushBlock();
  return out.join('\n');
}

function rewriteDocLinks(content, routes, tag) {
  return rewriteMarkdownOutsideCode(content, (line) => {
    let result = line.replace(MARKDOWN_LINK_PATTERN, (full, prefix, target, rest) => {
      const next = rewriteTarget(target, routes, tag);
      return next === target ? full : `](${prefix}${next}${rest})`;
    });
    result = result.replace(JSX_LINK_PATTERN, (full, prefix, quote, target) => {
      const next = rewriteTarget(target, routes, tag);
      return next === target ? full : `${prefix}${quote}${next}${quote}`;
    });
    return result;
  });
}

async function rewriteImages(markdown, staticImgRoot, tag, treeLabel) {
  const referenced = new Set();
  for (const file of markdown) {
    file.content = rewriteMarkdownOutsideCode(file.content, (segment) => {
      for (const match of segment.matchAll(IMAGE_REF_PATTERN)) {
        const rel = match[1];
        if (!rel || rel.split('/').some((part) => part === '' || part === '.' || part === '..')) {
          fail(`Invalid image reference /img/${rel} in ${treeLabel}/${file.rel}`);
        }
        const source = join(staticImgRoot, rel);
        if (!existsSync(source)) {
          fail(`Tag ${tag} references missing image /img/${rel} in ${treeLabel}/${file.rel}`);
        }
        referenced.add(rel);
      }
      return segment.replace(
        IMAGE_REF_PATTERN,
        (full, rel) => `/img/versioned/${tag}/${rel}`,
      );
    });
  }
  return referenced;
}

function jsonString(value) {
  return `${JSON.stringify(value, null, 2)}\n`;
}

async function convertSidebars(sidebarsPath, tag) {
  const source = await readFile(sidebarsPath, 'utf8');
  let sidebars;
  let typescript = null;
  try {
    typescript = await import('typescript');
  } catch {
    // Fall through to the minimal loader below.
  }
  const transpileModule = typescript?.transpileModule ?? typescript?.default?.transpileModule;
  if (typeof transpileModule === 'function') {
    const ts = typescript.default ?? typescript;
    const js = transpileModule(source, {
      compilerOptions: {
        module: ts.ModuleKind.CommonJS,
        target: ts.ScriptTarget.ES2022,
        esModuleInterop: true,
      },
    }).outputText;
    const moduleObject = { exports: {} };
    const requireStub = (id) => fail(`Unexpected require(${JSON.stringify(id)}) in ${tag} sidebars.ts`);
    new Function('exports', 'module', 'require', js)(moduleObject.exports, moduleObject, requireStub);
    sidebars = moduleObject.exports.default ?? moduleObject.exports;
  } else {
    // Minimal loader for the plain sidebars.ts shape if TypeScript is not
    // resolvable (for example when dependencies were not installed at root).
    const js = source
      .replace(/^\s*import\b[\s\S]*?;\s*$/gm, '')
      .replace(/\bexport\s+default\s+([A-Za-z_$][\w$]*)\s*;?/, 'return $1;')
      .replace(/\b(const|let|var)\s+([A-Za-z_$][\w$]*)\s*:\s*[^=]+=/, '$1 $2 =');
    sidebars = new Function(js)();
  }
  const serialized = jsonString(sidebars);
  const validated = JSON.parse(serialized);
  if (!validated || typeof validated !== 'object'
      || !Array.isArray(validated.docsSidebar)
      || !Array.isArray(validated.contributingSidebar)) {
    fail(`Converted ${tag} sidebars.ts is missing docsSidebar or contributingSidebar`);
  }
  return serialized;
}

async function buildZhVersionJson(tag, hasCurrentJson, extractedZhCurrentJson) {
  let source = {};
  if (hasCurrentJson) {
    try {
      source = JSON.parse(await readFile(extractedZhCurrentJson, 'utf8'));
    } catch (error) {
      fail(`Could not parse ${tag}'s zh-CN current.json: ${error.message}`);
    }
    if (!source || typeof source !== 'object' || Array.isArray(source)) {
      fail(`${tag}'s zh-CN current.json is not a JSON object`);
    }
  }
  const copy = JSON.parse(JSON.stringify(source));
  return {
    ...copy,
    'version.label': {
      message: tag,
      description: `The label for version ${tag}`,
    },
  };
}

// Stage one tag's versioned outputs under stageRoot. Returns false when the
// tag has no docs/site directory and was skipped.
async function stageTag(tag, commit, stageRoot) {
  if (!commitPathExists(commit, 'docs/site')) {
    console.log(`sync-release-docs: tag ${tag} has no docs/site directory; skipping.`);
    return false;
  }

  const missing = REQUIRED_TAG_PATHS.filter((path) => !commitPathExists(commit, path));
  if (missing.length > 0) {
    fail(`Tag ${tag} is missing required docs snapshot inputs:\n - ${missing.join('\n - ')}`);
  }
  const hasZhCurrentJson = commitPathExists(commit, ZH_CURRENT_JSON_REL);

  const tempRoot = await mkdtemp(join(tmpdir(), 'lens-docs-release-tag-'));
  try {
    const extractPaths = [...REQUIRED_TAG_PATHS, ...(hasZhCurrentJson ? [ZH_CURRENT_JSON_REL] : [])];
    const listed = git(['ls-tree', '-r', '--name-only', '-z', commit, '--', ...extractPaths], { encoding: 'utf8' });
    const files = [...new Set(listed.split('\0').filter(Boolean))].sort();
    for (const dir of REQUIRED_TAG_DIRS) {
      if (!files.some((file) => file.startsWith(`${dir}/`))) {
        fail(`Tag ${tag} has no files under required directory ${dir}`);
      }
    }
    for (const rel of files) {
      const dest = join(tempRoot, rel);
      await mkdir(dirname(dest), { recursive: true });
      await writeFile(dest, git(['show', `${commit}:${rel}`]));
    }

    const tempSite = join(tempRoot, 'docs/site');
    const tempEn = join(tempRoot, EN_DOCS_REL);
    const tempZh = join(tempRoot, ZH_DOCS_REL);
    const tempSyncScript = join(tempRoot, 'docs/site/scripts/sync-external-docs.mjs');
    try {
      const stdout = execFileSync(process.execPath, [tempSyncScript], {
        cwd: tempRoot,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      if (stdout.trim()) console.log(stdout.trim());
    } catch (error) {
      const detail = error.stderr || error.stdout || error.message;
      fail(`Failed to run ${tag}'s sync-external-docs.mjs:\n${detail}`);
    }
    for (const generated of GENERATED_EN_DOCS) {
      if (!existsSync(join(tempEn, generated))) {
        fail(`${tag}'s sync-external-docs.mjs did not generate ${generated}`);
      }
    }

    const enMarkdown = await loadMarkdown(tempEn);
    const zhMarkdown = await loadMarkdown(tempZh);
    if (enMarkdown.length === 0) fail(`Tag ${tag} has no English Markdown documents`);
    if (zhMarkdown.length === 0) fail(`Tag ${tag} has no zh-CN Markdown documents`);

    const tempStaticImg = join(tempRoot, 'docs/site/static/img');
    const enImages = await rewriteImages(enMarkdown, tempStaticImg, tag, 'en');
    const zhImages = await rewriteImages(zhMarkdown, tempStaticImg, tag, 'zh-CN');
    const referencedImages = new Set([...enImages, ...zhImages]);

    const enRoutes = buildKnownRoutes(enMarkdown);
    const zhRoutes = buildKnownRoutes(zhMarkdown);
    for (const file of enMarkdown) {
      file.content = rewriteDocLinks(file.content, enRoutes, tag);
      await writeFile(file.fullPath, file.content, 'utf8');
    }
    for (const file of zhMarkdown) {
      file.content = rewriteDocLinks(file.content, zhRoutes, tag);
      await writeFile(file.fullPath, file.content, 'utf8');
    }

    const sidebarsJson = await convertSidebars(join(tempSite, 'sidebars.ts'), tag);
    const zhVersionJson = await buildZhVersionJson(
      tag,
      hasZhCurrentJson,
      join(tempRoot, ZH_CURRENT_JSON_REL),
    );

    // Stage outputs only after all validation and transformations succeeded.
    const stagedEnDest = join(stageRoot, 'versioned_docs', `version-${tag}`);
    await mkdir(dirname(stagedEnDest), { recursive: true });
    await cp(tempEn, stagedEnDest, { recursive: true });

    const stagedZhDest = join(stageRoot, ZH_VERSION_DIR, `version-${tag}`);
    await mkdir(dirname(stagedZhDest), { recursive: true });
    await cp(tempZh, stagedZhDest, { recursive: true });

    const stagedImagesDest = join(stageRoot, 'static', 'img', 'versioned', tag);
    if (referencedImages.size > 0) {
      for (const rel of [...referencedImages].sort()) {
        const dest = join(stagedImagesDest, rel);
        await mkdir(dirname(dest), { recursive: true });
        await cp(join(tempStaticImg, rel), dest);
      }
    }

    const stagedSidebarsOut = join(stageRoot, 'versioned_sidebars', `version-${tag}-sidebars.json`);
    await mkdir(dirname(stagedSidebarsOut), { recursive: true });
    await writeFile(stagedSidebarsOut, sidebarsJson, 'utf8');

    const stagedZhVersionOut = join(stageRoot, ZH_VERSION_DIR, `version-${tag}.json`);
    await mkdir(dirname(stagedZhVersionOut), { recursive: true });
    await writeFile(stagedZhVersionOut, jsonString(zhVersionJson), 'utf8');

    console.log(`sync-release-docs: staged version ${tag}`);
    return true;
  } finally {
    await rm(tempRoot, { recursive: true, force: true });
  }
}

async function replaceManagedOutputs(stageRoot, versions) {
  // Remove every managed generated root so tags deleted locally disappear.
  await rm(join(SITE_DIR, 'versioned_docs'), { recursive: true, force: true });
  await rm(join(SITE_DIR, 'versioned_sidebars'), { recursive: true, force: true });
  await rm(join(SITE_DIR, 'static', 'img', 'versioned'), { recursive: true, force: true });
  await rm(join(SITE_DIR, 'versions.json'), { force: true });

  const zhPluginDir = join(SITE_DIR, ZH_VERSION_DIR);
  if (existsSync(zhPluginDir)) {
    const entries = await readdir(zhPluginDir, { withFileTypes: true });
    for (const entry of entries) {
      const isVersionDir = entry.isDirectory() && entry.name.startsWith('version-');
      const isVersionJson = entry.isFile() && /^version-.*\.json$/.test(entry.name);
      if (isVersionDir || isVersionJson) {
        await rm(join(zhPluginDir, entry.name), { recursive: true, force: true });
      }
    }
  }

  // Copy staged outputs into place.
  for (const rel of ['versioned_docs', 'versioned_sidebars', 'static/img/versioned']) {
    const src = join(stageRoot, ...rel.split('/'));
    if (!existsSync(src)) continue;
    const dest = join(SITE_DIR, ...rel.split('/'));
    await mkdir(dirname(dest), { recursive: true });
    await cp(src, dest, { recursive: true });
  }

  const stagedZhPluginDir = join(stageRoot, ZH_VERSION_DIR);
  if (existsSync(stagedZhPluginDir)) {
    await mkdir(zhPluginDir, { recursive: true });
    for (const name of await readdir(stagedZhPluginDir)) {
      await cp(join(stagedZhPluginDir, name), join(zhPluginDir, name), { recursive: true });
    }
  }

  await writeFile(join(SITE_DIR, 'versions.json'), jsonString(versions), 'utf8');
}

async function main() {
  const tags = sortTagsDescending(listReleaseTags());
  const stageRoot = await mkdtemp(join(tmpdir(), 'lens-docs-release-stage-'));
  try {
    const stagedVersions = [];
    for (const tag of tags) {
      const commit = resolveTagCommit(tag);
      const staged = await stageTag(tag, commit, stageRoot);
      if (staged) stagedVersions.push(tag);
    }
    const versions = sortTagsDescending(stagedVersions);

    await replaceManagedOutputs(stageRoot, versions);

    if (versions.length === 0) {
      console.log('sync-release-docs: no release tags found; cleared generated release versions.');
    } else {
      console.log(`sync-release-docs: generated versions: ${versions.join(', ')}`);
    }
    console.log(`  ${relative(REPO_ROOT, join(SITE_DIR, 'versions.json'))}`);
  } finally {
    await rm(stageRoot, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error(`sync-release-docs: ${error.message}`);
  process.exit(1);
});
