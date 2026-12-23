# Lens documentation site

The `@repo/docs` npm workspace lives here. Docusaurus reads both languages
directly from their source directories; there is no translation-copy stage.

## Layout and authoring

```text
docs/
  design/                     Canonical module designs
  site/
    i18n/
      en/docusaurus-plugin-content-docs/current/
      zh-CN/docusaurus-plugin-content-docs/
        current/
        current.json
        version-<tag>/        Generated zh-CN release snapshots (gitignored)
        version-<tag>.json    Generated zh-CN version labels (gitignored)
    scripts/                  Site preparation tools
    src/                      Pages, components and styles
    static/
      img/
        versioned/<tag>/      Generated per-release image snapshots (gitignored)
    versioned_docs/
      version-<tag>/          Generated English release snapshots (gitignored)
    versioned_sidebars/
      version-<tag>-sidebars.json  Generated sidebars (gitignored)
    versions.json             Generated release tags, newest first (gitignored)
    docusaurus.config.ts
    sidebars.ts
    package.json
```

Edit corresponding files under the two `current/` directories together, preserving
document IDs and public routes. The local search plugin hashes both source trees
so edits in either language invalidate its cached index. Chinese navigation/sidebar translations remain
under `i18n/zh-CN/`; the English homepage is in `src/pages/`, with its Chinese
translation under `i18n/zh-CN/docusaurus-plugin-content-pages/`.

The `current/` trees are the live `main` docs, served at the site root (`/`).
Release snapshots under `versioned_docs/version-<tag>/` and
`i18n/zh-CN/docusaurus-plugin-content-docs/version-<tag>/` are generated from
local `vX.Y.Z` Git tags by `scripts/sync-release-docs.mjs` during `start` and
`build`. They are gitignored, never committed, and served under `/<tag>/` (for
example `/v0.1.1/` and `/v0.1.0/`). Edit only `current/` for ongoing work; do
not hand-edit generated snapshots. Versioned pages hide their edit links, the
newest release has no banner and older releases show the unmaintained banner.
The generated `versions.json` lists the release tags newest first and drives
the version dropdown and banners in `docusaurus.config.ts`; without it the site
has no release versions.

The English Agentic architecture/evidence pages and contribution guide are the
only generated document pages. Edit `docs/design/agentic-deployment-design.md`
or root `CONTRIBUTING.md` instead. `scripts/sync-external-docs.mjs` projects them
into the English tree; their output paths are gitignored. Other English and
Chinese documents are tracked source files, not generated copies.

Only `i18n/zh-CN/` is exempt from the repository English check. English files
under `i18n/en/`, site source/configuration and repository documents remain checked.

## User documentation style

Write user guides and tutorials as tasks, not implementation reports:

- Start with the user's goal and put the most common task first.
- Name the page, visible control, input and expected result. Match labels to the
  current UI; in Chinese, retain the English label when needed to find a control.
- Give one recommended path before optional settings. Use short numbered steps
  and small decision tables instead of long paragraphs or inventories of fields.
- Put a requirement beside the step that needs it and link to the task that
  satisfies it. Explain what to do when an operation is blocked.
- Keep detailed references, such as evaluation Guide choices and parameters,
  out of the User Guide sidebar. Link them from the relevant module steps instead.
- Link specialized design references from the relevant Architecture overview
  section rather than listing them as sidebar children.
- Keep warnings about data loss, credentials, permissions and service interruption.
  Do not bury them in background explanation.
- Keep API schemas, internal request handling, component reuse, historical fixes
  and compatibility implementation details in API references or canonical designs.
- End a task with an observable result, not "continue in the workflow."
- Update both languages and check tutorial steps against their module guides.

## Release versions

Release snapshots are generated outputs, not repository content. Do not commit
`versioned_docs/`, `versioned_sidebars/`, `versions.json`,
`static/img/versioned/`, or the zh-CN `version-*` files, and do not use
`docusaurus docs:version`: it copies the working tree and does not run the
release tag's own canonical-page sync, image snapshotting or version-local link
rewrite. Use `scripts/sync-release-docs.mjs` instead, which runs automatically
as part of `start` and `build` (or explicitly via
`npm run sync-release-docs --workspace @repo/docs`).

The script discovers local exact `vMAJOR.MINOR.PATCH` tags from Git (no network),
resolves annotated tags to their commits and sorts them numerically descending.
For each tag it skips tags without `docs/site` and logs that clearly; otherwise
it validates required inputs, extracts the tag's docs from Git into an isolated
temporary directory (never the working tree), runs that tag's own
`scripts/sync-external-docs.mjs`, freezes the English and Chinese trees, converts
the tag's `sidebars.ts` to a versioned sidebar JSON, writes the zh-CN version
label file, copies referenced images to `static/img/versioned/<tag>/`, and
rewrites root-absolute internal links and image references to stay within the
version. The behavior for code fences, inline code and CRLF is preserved.
It stages all tags before replacing the managed generated outputs, then writes
`versions.json` newest first (or `[]` when there are no matching tags). A
deleted local tag disappears on the next run; reruns are deterministic and
idempotent, and current docs and `current.json` are never touched. Invalid
required tag content, sync failures, missing referenced images and malformed
sidebars or JSON fail the script (and therefore the build) before the managed
outputs are replaced, leaving the previous generated outputs untouched.
Replacing the managed outputs deletes them before copying the staged versions,
so an interruption during that final replace can leave the gitignored outputs
partial; they are disposable and the next run regenerates them.

Local development on a fresh clone needs the tags present:

```bash
git fetch --tags
npm ci
npm run docs:dev
```

Do not commit the generated snapshots. To test a particular release version,
make sure its tag exists locally (for example `git fetch --tags`).

Pushing to `main` updates the current docs and regenerates the immutable release
snapshots from the fetched tags. Pushing a `v*` tag also triggers
`.github/workflows/docs-deploy.yaml`, which checks out `main` with full history
and tags, builds the site from the repository root, and publishes the current
docs plus every release snapshot, so the new tag's version is compiled and
published without a snapshot PR. Run the workflow manually with
`workflow_dispatch` to rebuild or backfill all available tags. There is no PR
snapshot workflow and no committed snapshot output; PR docs checks fetch full
history and tags so they validate release snapshots too.

## Development and build

Install dependencies with `npm ci` from the repository root, then run:

```bash
npm run docs:dev
npm run docs:check
```

To preview Chinese from the repository root:

```bash
npm run start --workspace @repo/docs -- --locale zh-CN
```

Both `start` and `build` explicitly run canonical-page synchronization,
release-version generation from local tags, and the bounded GitHub-stat refresh
before Docusaurus. They do not rely on npm lifecycle hooks, which the
repository's `ignore-scripts=true` disables. GitHub-stat failures warn and
retain the existing value or create an empty fallback.

Broken routes, Markdown links and anchors fail `docs:build`; the docs CI job
runs it and therefore blocks merge. Build output is `docs/site/build/`, including
`zh-CN/` for Chinese. The `.docusaurus/`, `build/`, generated pages, generated
release versions and fetched stats are not committed.
Use `npm run serve --workspace @repo/docs` to inspect the built site.

## CI and publishing

`.github/workflows/docs-deploy.yaml` installs from the repository root, runs
the root `npm run docs:build` (which regenerates current docs and release
snapshots from tags) and uploads `docs/site/build/` to GitHub Pages. Pushes to
`main`, pushes of `v*` tags, and manual `workflow_dispatch` runs trigger
publishing. Site files, the canonical Agentic design, CONTRIBUTING, root
dependency manifests and npm configuration trigger main-branch publishing; tag
pushes ignore the path filters. The workflow checks out `main` with full
history and tags so tag-triggered builds compile the new release version
alongside the current docs. The site keeps the existing `/llm-d-lens/` base URL
and locale routes.
