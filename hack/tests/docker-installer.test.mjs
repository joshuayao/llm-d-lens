import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { execFileSync, spawnSync } from 'node:child_process';

const REPO_ROOT = resolve('.');
const INSTALLER_PATH = resolve('scripts/LensInstaller-Docker.sh');
const RUN_BACKEND_PATH = resolve('hack/run-backend.sh');
const CERT_SCRIPT_PATH = resolve('hack/generate-self-signed-cert.sh');

const BASH32_FORBIDDEN = [
  { name: 'declare -A', pattern: /\bdeclare\s+-A\b/ },
  { name: 'mapfile', pattern: /\bmapfile\b/ },
  { name: 'readarray', pattern: /\breadarray\b/ },
  { name: '${var,,}', pattern: /\$\{[A-Za-z_][A-Za-z0-9_]*,,/ },
  { name: '${var^^}', pattern: /\$\{[A-Za-z_][A-Za-z0-9_]*\^\^/ },
  { name: '|&', pattern: /\|&/ },
  { name: 'coproc', pattern: /\bcoproc\b/ },
  { name: 'date +%N', pattern: /date[^#\n]*%N/ },
  { name: 'sed -i', pattern: /\bsed\s+-i\b/ },
  { name: 'readlink -f', pattern: /\breadlink\s+-f\b/ },
];

function stripCommentLines(source) {
  return source
    .split('\n')
    .filter(line => !/^\s*#/.test(line))
    .join('\n');
}

function assertBash32Portable(filePath, { allowHostnameDashI = false } = {}) {
  const raw = readFileSync(filePath, 'utf8');
  const code = stripCommentLines(raw);
  for (const rule of BASH32_FORBIDDEN) {
    assert.equal(
      rule.pattern.test(code),
      false,
      `${filePath} must not use non-Bash-3.2/non-POSIX construct: ${rule.name}`,
    );
  }
  if (!allowHostnameDashI) {
    assert.equal(
      /\bhostname\s+-I\b/.test(code),
      false,
      `${filePath} must not use GNU-only 'hostname -I'`,
    );
  }
}

function extractEmbeddedHeredoc(scriptText, filename) {
  const startMarker = `# BEGIN EMBEDDED ${filename}`;
  const endMarker = `# END EMBEDDED ${filename}`;
  const startIdx = scriptText.indexOf(startMarker);
  const endIdx = scriptText.indexOf(endMarker);
  assert.notEqual(startIdx, -1, `Missing ${startMarker} in ${INSTALLER_PATH}`);
  assert.notEqual(endIdx, -1, `Missing ${endMarker} in ${INSTALLER_PATH}`);
  const block = scriptText.slice(startIdx + startMarker.length, endIdx);
  const lines = block.split('\n');
  // lines[0] is empty after startMarker, lines[1] is "    cat <<'__LENS_...__' > \"$1\""
  const catIdx = lines.findIndex(line => /^\s*cat\s+<<'__LENS_/.test(line));
  assert.notEqual(catIdx, -1, `Missing heredoc start inside ${startMarker}`);
  const eofIdx = lines.findIndex((line, i) => i > catIdx && /^__LENS_.*__$/.test(line));
  assert.notEqual(eofIdx, -1, `Missing heredoc terminator inside ${startMarker}`);
  return lines.slice(catIdx + 1, eofIdx).join('\n') + '\n';
}

function makeTempDir(t, prefix = 'lens-docker-test-') {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function createMockBin(
  root,
  {
    dockerLogPath,
    imageExists = true,
    certsExist = true,
    repoDigest = 'ghcr.io/llm-d-incubation/llm-d-lens@sha256:deadbeef',
    containerName = '/lens-app-1',
    initialAdminExists = true,
  } = {},
) {
  const binDir = join(root, 'mock-bin');
  mkdirSync(binDir, { recursive: true });

  const dockerScript = `#!/usr/bin/env bash
set -euo pipefail
log_file="${dockerLogPath}"
printf '%s\n' "$*" >> "$log_file"

if [[ "\${1:-}" == "info" ]]; then
  if [[ "\${2:-}" == "--format" && "\${3:-}" == "{{.Architecture}}" ]]; then
    echo "x86_64"
    exit 0
  fi
  if [[ "\${2:-}" == "--format" && "\${3:-}" == "{{.SecurityOptions}}" ]]; then
    echo "[name=seccomp,profile=builtin]"
    exit 0
  fi
  exit 0
fi

if [[ "\${1:-}" == "network" && "\${2:-}" == "inspect" ]]; then
  exit 0
fi

if [[ "\${1:-}" == "image" && "\${2:-}" == "inspect" ]]; then
  exit ${imageExists ? '0' : '1'}
fi

if [[ "\${1:-}" == "inspect" ]]; then
  if [[ "$*" == *"{{.Name}}"* ]]; then
    if [[ -n "${containerName}" ]]; then
      echo "${containerName}"
    fi
    exit 0
  fi
  if [[ -n "${repoDigest}" ]]; then
    echo "${repoDigest}"
  fi
  exit 0
fi

if [[ "\${1:-}" == "volume" ]]; then
  # Volumes listed (one per line) in existing-volumes.txt exist; rm drops them.
  volumes_file="${join(root, 'existing-volumes.txt')}"
  touch "$volumes_file"
  action="\${2:-}"
  shift 2 || true
  [[ "\${1:-}" == "--" ]] && shift
  case "$action" in
    inspect)
      grep -qxF -- "\${1:-}" "$volumes_file"
      exit $?
      ;;
    rm)
      for vol in "$@"; do
        grep -vxF -- "$vol" "$volumes_file" > "$volumes_file.tmp" || true
        mv "$volumes_file.tmp" "$volumes_file"
      done
      ;;
  esac
  exit 0
fi

if [[ "\${1:-}" == "compose" ]]; then
  shift
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --project-directory|--env-file|-f) shift 2 ;;
      *) break ;;
    esac
  done
  case "\${1:-}" in
    version)
      echo "2.29.1"
      exit 0
      ;;
    ps)
      if [[ "\${2:-}" == "-q" ]]; then
        echo "mock-container-id"
      else
        echo "NAME   STATUS"
        echo "app    running (healthy)"
      fi
      exit 0
      ;;
    run)
      # Consume stdin if any (e.g. kubeconfig sync or BYO TLS certs)
      if [[ ! -t 0 ]]; then
        cat > "${join(root, 'last-docker-run-stdin.txt')}"
      fi
      if [[ "${certsExist ? '1' : '0'}" == "0" && "$*" == *"test -s /etc/lens/certs/prism.crt"* ]]; then
        exit 1
      fi
      exit 0
      ;;
    exec)
      shift
      if [[ "$*" == *"initial_admin.txt"* && "$*" == *"test -f"* ]]; then
        exit ${initialAdminExists ? '0' : '1'}
      fi
      if [[ "$*" == *"cat /var/lib/lens/credentials/initial_admin.txt"* ]]; then
        echo "username: admin"
        echo "password: mock-password"
        exit 0
      fi
      exit 0
      ;;
    up|stop|restart|down|pull|build|logs)
      exit 0
      ;;
  esac
fi

exit 0
`;
  writeFileSync(join(binDir, 'docker'), dockerScript);
  chmodSync(join(binDir, 'docker'), 0o755);

  const curlScript = `#!/usr/bin/env bash
exit 0
`;
  writeFileSync(join(binDir, 'curl'), curlScript);
  chmodSync(join(binDir, 'curl'), 0o755);

  // Stub ss/lsof/nc so port_in_use reports free ports deterministically.
  writeFileSync(join(binDir, 'ss'), '#!/usr/bin/env bash\nexit 0\n');
  chmodSync(join(binDir, 'ss'), 0o755);

  return binDir;
}

test('shell scripts pass bash -n and strict Bash 3.2 portability lint', t => {
  const scripts = [
    { path: INSTALLER_PATH, allowHostnameDashI: false },
    { path: RUN_BACKEND_PATH, allowHostnameDashI: false },
    { path: CERT_SCRIPT_PATH, allowHostnameDashI: true },
  ];
  const entrypoint = resolve('deploy/docker-entrypoint.sh');
  if (existsSync(entrypoint)) {
    scripts.push({ path: entrypoint, allowHostnameDashI: false });
  }

  for (const entry of scripts) {
    execFileSync('bash', ['-n', entry.path]);
    assertBash32Portable(entry.path, { allowHostnameDashI: entry.allowHostnameDashI });
  }

  // Also check generated lensctl syntax & Bash 3.2 portability.
  const dir = makeTempDir(t);
  execFileSync('bash', ['-c', 'source "$1"; write_lensctl "$2"', 'test', INSTALLER_PATH, join(dir, 'lensctl')]);
  execFileSync('bash', ['-n', join(dir, 'lensctl')]);
  assertBash32Portable(join(dir, 'lensctl'));
});

test('release stamp and release check manage LENS_SOURCE_VERSION without sed -i', t => {
  const dir = makeTempDir(t);
  const copy = join(dir, 'LensInstaller-Docker.sh');
  copyFileSync(INSTALLER_PATH, copy);
  chmodSync(copy, 0o755);

  execFileSync('bash', [copy, 'release', 'check', 'main']);

  execFileSync('bash', [copy, 'release', 'stamp', 'v0.4.2']);
  execFileSync('bash', [copy, 'release', 'check', 'v0.4.2']);
  assert.equal((statSync(copy).mode & 0o111) !== 0, true, 'stamped installer remains executable');

  const mismatch = spawnSync('bash', [copy, 'release', 'check', 'main'], { encoding: 'utf8' });
  assert.notEqual(mismatch.status, 0);

  const invalid = spawnSync('bash', [copy, 'release', 'stamp', 'not-a-version'], { encoding: 'utf8' });
  assert.notEqual(invalid.status, 0);

  const defaults = execFileSync(
    'bash',
    ['-c', 'source "$1"; printf "%s:%s\\n" "$(default_tag_for_source_version)" "$(default_ref_for_source_version)"', 'test', copy],
    { encoding: 'utf8' },
  ).trim();
  assert.equal(defaults, 'v0.4.2:v0.4.2');
});

test('help, --no-apt, piped execution, and truncated pipe protection work', () => {
  const help = execFileSync('bash', [INSTALLER_PATH, '--help'], { encoding: 'utf8' });
  assert.match(help, /--mode MODE/);
  assert.match(help, /--kube-rewrite-localhost/);
  assert.match(help, /--docker-network/);

  const raw = readFileSync(INSTALLER_PATH, 'utf8');
  const piped = spawnSync('bash', ['-s', '--', '--help'], { input: raw, encoding: 'utf8' });
  assert.equal(piped.status, 0, piped.stderr);

  const truncated = raw.split('\n').slice(0, -2).join('\n');
  const truncatedRes = spawnSync('bash', ['-s', '--', '--help'], { input: truncated, encoding: 'utf8' });
  assert.notEqual(truncatedRes.status, 0, 'truncated pipe must not succeed');

  const noApt = execFileSync(
    'bash',
    ['-c', 'source "$1"; parse_args --no-apt --app-port 3456 --backend-port 4567; printf "%s:%s\\n" "$APP_PORT" "$BACKEND_PORT"', 'test', INSTALLER_PATH],
    { encoding: 'utf8' },
  );
  assert.match(noApt, /Ignoring --no-apt/);
  assert.match(noApt, /4567:4567/);
});

test('CLI validation rejects invalid options, missing external DB params in --silent, and non-empty install dir', t => {
  const dir = makeTempDir(t);
  const nonEmpty = join(dir, 'existing');
  mkdirSync(nonEmpty);
  writeFileSync(join(nonEmpty, 'file.txt'), 'occupied\n');

  const cases = [
    ['--mode invalid', /Invalid --mode/],
    ['--pull bogus', /Invalid --pull/],
    ['--db-mode sqlite', /Invalid --db-mode/],
    ['--db-engine sqlite', /Invalid --db-engine/],
    ['--kube-mount-mode copy', /Invalid --kube-mount-mode/],
    ['--silent --db-mode external', /requires --db-host, --db-port, --db-name, and --db-user/],
    ['--tls-cert /nonexistent/cert.pem', /must be provided together/],
  ];

  for (const [argStr, expectedErr] of cases) {
    const res = spawnSync('bash', [INSTALLER_PATH, ...argStr.split(' ')], { encoding: 'utf8' });
    assert.notEqual(res.status, 0, `Expected failure for: ${argStr}`);
    assert.match(res.stderr, expectedErr, `Unexpected stderr for ${argStr}: ${res.stderr}`);
  }

  const nonEmptyRes = spawnSync(
    'bash',
    [INSTALLER_PATH, '--silent', '--install-dir', nonEmpty],
    { encoding: 'utf8' },
  );
  assert.notEqual(nonEmptyRes.status, 0);
  assert.match(nonEmptyRes.stderr, /not empty/);
});

test('embedded compose.yaml and compose.kube.yaml stay byte-identical to deploy/', t => {
  const installerText = readFileSync(INSTALLER_PATH, 'utf8');
  const embeddedCompose = extractEmbeddedHeredoc(installerText, 'compose.yaml');
  const embeddedKube = extractEmbeddedHeredoc(installerText, 'compose.kube.yaml');

  const deployComposePath = resolve('deploy/compose.yaml');
  const deployKubePath = resolve('deploy/compose.kube.yaml');
  assert.equal(existsSync(deployComposePath), true, 'deploy/compose.yaml must exist for byte-exact parity check');
  assert.equal(existsSync(deployKubePath), true, 'deploy/compose.kube.yaml must exist for byte-exact parity check');

  assert.equal(embeddedCompose, readFileSync(deployComposePath, 'utf8'), 'embedded compose.yaml drifted from deploy/compose.yaml');
  assert.equal(embeddedKube, readFileSync(deployKubePath, 'utf8'), 'embedded compose.kube.yaml drifted from deploy/compose.kube.yaml');

  // Verify the Bash writer helper emits identical bytes.
  const dir = makeTempDir(t);
  execFileSync('bash', ['-c', 'source "$1"; write_embedded_compose_yaml "$2"; write_embedded_compose_kube_yaml "$3"',
    'test', INSTALLER_PATH, join(dir, 'compose.yaml'), join(dir, 'compose.kube.yaml')]);
  assert.equal(readFileSync(join(dir, 'compose.yaml'), 'utf8'), readFileSync(deployComposePath, 'utf8'));
  assert.equal(readFileSync(join(dir, 'compose.kube.yaml'), 'utf8'), readFileSync(deployKubePath, 'utf8'));
});

test('project name slug generation matches default vs custom install directories', () => {
  const out = execFileSync(
    'bash',
    [
      '-c',
      'source "$1"; printf "%s\\n%s\\n" "$(compute_project_name "$HOME/llm-d-lens")" "$(compute_project_name "/tmp/My Custom_Dir")"',
      'test',
      INSTALLER_PATH,
    ],
    { encoding: 'utf8' },
  ).trim().split('\n');
  assert.equal(out[0], 'lens');
  assert.match(out[1], /^lens-my-custom-dir-[0-9a-f]{8}$/);
});

test('default silent install with mocked docker generates 0600 .env, 0755 lensctl, network overlay, and lifecycle commands work', t => {
  const root = makeTempDir(t);
  const installDir = join(root, 'lens-inst');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const env = {
    ...process.env,
    PATH: `${binDir}:${process.env.PATH}`,
    HOME: root,
    QUIET_LOGO: '1',
  };

  const installRes = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--mode', 'default',
      '--silent',
      '--install-dir', installDir,
      '--app-port', '4321',
      '--image', 'localhost:5000/llm-d-lens:test',
      '--pull', 'never',
      '--docker-network', 'kind',
      '--public-host', '192.0.2.10',
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(installRes.status, 0, `Installer failed:\n${installRes.stdout}\n${installRes.stderr}`);

  const envPath = join(installDir, '.env');
  const ctlPath = join(installDir, 'lensctl');
  const metaPath = join(installDir, '.lens-install.json');
  const netOverlayPath = join(installDir, 'compose.network.yaml');

  assert.equal(statSync(envPath).mode & 0o777, 0o600, '.env must have mode 0600');
  assert.equal((statSync(ctlPath).mode & 0o111) !== 0, true, 'lensctl must be executable');
  execFileSync('bash', ['-n', ctlPath]);
  assertBash32Portable(ctlPath);

  const envContent = readFileSync(envPath, 'utf8');
  assert.match(envContent, /^COMPOSE_PROFILES=default,bundled-db$/m);
  assert.match(envContent, /^APP_PORT=4321$/m);
  assert.match(envContent, /^LENS_IMAGE=localhost:5000\/llm-d-lens:test$/m);
  assert.match(envContent, /^LENS_PULL_POLICY=never$/m);
  assert.match(envContent, /^LENS_PUBLIC_HOST=192\.0\.2\.10$/m);
  assert.match(envContent, /^LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=1$/m);
  const pwMatch = envContent.match(/^LENS_DB_PASSWORD=([0-9a-f]{48})$/m);
  assert.ok(pwMatch, 'LENS_DB_PASSWORD must be a 48-char hex string');
  assert.match(envContent, /^DB_NAME=lens$/m);
  assert.match(envContent, /^DB_USER=lens$/m);
  assert.match(envContent, new RegExp(`^DB_EMBEDDED_PASSWORD=${pwMatch[1]}$`, 'm'));
  assert.equal(installRes.stdout.includes(pwMatch[1]), false, 'DB password must not be echoed to stdout');

  const meta = JSON.parse(readFileSync(metaPath, 'utf8'));
  assert.equal(meta.mode, 'default');
  assert.equal(meta.dbMode, 'embedded');
  assert.equal(meta.enableHttps, true);

  const netOverlay = readFileSync(netOverlayPath, 'utf8');
  assert.match(netOverlay, /name: "kind"/);
  assert.match(netOverlay, /external: true/);

  const dockerCalls = readFileSync(dockerLog, 'utf8');
  assert.match(dockerCalls, /run --rm -T --no-deps .*-v .*_lens_certs:\/tmp\/lens-certs-rw:rw .*generate-self-signed-cert\.sh .* \/tmp\/lens-certs-rw/);
  assert.equal(dockerCalls.includes('/etc/lens/certs:rw'), false, 'must not mount lens_certs onto /etc/lens/certs:rw');
  assert.match(dockerCalls, /compose .* -f .*compose\.network\.yaml up -d/);
  assert.match(installRes.stderr, /LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=1/);

  // Exercise lensctl subcommands against mock docker.
  const creds = execFileSync('bash', [ctlPath, 'admin-credentials'], { encoding: 'utf8', env });
  assert.match(creds, /username: admin/);

  const status = execFileSync('bash', [ctlPath, 'status'], { encoding: 'utf8', env });
  assert.match(status, /Mode:\s+default/);

  execFileSync('bash', [ctlPath, 'upgrade', '--tag', 'v0.9.0'], { encoding: 'utf8', env });
  const updatedEnv = readFileSync(envPath, 'utf8');
  assert.match(updatedEnv, /^LENS_IMAGE_TAG=v0\.9\.0$/m);
  assert.match(updatedEnv, /^LENS_IMAGE=ghcr\.io\/llm-d-incubation\/llm-d-lens:v0\.9\.0$/m);
  const upgradedMeta = JSON.parse(readFileSync(metaPath, 'utf8'));
  assert.equal(upgradedMeta.image, 'ghcr.io/llm-d-incubation/llm-d-lens:v0.9.0');
  assert.match(upgradedMeta.updatedAt, /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/);

  // Verify compose.override.yaml is picked up when present.
  writeFileSync(join(installDir, 'compose.override.yaml'), 'services:\n  app:\n    environment:\n      EXTRA: "1"\n');
  execFileSync('bash', [ctlPath, 'status'], { encoding: 'utf8', env });
  assert.match(readFileSync(dockerLog, 'utf8'), /compose\.override\.yaml/);

  execFileSync('bash', [ctlPath, 'uninstall', '--purge', '--purge-db', '-y'], { encoding: 'utf8', env });
  assert.equal(existsSync(installDir), false, 'purge uninstall must remove installDir');
});

test('purge uninstall keeping the bundled DB preserves its password and master key, and reinstall reuses or refuses safely', t => {
  const root = makeTempDir(t);
  const installDir = join(root, 'lens-reinstall');
  const dockerLog = join(root, 'docker.log');
  const volumesFile = join(root, 'existing-volumes.txt');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
  delete env.DB_EMBEDDED_PASSWORD;
  const installArgs = [INSTALLER_PATH, '--silent', '--no-start', '--no-https', '--install-dir', installDir, '--pull', 'never'];

  const first = spawnSync('bash', installArgs, { encoding: 'utf8', env });
  assert.equal(first.status, 0, `${first.stdout}\n${first.stderr}`);
  const firstEnv = readFileSync(join(installDir, '.env'), 'utf8');
  const password = firstEnv.match(/^DB_EMBEDDED_PASSWORD=([0-9a-f]{48})$/m)[1];
  const project = firstEnv.match(/^COMPOSE_PROJECT_NAME=(.+)$/m)[1];
  const pgVol = `${project}_lens_pgdata`;
  const dataVol = `${project}_lens_data`;
  writeFileSync(volumesFile, `${pgVol}\n${dataVol}\n${project}_lens_certs\n`);

  // Non-interactive --purge keeps the DB (no --purge-db), so lens_data and the password stay too.
  writeFileSync(dockerLog, '');
  execFileSync('bash', [join(installDir, 'lensctl'), 'uninstall', '--purge', '-y'], { encoding: 'utf8', env });
  const credsPath = join(installDir, '.lens-db-credentials.env');
  assert.deepEqual(execFileSync('ls', ['-A', installDir], { encoding: 'utf8' }).trim().split('\n'), ['.lens-db-credentials.env']);
  assert.equal(statSync(credsPath).mode & 0o777, 0o600);
  assert.match(readFileSync(credsPath, 'utf8'), new RegExp(`^DB_EMBEDDED_PASSWORD=${password}$`, 'm'));
  assert.deepEqual(readFileSync(volumesFile, 'utf8').trim().split('\n').sort(), [dataVol, pgVol].sort());

  // Reinstall into the same directory reuses the kept password without the auto-generated banner.
  const again = spawnSync('bash', installArgs, { encoding: 'utf8', env });
  assert.equal(again.status, 0, `${again.stdout}\n${again.stderr}`);
  assert.match(readFileSync(join(installDir, '.env'), 'utf8'), new RegExp(`^DB_EMBEDDED_PASSWORD=${password}$`, 'm'));
  assert.equal(existsSync(credsPath), false, 'kept credentials file must be removed once .env is written');
  assert.match(again.stdout, /Reused the embedded database password/);
  assert.equal(again.stdout.includes('Generated a random'), false);
  assert.equal(`${again.stdout}${again.stderr}`.includes(password), false, 'password must never be printed');

  // Purge with --purge-db removes everything, including lens_data.
  execFileSync('bash', [join(installDir, 'lensctl'), 'uninstall', '--purge', '--purge-db', '-y'], { encoding: 'utf8', env });
  assert.equal(existsSync(installDir), false);
  assert.equal(readFileSync(volumesFile, 'utf8').trim(), '');

  // A stale DB volume with an unknown password stops a silent install before anything is written or pulled.
  writeFileSync(volumesFile, `${pgVol}\n`);
  writeFileSync(dockerLog, '');
  const refused = spawnSync('bash', installArgs, { encoding: 'utf8', env });
  assert.notEqual(refused.status, 0);
  assert.match(refused.stderr, /original password \(DB_EMBEDDED_PASSWORD=\.\.\. or --db-embedded-password/);
  assert.match(refused.stderr, new RegExp(`docker volume rm -- ${pgVol}`));
  assert.match(refused.stderr, /master key/);
  assert.equal(existsSync(installDir), false);
  assert.equal(/compose .*(pull|up|run)/.test(readFileSync(dockerLog, 'utf8')), false);

  // Supplying the original password explicitly proceeds and uses it.
  const supplied = spawnSync('bash', installArgs, {
    encoding: 'utf8',
    env: { ...env, DB_EMBEDDED_PASSWORD: 'original-secret' },
  });
  assert.equal(supplied.status, 0, `${supplied.stdout}\n${supplied.stderr}`);
  assert.match(readFileSync(join(installDir, '.env'), 'utf8'), /^DB_EMBEDDED_PASSWORD=original-secret$/m);
  assert.equal(supplied.stdout.includes('Generated a random'), false);

  // Kept passwords with quotes, backslashes, dollars, and spaces roundtrip through env_format_value/read_env_value.
  const tricky = 'a b\\c$1"q\'#';
  const roundtrip = execFileSync(
    'bash',
    ['-c', 'source "$1"; f="$2/creds.env"; printf "DB_EMBEDDED_PASSWORD=%s\\n" "$(env_format_value "$3")" > "$f"; read_env_value "$f" DB_EMBEDDED_PASSWORD', 'test', INSTALLER_PATH, root, tricky],
    { encoding: 'utf8' },
  );
  assert.equal(roundtrip, tricky);
});

test('kubeconfig rewrite-localhost transforms loopback servers and adds tls-server-name without insecure-skip-tls-verify', t => {
  const root = makeTempDir(t);
  const installDir = join(root, 'lens-kube');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const kubeFile = join(root, 'kubeconfig.yaml');
  writeFileSync(
    kubeFile,
    `apiVersion: v1
kind: Config
clusters:
- cluster:
    certificate-authority-data: LS0t
    server: https://127.0.0.1:6443
  name: kind-local
- cluster:
    certificate-authority-data: LS0t
    server: https://localhost:7443
  name: minikube-local
- cluster:
    certificate-authority-data: LS0t
    server: https://10.20.30.40:6443
  name: remote-cluster
contexts: []
users: []
`,
  );

  // Stub kubectl so kubeconfig_flatten_raw works deterministically even without host kubectl.
  writeFileSync(join(binDir, 'kubectl'), `#!/usr/bin/env bash\ncat "$KUBECONFIG"\n`);
  chmodSync(join(binDir, 'kubectl'), 0o755);

  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
  const installRes = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--silent',
      '--no-start',
      '--no-https',
      '--install-dir', installDir,
      '--pull', 'never',
      '--mount-kube',
      '--kubeconfig', kubeFile,
      '--kube-rewrite-localhost',
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(installRes.status, 0, `${installRes.stdout}\n${installRes.stderr}`);

  const stagedInput = readFileSync(join(root, 'last-docker-run-stdin.txt'), 'utf8');
  assert.match(stagedInput, /server: https:\/\/host\.docker\.internal:6443/);
  assert.match(stagedInput, /server: https:\/\/host\.docker\.internal:7443/);
  assert.match(stagedInput, /server: https:\/\/10\.20\.30\.40:6443/);
  assert.equal((stagedInput.match(/tls-server-name: localhost/g) || []).length, 2);
  assert.equal(/insecure-skip-tls-verify/.test(stagedInput), false);

  const exported = execFileSync(
    'bash',
    [join(installDir, 'lensctl'), 'kubeconfig', 'export', '--rewrite-localhost'],
    { encoding: 'utf8', env },
  );
  assert.equal(exported, stagedInput);
});

test('hack/run-backend.sh supports BACKEND_RELOAD=1 and BACKEND_RELOAD_DIRS', t => {
  const root = makeTempDir(t);
  mkdirSync(join(root, 'hack'), { recursive: true });
  mkdirSync(join(root, 'bin'), { recursive: true });
  copyFileSync(RUN_BACKEND_PATH, join(root, 'hack/run-backend.sh'));
  copyFileSync(resolve('hack/storage-env.sh'), join(root, 'hack/storage-env.sh'));

  writeFileSync(
    join(root, 'bin/python'),
    `#!/usr/bin/env bash
if [[ "$1" == -c ]]; then exit 0; fi
if [[ "$2" == llm_d_lens.db.bootstrap_cli ]]; then exit 0; fi
printf '%s\n' "$@"
`,
  );
  chmodSync(join(root, 'bin/python'), 0o755);

  const reloadRes = spawnSync('bash', [join(root, 'hack/run-backend.sh')], {
    encoding: 'utf8',
    env: {
      ...process.env,
      PYTHON_BIN: join(root, 'bin/python'),
      BACKEND_RELOAD: '1',
      BACKEND_RELOAD_DIRS: '/app/apps/backend/src, /app/apps/lens/lens',
    },
  });
  assert.equal(reloadRes.status, 0, reloadRes.stderr);
  const args = reloadRes.stdout.trim().split('\n');
  assert.equal(args.includes('--reload'), true);
  assert.deepEqual(
    args.reduce((acc, cur, idx) => (cur === '--reload-dir' ? [...acc, args[idx + 1]] : acc), []),
    ['/app/apps/backend/src', '/app/apps/lens/lens'],
  );

  const defaultRes = spawnSync('bash', [join(root, 'hack/run-backend.sh')], {
    encoding: 'utf8',
    env: { ...process.env, PYTHON_BIN: join(root, 'bin/python'), BACKEND_RELOAD: '' },
  });
  assert.equal(defaultRes.status, 0, defaultRes.stderr);
  assert.equal(defaultRes.stdout.includes('--reload'), false);
});

test('hack/generate-self-signed-cert.sh supports TLS_EXTRA_SANS and portable IP fallback', t => {
  const hasOpenssl = spawnSync('which', ['openssl'], { encoding: 'utf8' }).status === 0;
  if (!hasOpenssl) {
    t.skip('openssl not installed on host');
    return;
  }
  const root = makeTempDir(t);
  const certDir = join(root, 'certs');
  const out = execFileSync('bash', [CERT_SCRIPT_PATH, '192.0.2.55', certDir], {
    encoding: 'utf8',
    env: { ...process.env, TLS_EXTRA_SANS: 'DNS:backend' },
  });
  assert.match(out, /TLS_CERT_FILE=.*\/prism\.crt/);
  const certText = execFileSync('openssl', ['x509', '-in', join(certDir, 'prism.crt'), '-noout', '-text'], {
    encoding: 'utf8',
  });
  assert.match(certText, /IP Address:192\.0\.2\.55/);
  assert.match(certText, /DNS:backend/);
  assert.match(certText, /DNS:localhost/);

  // IPv6 literal formatting
  const ipv6Dir = join(root, 'certs-v6');
  execFileSync('bash', [CERT_SCRIPT_PATH, 'fe80::1', ipv6Dir], { encoding: 'utf8' });
  const v6Text = execFileSync('openssl', ['x509', '-in', join(ipv6Dir, 'prism.crt'), '-noout', '-text'], {
    encoding: 'utf8',
  });
  assert.match(v6Text, /IP Address:FE80:0:0:0:0:0:0:1/i);

  // Reject unsafe HOST and TLS_EXTRA_SANS injections
  for (const badHost of ['/CN=evil', 'a,DNS:evil', '-dash', 'bad host']) {
    const res = spawnSync('bash', [CERT_SCRIPT_PATH, badHost, join(root, 'bad-host')], { encoding: 'utf8' });
    assert.notEqual(res.status, 0, `Expected cert script to reject HOST=${badHost}`);
  }
  for (const badSan of ['URI:http://evil', 'DNS:-bad', 'DNS:a/b', 'DNS:a=b']) {
    const res = spawnSync('bash', [CERT_SCRIPT_PATH, '192.0.2.55', join(root, 'bad-san')], {
      encoding: 'utf8',
      env: { ...process.env, TLS_EXTRA_SANS: badSan },
    });
    assert.notEqual(res.status, 0, `Expected cert script to reject TLS_EXTRA_SANS=${badSan}`);
  }
});

test('security validation rejects argument, git scheme, network, and .env newline injections', t => {
  const dir = makeTempDir(t);
  const badArgs = [
    [['--mode', 'dev', '--repo', 'ext::evil-helper'], /Unsupported git remote helper scheme/],
    [['--mode', 'dev', '--repo=--upload-pack=evil'], /must not start with '-'/],
    [['--mode', 'dev', '--ref=--help'], /must not start with '-'/],
    [['--image=--help'], /must not start with '-'/],
    [['--docker-network=--help'], /Invalid --docker-network/],
    [['--docker-network', 'bad net'], /Invalid --docker-network/],
    [['--db-user=-evil'], /must not start with '-'/],
    [['--db-name=evil\nname'], /newline/],
    [['--db-password=pw\nLENS_KUBECONFIG_EGRESS_ALLOWLIST=127.0.0.1'], /newline/],
    [['--tls-host', 'evil/CN=x'], /must not contain/],
  ];
  for (const [args, pattern] of badArgs) {
    const res = spawnSync('bash', [INSTALLER_PATH, ...args], {
      encoding: 'utf8',
      env: { ...process.env, HOME: dir, QUIET_LOGO: '1' },
    });
    assert.notEqual(res.status, 0, `Expected failure for ${args.join(' ')}`);
    assert.match(res.stderr, pattern, `Unexpected stderr for ${args.join(' ')}: ${res.stderr}`);
  }
});

test('backslash, dollar, and quote values in .env roundtrip cleanly through lensctl', t => {
  const root = makeTempDir(t);
  const installDir = join(root, 'lens-env-rt');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const trickyPw = 'dom\\user$1"q';
  const env = {
    ...process.env,
    PATH: `${binDir}:${process.env.PATH}`,
    HOME: root,
    QUIET_LOGO: '1',
  };

  const installRes = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--silent',
      '--no-start',
      '--no-https',
      '--install-dir', installDir,
      '--pull', 'never',
      '--db-mode', 'external',
      '--db-host', 'db.example.internal',
      '--db-port', '5432',
      '--db-name', 'lens',
      '--db-user', 'lens',
      '--db-password', trickyPw,
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(installRes.status, 0, `${installRes.stdout}\n${installRes.stderr}`);

  const loaded = execFileSync(
    'bash',
    [
      '-c',
      'ROOT_DIR="$1"; ENV_FILE="$ROOT_DIR/.env"; source <(sed -n "/^unescape_dq_value()/,/^load_env_file$/p" "$ROOT_DIR/lensctl" | sed "$d"); has_newline_or_cr() { return 1; }; fail() { echo "$*" >&2; }; load_env_file; printf "%s" "$LENS_DB_PASSWORD"',
      'test',
      installDir,
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(loaded, trickyPw);
});

test('--tls-ca-file stages ca.crt and honors LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=0 override', t => {
  const root = makeTempDir(t);
  const installDir = join(root, 'lens-ca');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const caFile = join(root, 'ca.crt');
  writeFileSync(caFile, '-----BEGIN CERTIFICATE-----\nMOCK\n-----END CERTIFICATE-----\n');

  const env = {
    ...process.env,
    PATH: `${binDir}:${process.env.PATH}`,
    HOME: root,
    QUIET_LOGO: '1',
    LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE: '0',
  };
  const res = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--silent',
      '--no-start',
      '--install-dir', installDir,
      '--pull', 'never',
      '--tls-ca-file', caFile,
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(res.status, 0, `${res.stdout}\n${res.stderr}`);
  const envContent = readFileSync(join(installDir, '.env'), 'utf8');
  assert.match(envContent, /^TLS_CA_FILE=\/etc\/lens\/certs\/ca\.crt$/m);
  assert.match(envContent, /^LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE=0$/m);
  const dockerCalls = readFileSync(dockerLog, 'utf8');
  assert.equal(dockerCalls.includes('/tmp/lens-certs-rw/ca.crt'), true);
  assert.equal(dockerCalls.includes('/etc/lens/certs:rw'), false);
});

test('repeated lensctl kubeconfig sync and export work after initial install without --mount-kube', t => {
  const root = makeTempDir(t);
  const installDir = join(root, 'lens-k8s-repeat');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const kube1 = join(root, 'k1.yaml');
  const kube2 = join(root, 'k2.yaml');
  writeFileSync(kube1, 'apiVersion: v1\nclusters:\n- cluster:\n    server: https://127.0.0.1:6443\n  name: c1\n');
  writeFileSync(kube2, 'apiVersion: v1\nclusters:\n- cluster:\n    server: https://127.0.0.1:7443\n  name: c2\n');
  writeFileSync(join(binDir, 'kubectl'), '#!/usr/bin/env bash\ncat "$KUBECONFIG"\n');
  chmodSync(join(binDir, 'kubectl'), 0o755);

  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
  execFileSync(
    'bash',
    [INSTALLER_PATH, '--silent', '--no-start', '--no-https', '--install-dir', installDir, '--pull', 'never'],
    { env },
  );

  const ctl = join(installDir, 'lensctl');
  execFileSync('bash', [ctl, 'kubeconfig', 'sync', '--kubeconfig', kube1, '--rewrite-localhost'], { env });
  const envAfterSync1 = readFileSync(join(installDir, '.env'), 'utf8');
  assert.match(envAfterSync1, new RegExp(`^HOST_KUBECONFIG=${kube1.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}$`, 'm'));
  assert.match(envAfterSync1, /^KUBECONFIG=\/var\/lib\/lens\/kube\/config$/m);

  // Second sync & export with no --kubeconfig flag must use persisted HOST_KUBECONFIG, not container path.
  execFileSync('bash', [ctl, 'kubeconfig', 'sync'], { env });
  const exported1 = execFileSync('bash', [ctl, 'kubeconfig', 'export', '--rewrite-localhost'], { encoding: 'utf8', env });
  assert.match(exported1, /host\.docker\.internal:6443/);

  // Caller KUBECONFIG overrides persisted HOST_KUBECONFIG cleanly.
  const exported2 = execFileSync('bash', [ctl, 'kubeconfig', 'export', '--rewrite-localhost'], {
    encoding: 'utf8',
    env: { ...env, KUBECONFIG: kube2 },
  });
  assert.match(exported2, /host\.docker\.internal:7443/);
});

test('dev mode status drift check and uninstall --purge safety guards protect dirty repos and unmanaged source-dir', t => {
  const root = makeTempDir(t);
  const srcDir = join(root, 'repo');
  const installDir = join(root, 'lens-dev');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });

  // Create minimal Lens repo checkout
  mkdirSync(join(srcDir, 'apps/backend'), { recursive: true });
  mkdirSync(join(srcDir, 'apps/lens'), { recursive: true });
  mkdirSync(join(srcDir, 'deploy'), { recursive: true });
  writeFileSync(join(srcDir, 'package.json'), '{}\n');
  writeFileSync(join(srcDir, 'apps/backend/pyproject.toml'), '[project]\nname="b"\n');
  writeFileSync(join(srcDir, 'apps/lens/pyproject.toml'), '[project]\nname="l"\n');
  writeFileSync(join(srcDir, 'deploy/compose.yaml'), 'services: {}\n');
  writeFileSync(join(srcDir, 'deploy/compose.dev.yaml'), 'services: {}\n');

  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
  const res = spawnSync(
    'bash',
    [INSTALLER_PATH, '--mode', 'dev', '--silent', '--no-start', '--no-https', '--source-dir', srcDir, '--install-dir', installDir],
    { encoding: 'utf8', env },
  );
  assert.equal(res.status, 0, `${res.stdout}\n${res.stderr}`);

  const ctl = join(installDir, 'lensctl');
  // 1. Refuse purge if .lens-install.json is missing, without calling docker compose down
  const metaPath = join(installDir, '.lens-install.json');
  const metaBackup = readFileSync(metaPath, 'utf8');
  rmSync(metaPath);
  const logBefore = readFileSync(dockerLog, 'utf8');
  const missingMetaRes = spawnSync('bash', [ctl, 'uninstall', '--purge', '-y'], { encoding: 'utf8', env });
  assert.notEqual(missingMetaRes.status, 0);
  assert.match(missingMetaRes.stderr, /missing .*\.lens-install\.json/);
  assert.equal(readFileSync(dockerLog, 'utf8'), logBefore, 'must not stop containers or delete volumes when purge check fails');

  // 2. Refuse purge if unmanaged source-dir is inside installDir
  writeFileSync(metaPath, metaBackup.replace(srcDir, join(installDir, 'nested-src')));
  // Also update .env LENS_SOURCE_DIR to nested-src
  const envPath = join(installDir, '.env');
  const envOrig = readFileSync(envPath, 'utf8');
  writeFileSync(envPath, envOrig.replace(`LENS_SOURCE_DIR=${srcDir}`, `LENS_SOURCE_DIR=${join(installDir, 'nested-src')}`));
  const nestedRes = spawnSync('bash', [ctl, 'uninstall', '--purge', '-y'], { encoding: 'utf8', env });
  assert.notEqual(nestedRes.status, 0);
  assert.match(nestedRes.stderr, /unmanaged --source-dir/);

  // 3. Restore and verify managed dirty git tree guard
  writeFileSync(envPath, envOrig);
  writeFileSync(metaPath, metaBackup.replace('"sourceManaged": false', '"sourceManaged": true'));
  mkdirSync(join(installDir, 'src'), { recursive: true });
  execFileSync('git', ['-C', join(installDir, 'src'), 'init', '-q']);
  writeFileSync(join(installDir, 'src/dirty.txt'), 'uncommitted\n');
  const dirtyRes = spawnSync('bash', [ctl, 'uninstall', '--purge', '-y'], { encoding: 'utf8', env });
  assert.notEqual(dirtyRes.status, 0);
  assert.match(dirtyRes.stderr, /uncommitted git changes/);

  // 4. --force overrides dirty guard, and unmanaged srcDir remains untouched
  writeFileSync(metaPath, metaBackup);
  execFileSync('bash', [ctl, 'uninstall', '--purge', '--force', '-y'], { env });
  // The bundled DB is kept without --purge-db, so only its saved credentials remain.
  assert.deepEqual(execFileSync('ls', ['-A', installDir], { encoding: 'utf8' }).trim().split('\n'), ['.lens-db-credentials.env']);
  assert.equal(existsSync(srcDir), true, 'unmanaged source-dir must never be deleted');
});

test('TLS volume staging and lensctl ensure_tls_certs never mount lens_certs at /etc/lens/certs:rw', t => {
  const installerText = readFileSync(INSTALLER_PATH, 'utf8');
  assert.equal(
    installerText.includes('/etc/lens/certs:rw'),
    false,
    'LensInstaller-Docker.sh must not mount lens_certs at /etc/lens/certs:rw',
  );
  assert.match(extractEmbeddedHeredoc(installerText, 'compose.yaml'), /lens_certs:\/etc\/lens\/certs:ro/);

  const root = makeTempDir(t);
  const ctlDir = join(root, 'ctl-check');
  mkdirSync(ctlDir);
  execFileSync('bash', ['-c', 'source "$1"; write_lensctl "$2"', 'test', INSTALLER_PATH, join(ctlDir, 'lensctl')]);
  const ctlText = readFileSync(join(ctlDir, 'lensctl'), 'utf8');
  assert.equal(
    ctlText.includes('/etc/lens/certs:rw'),
    false,
    'generated lensctl must not mount lens_certs at /etc/lens/certs:rw',
  );

  // Exercise BYO cert/key/CA staging in setup_tls_volume() and missing-cert regen in ensure_tls_certs().
  const installDir = join(root, 'lens-byo');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog, certsExist: false });
  const certFile = join(root, 'prism.crt');
  const keyFile = join(root, 'prism.key');
  const caFile = join(root, 'ca.crt');
  writeFileSync(certFile, '-----BEGIN CERTIFICATE-----\nCERT\n-----END CERTIFICATE-----\n');
  writeFileSync(keyFile, '-----BEGIN PRIVATE KEY-----\nKEY\n-----END PRIVATE KEY-----\n');
  writeFileSync(caFile, '-----BEGIN CERTIFICATE-----\nCA\n-----END CERTIFICATE-----\n');

  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
  const res = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--silent',
      '--no-start',
      '--install-dir', installDir,
      '--pull', 'never',
      '--tls-cert', certFile,
      '--tls-key', keyFile,
      '--tls-ca-file', caFile,
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(res.status, 0, `${res.stdout}\n${res.stderr}`);

  const installCalls = readFileSync(dockerLog, 'utf8');
  assert.equal(installCalls.includes('/etc/lens/certs:rw'), false);
  assert.match(installCalls, /_lens_certs:\/tmp\/lens-certs-rw:rw .*\/tmp\/lens-certs-rw\/prism\.crt/);
  assert.match(installCalls, /_lens_certs:\/tmp\/lens-certs-rw:rw .*umask 077 && mkdir -p \/tmp\/lens-certs-rw && cat > \/tmp\/lens-certs-rw\/prism\.key && chmod 600 \/tmp\/lens-certs-rw\/prism\.key/);
  assert.match(installCalls, /_lens_certs:\/tmp\/lens-certs-rw:rw .*\/tmp\/lens-certs-rw\/ca\.crt/);

  // Clear log and invoke `lensctl start` with certsExist=false to exercise ensure_tls_certs().
  writeFileSync(dockerLog, '');
  execFileSync('bash', [join(installDir, 'lensctl'), 'start'], { env });
  const startCalls = readFileSync(dockerLog, 'utf8');
  assert.equal(startCalls.includes('/etc/lens/certs:rw'), false);
  assert.match(startCalls, /run --rm -T --no-deps .*-v .*_lens_certs:\/tmp\/lens-certs-rw:rw .*generate-self-signed-cert\.sh .* \/tmp\/lens-certs-rw/);
});

test('lensctl status exits 0 in default mode when docker inspect returns empty RepoDigests', t => {
  const root = makeTempDir(t);
  const installDir = join(root, 'lens-local-img');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog, repoDigest: '' });
  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };

  const installRes = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--mode', 'default',
      '--silent',
      '--no-start',
      '--no-https',
      '--install-dir', installDir,
      '--image', 'llm-d-lens:local-only',
      '--pull', 'never',
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(installRes.status, 0, `${installRes.stdout}\n${installRes.stderr}`);

  const statusRes = spawnSync('bash', [join(installDir, 'lensctl'), 'status'], { encoding: 'utf8', env });
  assert.equal(statusRes.status, 0, `lensctl status failed:\n${statusRes.stdout}\n${statusRes.stderr}`);
  assert.match(statusRes.stdout, /Mode:\s+default/);
  assert.match(statusRes.stdout, /Image:\s+llm-d-lens:local-only/);
  assert.equal(statusRes.stdout.includes('Digest:'), false);
});

test('expand_tilde and lensctl abs_path handle ~, ~/, subpaths, spaces, and ~user cleanly', t => {
  const root = makeTempDir(t);
  const ctlPath = join(root, 'lensctl');
  execFileSync('bash', ['-c', 'source "$1"; write_lensctl "$2"', 'test', INSTALLER_PATH, ctlPath]);

  const fakeHome = join(root, 'home dir');
  mkdirSync(fakeHome);

  const expandOut = execFileSync(
    'bash',
    [
      '-c',
      'source "$1"; for p in "~" "~/" "~/a/b" "~/my dir/sub file" "~user/a" "/abs/path"; do printf "%s\\n" "$(expand_tilde "$p")"; done',
      'test',
      INSTALLER_PATH,
    ],
    { encoding: 'utf8', env: { ...process.env, HOME: fakeHome } },
  ).trimEnd().split('\n');

  assert.deepEqual(expandOut, [
    fakeHome,
    `${fakeHome}/`,
    `${fakeHome}/a/b`,
    `${fakeHome}/my dir/sub file`,
    '~user/a',
    '/abs/path',
  ]);

  // Also verify lensctl's embedded abs_path expands ~/ subpaths and spaces properly.
  const absOut = execFileSync(
    'bash',
    [
      '-c',
      'source <(sed -n "/^abs_path()/,/^}/p" "$1"); for p in "~" "~/" "~/a/b" "~/my dir/sub file" "~user/a"; do printf "%s\\n" "$(abs_path "$p")"; done',
      'test',
      ctlPath,
    ],
    { encoding: 'utf8', cwd: root, env: { ...process.env, HOME: fakeHome } },
  ).trimEnd().split('\n');

  assert.deepEqual(absOut, [
    fakeHome,
    fakeHome,
    `${fakeHome}/a/b`,
    `${fakeHome}/my dir/sub file`,
    join(root, '~user/a'),
  ]);
});

test('build-time proxy and mirror forwarding works cleanly without secret leakage', t => {
  const root = makeTempDir(t);
  const srcDir = join(root, 'repo');
  const installDir = join(root, 'lens-proxy-dev');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });

  mkdirSync(join(srcDir, 'apps/backend'), { recursive: true });
  mkdirSync(join(srcDir, 'apps/lens'), { recursive: true });
  mkdirSync(join(srcDir, 'deploy'), { recursive: true });
  writeFileSync(join(srcDir, 'package.json'), '{}\n');
  writeFileSync(join(srcDir, 'apps/backend/pyproject.toml'), '[project]\nname="b"\n');
  writeFileSync(join(srcDir, 'apps/lens/pyproject.toml'), '[project]\nname="l"\n');
  copyFileSync(resolve('deploy/compose.yaml'), join(srcDir, 'deploy/compose.yaml'));
  copyFileSync(resolve('deploy/compose.dev.yaml'), join(srcDir, 'deploy/compose.dev.yaml'));

  const secretProxy = 'http://proxyuser:supersecretpass@proxy.example.internal:8080';
  const env = {
    ...process.env,
    PATH: `${binDir}:${process.env.PATH}`,
    HOME: root,
    QUIET_LOGO: '1',
    HTTP_PROXY: secretProxy,
    HTTPS_PROXY: secretProxy,
    NO_PROXY: 'localhost,127.0.0.1',
    http_proxy: secretProxy,
    https_proxy: secretProxy,
    no_proxy: 'localhost,127.0.0.1',
    PIP_INDEX_URL: 'https://pipuser:pipsecret@pypi.example.internal/simple',
    NVIDIA_PIP_INDEX_URL: 'https://nvuser:nvsecret@nvidia.example.internal/simple',
    NPM_CONFIG_REGISTRY: 'https://npmuser:npmsecret@npm.example.internal/',
  };

  const installRes = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--mode', 'dev',
      '--silent',
      '--no-start',
      '--no-https',
      '--source-dir', srcDir,
      '--install-dir', installDir,
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(installRes.status, 0, `${installRes.stdout}\n${installRes.stderr}`);

  const combinedLogs = `${installRes.stdout}\n${installRes.stderr}`;
  assert.equal(combinedLogs.includes('supersecretpass'), false, 'installer logs must never print proxy password');
  assert.equal(combinedLogs.includes('pipsecret'), false, 'installer logs must never print pip mirror password');
  assert.equal(combinedLogs.includes('nvsecret'), false, 'installer logs must never print NVIDIA mirror password');
  assert.equal(combinedLogs.includes('npmsecret'), false, 'installer logs must never print npm registry password');

  const envPath = join(installDir, '.env');
  assert.equal(statSync(envPath).mode & 0o777, 0o600, '.env must have mode 0600');
  const envContent = readFileSync(envPath, 'utf8');
  assert.match(envContent, /^HTTP_PROXY=/m);
  assert.match(envContent, /^http_proxy=/m);
  assert.equal(envContent.includes('PIP_INDEX_URL='), false, 'build-time mirror URLs must not be persisted into .env');
  assert.equal(envContent.includes('NVIDIA_PIP_INDEX_URL='), false);
  assert.equal(envContent.includes('NPM_CONFIG_REGISTRY='), false);

  // Control characters / newlines in proxy variables must be rejected.
  const badProxyRes = spawnSync(
    'bash',
    [INSTALLER_PATH, '--silent', '--no-start', '--install-dir', join(root, 'bad-proxy'), '--pull', 'never'],
    { encoding: 'utf8', env: { ...env, HTTP_PROXY: 'http://bad\nINJECTED=1' } },
  );
  assert.notEqual(badProxyRes.status, 0);
  assert.match(badProxyRes.stderr, /HTTP_PROXY.*newline/);

  // lensctl rebuild preserves explicit caller proxy overrides over .env values and keeps .env fallbacks.
  const ctlPath = join(installDir, 'lensctl');
  const overrideProxy = 'http://override:9090';
  writeFileSync(
    join(binDir, 'docker'),
    `#!/usr/bin/env bash
if [[ "\${1:-}" == "compose" ]]; then
  printf 'ENV:%s|%s|%s\n' "\${HTTP_PROXY:-}" "\${https_proxy:-}" "\${PIP_INDEX_URL:-}" > "${join(root, 'rebuild-env.txt')}"
fi
# No volumes from earlier installs exist.
if [[ "\${1:-}" == "volume" && "\${2:-}" == "inspect" ]]; then
  exit 1
fi
exit 0
`,
  );
  chmodSync(join(binDir, 'docker'), 0o755);
  execFileSync('bash', [ctlPath, 'rebuild', 'backend'], {
    encoding: 'utf8',
    env: { ...env, HTTP_PROXY: overrideProxy, https_proxy: '' },
  });
  const rebuildEnv = readFileSync(join(root, 'rebuild-env.txt'), 'utf8').trim();
  assert.equal(rebuildEnv, `ENV:${overrideProxy}|${secretProxy}|https://pipuser:pipsecret@pypi.example.internal/simple`);

  // Non-proxied host (all 6 proxy vars unset) succeeds cleanly and writes no proxy lines to .env.
  const noProxyDir = join(root, 'lens-noproxy');
  const noProxyEnv = { ...env };
  for (const k of [
    'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY',
    'http_proxy', 'https_proxy', 'no_proxy',
    'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'NVIDIA_PIP_INDEX_URL', 'NPM_CONFIG_REGISTRY',
  ]) {
    delete noProxyEnv[k];
  }
  const noProxyRes = spawnSync(
    'bash',
    [INSTALLER_PATH, '--silent', '--no-start', '--no-https', '--install-dir', noProxyDir, '--pull', 'never'],
    { encoding: 'utf8', env: noProxyEnv },
  );
  assert.equal(noProxyRes.status, 0, `${noProxyRes.stdout}\n${noProxyRes.stderr}`);
  const noProxyEnvFile = readFileSync(join(noProxyDir, '.env'), 'utf8');
  assert.equal(/^(HTTP_PROXY|HTTPS_PROXY|NO_PROXY|http_proxy|https_proxy|no_proxy)=/m.test(noProxyEnvFile), false);

  // Dockerfile contract: no proxy ARG declarations (BuildKit predefined), no ENV proxy/mirror leaks, no set -x,
  // BuildKit secret mounts + credentialed build-arg guard, ephemeral npm cache, and env-based NVIDIA wheel download.
  const dockerfile = readFileSync(resolve('deploy/Dockerfile'), 'utf8');
  assert.equal(/^\s*ARG\s+(HTTP_PROXY|HTTPS_PROXY|NO_PROXY|http_proxy|https_proxy|no_proxy)\b/m.test(dockerfile), false);
  assert.equal(/^\s*ENV\s+[^\n]*(HTTP_PROXY|HTTPS_PROXY|NO_PROXY|http_proxy|https_proxy|no_proxy|PIP_INDEX_URL|PIP_EXTRA_INDEX_URL|NVIDIA_PIP_INDEX_URL|NPM_CONFIG_REGISTRY)\b/m.test(dockerfile), false);
  assert.equal(dockerfile.includes('set -eux'), false, 'deploy/Dockerfile must not enable set -x tracing that could leak URLs');
  assert.match(dockerfile, /--mount=type=secret,id=pip_index_url/);
  assert.match(dockerfile, /--mount=type=secret,id=nvidia_pip_index_url/);
  assert.match(dockerfile, /--mount=type=secret,id=npm_config_registry/);
  assert.match(dockerfile, /NPM_CONFIG_CACHE=/);
  assert.match(dockerfile, /unset PIP_EXTRA_INDEX_URL/);
  assert.match(dockerfile, /--only-binary=aisimulate/);
  assert.match(dockerfile, /tomllib/);

  // compose.dev.yaml contract: forwards both case proxy args and optional BuildKit secret mirrors without empty defaults.
  const composeDev = readFileSync(resolve('deploy/compose.dev.yaml'), 'utf8');
  for (const key of ['HTTP_PROXY:', 'HTTPS_PROXY:', 'NO_PROXY:', 'http_proxy:', 'https_proxy:', 'no_proxy:', 'pip_index_url', 'pip_extra_index_url', 'nvidia_pip_index_url', 'npm_config_registry']) {
    assert.equal(composeDev.includes(key), true, `deploy/compose.dev.yaml must forward ${key}`);
  }
});

test('lensctl start and admin-credentials report container-qualified initial_admin.txt paths in default and dev modes', t => {
  const root = makeTempDir(t);
  const defaultDir = join(root, 'lens-default');
  const dockerLog = join(root, 'docker.log');

  // 1. Default mode (service 'app') with resolved container name.
  const binDefaultNamed = createMockBin(join(root, 'bin-default-named'), {
    dockerLogPath: dockerLog,
    containerName: '/lens-default-app-1',
    initialAdminExists: true,
  });
  const envDefaultNamed = { ...process.env, PATH: `${binDefaultNamed}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
  const installDefault = spawnSync(
    'bash',
    [INSTALLER_PATH, '--mode', 'default', '--silent', '--no-start', '--no-https', '--install-dir', defaultDir, '--pull', 'never'],
    { encoding: 'utf8', env: envDefaultNamed },
  );
  assert.equal(installDefault.status, 0, `${installDefault.stdout}\n${installDefault.stderr}`);

  const startDefaultNamed = execFileSync('bash', [join(defaultDir, 'lensctl'), 'start'], { encoding: 'utf8', env: envDefaultNamed });
  assert.match(
    startDefaultNamed,
    /Initial administrator credentials are stored inside container lens-default-app-1 \(service 'app'\) at \/var\/lib\/lens\/credentials\/initial_admin\.txt \(mode 0600\)\./,
  );

  // Default mode with empty and invalid docker inspect fallback.
  for (const [label, badName] of [['empty', ''], ['invalid', 'bad/name@invalid']]) {
    const binFallback = createMockBin(join(root, `bin-default-${label}`), {
      dockerLogPath: dockerLog,
      containerName: badName,
      initialAdminExists: true,
    });
    const envFallback = { ...process.env, PATH: `${binFallback}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
    const startFallback = execFileSync('bash', [join(defaultDir, 'lensctl'), 'start'], { encoding: 'utf8', env: envFallback });
    assert.match(
      startFallback,
      /Initial administrator credentials are stored inside the 'app' container at \/var\/lib\/lens\/credentials\/initial_admin\.txt \(mode 0600\)\./,
    );
  }

  // admin-credentials when initial_admin.txt is absent: resolved name and empty fallback.
  const binAbsentNamed = createMockBin(join(root, 'bin-absent-named'), {
    dockerLogPath: dockerLog,
    containerName: '/lens-default-app-1',
    initialAdminExists: false,
  });
  const absentNamed = execFileSync(
    'bash',
    [join(defaultDir, 'lensctl'), 'admin-credentials'],
    { encoding: 'utf8', env: { ...process.env, PATH: `${binAbsentNamed}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' } },
  );
  assert.match(
    absentNamed,
    /Initial admin credentials file is not present inside container lens-default-app-1 \(service 'app'\) at \/var\/lib\/lens\/credentials\/initial_admin\.txt/,
  );

  const binAbsentEmpty = createMockBin(join(root, 'bin-absent-empty'), {
    dockerLogPath: dockerLog,
    containerName: '',
    initialAdminExists: false,
  });
  const absentEmpty = execFileSync(
    'bash',
    [join(defaultDir, 'lensctl'), 'admin-credentials'],
    { encoding: 'utf8', env: { ...process.env, PATH: `${binAbsentEmpty}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' } },
  );
  assert.match(
    absentEmpty,
    /Initial admin credentials file is not present inside the 'app' container at \/var\/lib\/lens\/credentials\/initial_admin\.txt/,
  );

  // 2. Dev mode (service 'backend') with resolved container name and empty/invalid fallback.
  const srcDir = join(root, 'repo');
  const devDir = join(root, 'lens-dev');
  mkdirSync(join(srcDir, 'apps/backend'), { recursive: true });
  mkdirSync(join(srcDir, 'apps/lens'), { recursive: true });
  mkdirSync(join(srcDir, 'deploy'), { recursive: true });
  writeFileSync(join(srcDir, 'package.json'), '{}\n');
  writeFileSync(join(srcDir, 'apps/backend/pyproject.toml'), '[project]\nname="b"\n');
  writeFileSync(join(srcDir, 'apps/lens/pyproject.toml'), '[project]\nname="l"\n');
  copyFileSync(resolve('deploy/compose.yaml'), join(srcDir, 'deploy/compose.yaml'));
  copyFileSync(resolve('deploy/compose.dev.yaml'), join(srcDir, 'deploy/compose.dev.yaml'));

  const binDevNamed = createMockBin(join(root, 'bin-dev-named'), {
    dockerLogPath: dockerLog,
    containerName: '/lens-dev-backend-1',
    initialAdminExists: true,
  });
  const envDevNamed = { ...process.env, PATH: `${binDevNamed}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
  const installDev = spawnSync(
    'bash',
    [INSTALLER_PATH, '--mode', 'dev', '--silent', '--no-start', '--no-https', '--source-dir', srcDir, '--install-dir', devDir],
    { encoding: 'utf8', env: envDevNamed },
  );
  assert.equal(installDev.status, 0, `${installDev.stdout}\n${installDev.stderr}`);

  const startDevNamed = execFileSync('bash', [join(devDir, 'lensctl'), 'start'], { encoding: 'utf8', env: envDevNamed });
  assert.match(
    startDevNamed,
    /Initial administrator credentials are stored inside container lens-dev-backend-1 \(service 'backend'\) at \/var\/lib\/lens\/credentials\/initial_admin\.txt \(mode 0600\)\./,
  );

  for (const [label, badName] of [['empty', ''], ['invalid', 'bad/name@invalid']]) {
    const binDevFallback = createMockBin(join(root, `bin-dev-${label}`), {
      dockerLogPath: dockerLog,
      containerName: badName,
      initialAdminExists: true,
    });
    const envDevFallback = { ...process.env, PATH: `${binDevFallback}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };
    const startDevFallback = execFileSync('bash', [join(devDir, 'lensctl'), 'start'], { encoding: 'utf8', env: envDevFallback });
    assert.match(
      startDevFallback,
      /Initial administrator credentials are stored inside the 'backend' container at \/var\/lib\/lens\/credentials\/initial_admin\.txt \(mode 0600\)\./,
    );
  }
});

test('kubeconfig staging and direct mount messages clarify container-internal paths', t => {
  const root = makeTempDir(t);
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const kubeFile = join(root, 'kubeconfig');
  writeFileSync(kubeFile, 'apiVersion: v1\nkind: Config\nclusters: []\ncontexts: []\nusers: []\n');
  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}`, HOME: root, QUIET_LOGO: '1' };

  // Staged mode via installer --mount-kube and lensctl kubeconfig sync.
  const stagedDir = join(root, 'lens-kube-staged');
  const stagedInstall = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--silent',
      '--no-start',
      '--no-https',
      '--install-dir', stagedDir,
      '--pull', 'never',
      '--mount-kube',
      '--kubeconfig', kubeFile,
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(stagedInstall.status, 0, `${stagedInstall.stdout}\n${stagedInstall.stderr}`);
  assert.match(
    stagedInstall.stdout,
    /Staged kubeconfig in Docker volume [A-Za-z0-9_-]+_lens_data \(container path \/var\/lib\/lens\/kube\/config, mode 0600\)/,
  );

  const syncOut = execFileSync(
    'bash',
    [join(stagedDir, 'lensctl'), 'kubeconfig', 'sync', '--kubeconfig', kubeFile],
    { encoding: 'utf8', env },
  );
  assert.match(
    syncOut,
    /Kubeconfig staged in Docker volume [A-Za-z0-9_-]+_lens_data \(container path \/var\/lib\/lens\/kube\/config, mode 0600\)\./,
  );

  // Direct mount mode via installer --mount-kube --kube-mount-mode direct.
  const directDir = join(root, 'lens-kube-direct');
  const directInstall = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--silent',
      '--no-start',
      '--no-https',
      '--install-dir', directDir,
      '--pull', 'never',
      '--mount-kube',
      '--kube-mount-mode', 'direct',
      '--kubeconfig', kubeFile,
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(directInstall.status, 0, `${directInstall.stdout}\n${directInstall.stderr}`);
  assert.match(
    directInstall.stdout,
    /Direct kubeconfig mount configured \(.* -> container path \/etc\/lens\/kube\/config:ro\)/,
  );
});

test('silent install runs BLIS setup by default and honors --no-blis and --blis-ref', t => {
  const root = makeTempDir(t, 'lens-docker-blis-');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}` };

  const badRef = spawnSync(
    'bash',
    [INSTALLER_PATH, '--silent', '--blis-ref', 'bad ref!'],
    { encoding: 'utf8', env },
  );
  assert.notEqual(badRef.status, 0);
  assert.match(badRef.stderr, /--blis-ref/);

  const defaultDir = join(root, 'lens-blis-default');
  const defaultInstall = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--silent',
      '--no-start',
      '--no-https',
      '--install-dir', defaultDir,
      '--pull', 'never',
      '--blis-ref', 'main',
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(defaultInstall.status, 0, `${defaultInstall.stdout}\n${defaultInstall.stderr}`);
  const defaultCalls = readFileSync(dockerLog, 'utf8');
  assert.match(defaultCalls, /-m llm_d_lens\.estimate_tools\.blis\.install check/);

  writeFileSync(dockerLog, '');
  const skipDir = join(root, 'lens-blis-skip');
  const skipInstall = spawnSync(
    'bash',
    [
      INSTALLER_PATH,
      '--silent',
      '--no-start',
      '--no-https',
      '--no-blis',
      '--install-dir', skipDir,
      '--pull', 'never',
    ],
    { encoding: 'utf8', env },
  );
  assert.equal(skipInstall.status, 0, `${skipInstall.stdout}\n${skipInstall.stderr}`);
  const skipCalls = readFileSync(dockerLog, 'utf8');
  assert.equal(skipCalls.includes('llm_d_lens.estimate_tools.blis.install'), false);
});

test('failed install rolls back partial files and --clean removes a prior partial install', t => {
  const root = makeTempDir(t, 'lens-docker-clean-');
  const dockerLog = join(root, 'docker.log');
  const binDir = createMockBin(root, { dockerLogPath: dockerLog });
  const env = { ...process.env, PATH: `${binDir}:${process.env.PATH}` };

  // Simulate a prior failed install leaving .env, lensctl, and .lens-install.json behind.
  const partialDir = join(root, 'lens-partial');
  mkdirSync(partialDir);
  writeFileSync(join(partialDir, '.env'), 'APP_PORT=3000\n');
  writeFileSync(join(partialDir, 'lensctl'), '#!/usr/bin/env bash\nexit 1\n');
  chmodSync(join(partialDir, 'lensctl'), 0o755);
  writeFileSync(join(partialDir, '.lens-install.json'), '{"mode":"default"}\n');

  const blocked = spawnSync(
    'bash',
    [INSTALLER_PATH, '--silent', '--no-start', '--no-https', '--install-dir', partialDir, '--pull', 'never'],
    { encoding: 'utf8', env },
  );
  assert.notEqual(blocked.status, 0);
  assert.match(blocked.stderr, /not empty/);
  assert.match(blocked.stdout + blocked.stderr, /--clean/);

  const cleaned = spawnSync(
    'bash',
    [INSTALLER_PATH, '--silent', '--no-start', '--no-https', '--clean', '--install-dir', partialDir, '--pull', 'never'],
    { encoding: 'utf8', env },
  );
  assert.equal(cleaned.status, 0, `${cleaned.stdout}\n${cleaned.stderr}`);

  // Simulate mid-install failure during `docker compose pull` and verify rollback removes installDir.
  const failBinDir = join(root, 'fail-bin');
  mkdirSync(failBinDir);
  copyFileSync(join(binDir, 'docker'), join(failBinDir, 'docker'));
  const failingDocker = readFileSync(join(failBinDir, 'docker'), 'utf8').replace(
    'up|stop|restart|down|pull|build|logs)',
    'pull) exit 1 ;;\n    up|stop|restart|down|build|logs)',
  );
  writeFileSync(join(failBinDir, 'docker'), failingDocker);
  chmodSync(join(failBinDir, 'docker'), 0o755);

  const rollbackDir = join(root, 'lens-rollback');
  const failed = spawnSync(
    'bash',
    [INSTALLER_PATH, '--silent', '--no-start', '--no-https', '--install-dir', rollbackDir, '--pull', 'always'],
    { encoding: 'utf8', env: { ...process.env, PATH: `${failBinDir}:${process.env.PATH}` } },
  );
  assert.notEqual(failed.status, 0);
  assert.equal(existsSync(rollbackDir), false, 'failed install must roll back newly created installDir');
});
