---
name: deployment
description: Use when changing local startup scripts, Docker images or Compose, Kubernetes manifests, CI deployment configuration, or cluster deployment lifecycle behavior.
---

# Deployment

Follow [AGENTS.md](../../../AGENTS.md) for discovery,
verification and unresolved decisions. Paths below are repo-relative.

## Choose the relevant entry point

| Scope | Inspect before changing |
| --- | --- |
| Local service start/restart | `hack/lens-local.sh`, `hack/run-backend.sh`, `package.json` |
| Containers | The relevant Dockerfile under `deploy/` (built with the repository root as context) |
| Cluster provisioning/deployment | `apps/backend/src/llm_d_lens/cluster/`, `apps/backend/src/llm_d_lens/deploy/`, the manifest/template used by the caller |
| CI | The relevant workflow under `.github/workflows/` |

For backend deployment logic, also apply
[backend](../backend/SKILL.md). Reuse the existing
runtime composition, configuration and Kubernetes operations for the relevant
lifecycle; do not create a second deployment path without examining callers.

## Hardware-driven deployment

Runtime images, accelerator variants, device-plugin/DRA manifests, NFD/GFD/DCGM
and driver access modes come from the cluster's selected hardware profile
(`deployment.runtime_image`, `driver` modes/manifests, telemetry contributions)
via the hardware registry — never a hardcoded per-vendor image or manifest in a
deploy path. A new accelerator is a new profile/provider, not another
`if vendor …` branch in the deploy providers. Resolve through the same contract as
[backend](../backend/SKILL.md#hardware-profiles); when a value is unset, disable
the feature cleanly instead of substituting another vendor's default. See
[the AGENTS hardware rule](../../../AGENTS.md#hardware-is-profile-driven-never-hardcoded).

## Kubernetes transport and compatibility

Read the [Backend Kubernetes operating contract](../backend/SKILL.md#kubernetes-operations)
before changing cluster operations or backend-mode configuration, including its
coverage, credential/error boundaries and test-isolation rules.
With neither backend variable set, supported reads and writes use the official
SDK. `PRISM_KUBERNETES_BACKEND=cli` explicitly rolls back; the full backend setting
overrides the legacy read-only setting. Preserve this precedence.

Reuse the existing deployment runners and keep their scope/policy validation
before SDK or CLI execution. SDK failure is not permission to retry a write via
CLI. Client-side apply, Helm/Kustomize, exec, port-forward and other documented
exceptions retain CLI; keep their required tools installed. Do not substitute
server-side apply for client-side apply without addressing field ownership and
compatibility. The Backend skill owns the complete current boundary.

## Non-admin identities and Lens namespace reuse

Every cluster registration, permission check, deploy, model-service and
benchmark flow must work with both a cluster-admin kubeconfig and a
namespace-scoped (Kubernetes `edit`) identity. See
[cluster design](../../../docs/design/cluster-design.md#lens-namespace-gateway-namespace-and-deployment-namespace-pool).

- Resolve what the identity may do from SelfSubjectAccessReview in
  `apps/backend/src/llm_d_lens/cluster/evaluator.py` and
  `apps/backend/src/llm_d_lens/deploy/capabilities.py`, per evaluation and fail
  closed. If the identity has the rights, Lens performs the operation. Anything
  denied goes into one idempotent administrator script rendered by
  `apps/backend/src/llm_d_lens/cluster/remediation.py`, with per-step progress
  markers. Never tell the user to hand-run `kubectl`.
- Keep one satisfaction model. Permission check, administrator script, verify,
  completion and runtime (deploy/attach/benchmark) use the same predicates and
  evidence: `_operation_satisfaction` in
  `apps/backend/src/llm_d_lens/cluster/router.py` and the evidence reader in
  `apps/backend/src/llm_d_lens/cluster/component_detection.py`. A passing
  preflight must never be followed by a raw `403` at runtime. Add any new
  runtime write (for example model-service HTTPRoute/ConfigMap writes in the
  shared Gateway namespace, defaulting to the Lens namespace) both to the RBAC
  the plan grants (`lens-namespace-operator`, the pool bootstrap Role in
  `apps/backend/src/llm_d_lens/deploy/namespace_pool.py`, route rules in
  `apps/backend/src/llm_d_lens/model_service/gateway_ops.py`) and to the
  preflight checks. Ext_authz is keyed by the live Gateway UID
  (`/authorize/gateway/<uid>`; the legacy `/cluster/<id>` path still matches).
  A status `authzState` of `stale`/`unknown` blocks Simulation, Evaluation and
  model-service traffic preflight; a `gateway_repair` handoff grants provider
  policy read and records the UID with its evidence.
- Evidence precedence is live > administrator verification record > legacy
  marker > unknown. Distinguish physical-cluster facts (CRDs, LWS, DRA, NFD)
  that are valid across Lens cluster records from per-cluster-record facts
  (authz path with the live Gateway UID or legacy cluster id, per-cluster RBAC
  names, operation states), which must be scoped to the current cluster id or
  Gateway UID. Merge records; never replace them, and never trust stale
  per-record state. See
  [reusing a kept Lens namespace](../../../docs/design/cluster-design.md#reusing-a-kept-lens-namespace).
- Never modify or delete administrator-owned objects. Delete only objects Lens
  can prove it owns through labels or recorded owner aliases. A reused
  administrator-prepared Gateway is never applied or rewritten; an
  administrator-owned adopted PVC/PV is read-only and a volume delete keeps it
  and its files while removing only legacy Lens-labelled satellite objects from
  older releases. Pool namespaces are never deleted; Model Cache serving Pods
  mount static `local-disk`/`nfs` sources inline at `/model-cache`, so no
  per-namespace satellite PV/PVC is created. Legacy satellite PVCs remain
  tolerated pool baseline, removed only with their storage volume. See
  [deployment and cluster deletion](../../../docs/design/cluster-design.md#deployment-and-cluster-deletion)
  and [storage](../../../docs/design/cluster-design.md#storage).
- Reusing a kept or administrator-prepared plain llm-d namespace means mirroring
  what exists and skipping installs, not re-prompting for information Lens can
  know: a Gateway of any class whose controller matches the planned provider
  (record `gatewayClassName`), CRDs through API discovery for restricted
  identities, storage source from the live PV, administrator record or persisted
  Lens record (PVC annotations are edit-writable, so prefill only; a live PV
  mismatch, missing source or non-static/CSI PV fails closed, while unreadable
  PVs fall back to the persisted record), unlabelled bound PVCs as
  default-adopted administrator storage, an existing HF Secret, and monitoring
  in another namespace without a URL. Picker/input steps are for ambiguous or
  unverifiable candidates only. Validate reused objects that embed identity
  (cluster id, Gateway UID, subject) instead of trusting that they exist. The
  read-only discovery endpoint is `inspect-lens-namespace` in
  `apps/backend/src/llm_d_lens/cluster/router.py`.
- Read-only endpoints (inspect, permission-check, pool observe) must not write
  cluster objects.
- Test with an edit identity and a Lens namespace reused across several cluster
  records created by older code. Exercise the real user path through the
  UI-equivalent API sequence (create or reuse cluster → deploy → attach to
  gateway → inference through the gateway → benchmark with Prometheus telemetry →
  delete), not only direct endpoints. Unit tests must not codify
  "exists ⇒ reusable".

## Local development

The normal user entry is `./lens-local.sh restart` from `hack/`, equivalent to
`hack/lens-local.sh restart` from the repository root. Inspect `hack/lens-local.sh status`
and `$LENS_LOG_DIR/dev/` (default `~/.local/state/lens/logs/dev/`)
for service state and failures.

Use frontend hot reload for source/style edits. For running services that need a
restart, use `hack/lens-local.sh restart frontend|server|backend`; use `restart all`
for shared environment, port or API/MCP changes. Do not start the application
for tooling, tests or documentation-only work.

Startup validates the catalog/map and preserves pending decision warnings before
stopping services. It does not read historical source or run duplicate detection.
Invalid registrations still block restart. Run affected tests directly; startup
does not certify test results or produce an audit report.

For Docker-specific work, inspect actual service commands, mounts, ports and
runtime versions before choosing a launch command. The root image uses Node only
to build the frontend; its Python runtime serves the UI, API and MCP on one port.
`hack/lens-local.sh` requires Node 22 or newer for frontend development.
The MCP catalog is generated in Python from route metadata and packaged definitions;
`hack/generate-mcp-tools.mjs --check` validates it without a Node server artifact.
Do not assume a host Python environment or initialized database exists in a container.

## Storage paths in launchers and containers

Follow the [storage scheme](../../../docs/design/storage-layout.md). Shell launchers
reuse `hack/storage-env.sh`; Python and Node services use their shared path
helpers. Keep service environments and volume mounts consistent for shared files.
Resolve remote cache roots on the remote host rather than inserting the local
user's home path. Preserve explicit external source and model-volume inputs.
Changing configured paths neither migrates files nor switches running processes;
report those operations separately when they are part of the task.

## Validate proportionately

Use `bash -n` for changed shell scripts and build changed Dockerfiles
(`docker buildx build`), then relevant tests or image builds for the actual change.
Inspect persisted volumes, secrets, environment variables and rollback impact
before changing lifecycle behavior. A syntax check or image build does not prove
successful cluster deployment. State explicitly whether services were restarted
or a real cluster was exercised; execute those actions only within the user task.
