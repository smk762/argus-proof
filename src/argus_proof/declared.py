"""Every variable proof reads, declared once (cortex ADR-0010). ``.env.example`` is generated from :data:`SETTINGS`,
and CI fails when the two differ::

    python -m argus_cortex.settings --env-example argus_proof.declared:SETTINGS

Proof's own variables are ``ARGUS_PROOF_<NAME>``; the ``PROOF_*`` names they had before are still read, with a
deprecation warning. Each value comes from the process environment, else the Argus suite file. What keeps its name:

* the engines' own URLs, ``COMFYUI_BASE_URL`` and ``A1111_BASE_URL``;
* cortex's (``ARGUS_GPU_*``) and the suite-wide ones: the peers' ``ARGUS_<PEER>_URL`` (``ARGUS_NUDENET_URL``,
  ``ARGUS_PUPPET_URL``, ``ARGUS_COMFYUI_URL``, ``ARGUS_A1111_URL``, ``ARGUS_XTTS_URL``, ``ARGUS_TTS_URL``), which a proof variable
  overrides, and ``ARGUS_ECHO_ADMIN_TOKEN``;
* what a compose file reads, not proof (``PROOF_PORT``).
"""

from __future__ import annotations

from argus_cortex.peers import peer_token_env
from argus_cortex.settings import Setting, get_float, service_env

_SERVER = "Server"
_BACKEND = "Generation backend"
_STORAGE = "Storage"
_GPU = "GPU leases (argus-iris broker)"
_ENGINES = "HTTP backends"
_LIKENESS = "Likeness scoring"
_SAFETY = "Safety scoring"
_POSE = "Pose scoring"
_REMOTE = "Remote (cloud) backend"
_SPEECH = "Speech (argus-echo)"


def _proof(name: str, help: str, *aliases: str, **kw) -> Setting:  # noqa: A002, ANN003 - Setting's own field names
    return Setting(service_env("proof", name), help, aliases=aliases, **kw)


def timeout_seconds(setting: Setting, default: float) -> float:
    """*setting* as a timeout in seconds; *default* when it is unset, or not a finite number above zero."""
    value = get_float(setting, default)
    return value if value > 0 else default


# ── Server ───────────────────────────────────────────────────────────
PORT = Setting(
    "PROOF_PORT",
    "Docker: the host port for the argus-proof FastAPI server, read by the compose file, not by proof (peer to\n"
    "lens :8100, curator :8101, quarry :8102, forge :8103).",
    default="8104",
    section=_SERVER,
)
API_TOKEN = Setting(
    peer_token_env("proof"),  # ARGUS_PROOF_API_TOKEN: one suite-file line configures proof and its callers
    "Service token (argus-cortex ADR-0012, docs/adr/0019): every route that isn't a GET/HEAD/OPTIONS needs\n"
    "`Authorization: Bearer <token>`. Unset, those routes answer 503 unless `serve` binds loopback; the Docker image\n"
    "binds 0.0.0.0, so a container that takes writes needs it. Callers must send it under the same name;\n"
    "argus-studio and argus-mint don't yet, so their writes fail while it is required. Plain http to a\n"
    "non-loopback host also needs ARGUS_PLAIN_HTTP_KEY_HOSTS.",
    secret=True,
    section=_SERVER,
)
CORS_ORIGINS = _proof(
    "CORS_ORIGINS",
    "Comma-separated browser origins allowed to call the API, in addition to `--cors-origin`.",
    "PROOF_CORS_ORIGINS",
    example="https://studio.example.com",
    section=_SERVER,
)
TRUSTED_HOSTS = _proof(
    "TRUSTED_HOSTS",
    "Host names (no port) this server is reached by, comma-separated. A request under any other name is a 403, reads\n"
    "included (DNS-rebinding guard). An IP, localhost, proof and argus-proof need no entry; a page served from proof\n"
    "itself (/docs) under proof or argus-proof needs one to write.",
    "PROOF_TRUSTED_HOSTS",
    section=_SERVER,
)
GRACEFUL_TIMEOUT = _proof(
    "GRACEFUL_TIMEOUT",
    "Seconds `serve` waits for open responses on shutdown before closing them; `--graceful-timeout` overrides it.\n"
    "Unset: 5. Read from the environment only.",
    section=_SERVER,
)

# ── Generation backend ───────────────────────────────────────────────
BACKEND = _proof(
    "BACKEND",
    "Which engine generates the eval grid (argus_proof.backends.get_backend). Swapping this changes nothing in\n"
    "scoring/report code.\n"
    "  comfyui   — a running ComfyUI instance (the default)\n"
    "  diffusers — in-process diffusers SDXL pipeline (needs the [diffusers] extra)\n"
    "  a1111     — an AUTOMATIC1111 / SD.Next /sdapi server\n"
    "  remote    — a hosted/cloud endpoint that speaks the proof wire",
    "PROOF_BACKEND",
    example="comfyui",
    section=_BACKEND,
)
MODELS_DIR = _proof(
    "MODELS_DIR",
    "Local model directory (for comfyui / diffusers / a1111: checkpoints and LoRAs are resolved and SHA256-pinned\n"
    "into the manifest from here). GET /models lists <dir>/checkpoints and <dir>/loras (the ComfyUI layout).\n"
    "Several roots may be given PATH-style (dir1:dir2), mirroring ComfyUI's extra_model_paths trees.",
    "PROOF_MODELS_DIR",
    example="~/models",
    section=_BACKEND,
)
WORKFLOW_TEMPLATE = _proof(
    "WORKFLOW_TEMPLATE",
    "ComfyUI workflow template (API-format graph with $placeholders), used for every checkpoint. Unset: the packaged\n"
    "templates, picked by the checkpoint's family folder: checkpoints/flux/... -> comfyui_flux_lora.json, anything\n"
    "else -> comfyui_sdxl_lora.json. The Flux template loads t5xxl_fp8_e4m3fn, clip_l and ae by name from ComfyUI's\n"
    "clip/ and vae/ folders.",
    "PROOF_WORKFLOW_TEMPLATE",
    example="/path/to/workflow.json",
    section=_BACKEND,
)

# ── Storage ──────────────────────────────────────────────────────────
REPORTS_DIR = _proof(
    "REPORTS_DIR",
    "Where scored EvalReports live (<run_id>.json). Compose mounts a volume here. Unset: reports.",
    example="reports",
    section=_STORAGE,
)
RUNS_DIR = _proof(
    "RUNS_DIR",
    "Where generated runs land (<run_id>/ with manifest.json + images); also the root\n"
    "GET /report/{run_id}/image/{image_id} serves from. Unset: runs.",
    example="runs",
    section=_STORAGE,
)
EXPORTS_DIR = _proof(
    "EXPORTS_DIR",
    "Where curator exports are read from (GET /exports, and POST /run/stream's `export` field name-resolves under\n"
    "this root).",
    example="/data/out",
    section=_STORAGE,
)
READ_ONLY = _proof(
    "READ_ONLY",
    "Replay/demo mode (issue #45): serve stored reports read-only and 403 all live GPU eval and writes, for the\n"
    'GPU-less public demo host. Point the two directories above at the seeded "tape" reports/runs when this is on.\n'
    "GET /health echoes the flag.",
    example="1",
    section=_STORAGE,
)
DEVMODE = _proof(
    "DEVMODE",
    "Dev mode (issue #59): register POST /purge and POST /purge/{run_id}, which delete runs and their reports (body\n"
    '{"confirm": "purge"}). Off by default: reports are the evaluation record.',
    example="1",
    section=_STORAGE,
)

# ── GPU leases: cortex's names, shared by every GPU service ──────────
GPU_BROKER_URL = Setting(
    "ARGUS_GPU_BROKER_URL",
    "Host-wide, read by argus-cortex: every argus service on the host must agree. Unset: no gating. The URL and the\n"
    "token are all it takes: the URL selects the broker, and the tenant comes from gpu-tenant.yaml (the image ships\n"
    "it at /app/gpu-tenant.yaml), which the server registers at startup. The comfyui and diffusers backends take\n"
    "one batch lease per run and give it back between seeds when the broker asks.",
    example="http://<GPU_BROKER_HOST>:8120",
    section=_GPU,
)
GPU_BROKER_TOKEN = Setting(
    "ARGUS_GPU_BROKER_TOKEN",
    "The shared caller token. Secret: set it in the host's .env, never in a repo.",
    secret=True,
    section=_GPU,
)

# ── HTTP backends ────────────────────────────────────────────────────
COMFYUI_BASE_URL = Setting(
    "COMFYUI_BASE_URL",
    "The ComfyUI base URL. Unset: the suite-wide ARGUS_COMFYUI_URL, then http://127.0.0.1:8188. Leave it unset so a\n"
    "copied .env does not pin localhost over the suite file.",
    example="http://127.0.0.1:8188",
    section=_ENGINES,
)
A1111_BASE_URL = Setting(
    "A1111_BASE_URL",
    "The AUTOMATIC1111 / SD.Next base URL. Unset: the suite-wide ARGUS_A1111_URL, then http://127.0.0.1:7860. Leave it\n"
    "unset so a copied .env does not pin localhost over the suite file. A URL that is set but malformed is an error.",
    example="http://127.0.0.1:7860",
    section=_ENGINES,
)

# ── Likeness scoring ─────────────────────────────────────────────────
LIKENESS_MODEL = _proof(
    "LIKENESS_MODEL",
    "The DINOv2 model the likeness scorer embeds images with (identity for masked or non-human subjects and scenes,\n"
    "vs the export's references/): a Hugging Face id, or a local save_pretrained dir for an offline host. The\n"
    "weights file it loads is pinned by SHA256 in the report's scorer provenance. [score] extra. Unset:\n"
    "facebook/dinov2-base.",
    "PROOF_LIKENESS_MODEL",
    example="facebook/dinov2-base",
    section=_LIKENESS,
)

# ── Safety scoring ───────────────────────────────────────────────────
NUDENET_URL = _proof(
    "NUDENET_URL",
    "NudeNet server for the safety scorer (its origin; /infer is appended). The suite's shared one runs the 640m\n"
    "detector: argus-retina's ghcr.io/smk762/argus-retina-nudenet, on morpheus :8130. The upstream\n"
    "ghcr.io/notai-tech/nudenet image is 320n, which scores differently; the report records which detector ran.\n"
    "Unset: the suite-wide ARGUS_NUDENET_URL; with neither, the safety scorer is skipped. `off` turns it off for\n"
    "proof. A URL that is set but malformed is an error, not a skipped scorer. Proof never imports NudeNet (AGPL-3.0).",
    "PROOF_NUDENET_URL",
    example="http://morpheus:8130",
    section=_SAFETY,
)
NUDENET_TIMEOUT = _proof(
    "NUDENET_TIMEOUT", "Seconds per read from the NudeNet server. Unset: 30.", "PROOF_NUDENET_TIMEOUT", section=_SAFETY
)

# ── Pose scoring ─────────────────────────────────────────────────────
PUPPET_URL = _proof(
    "PUPPET_URL",
    "The argus-puppet service (its origin) for the run-level pose block (EvalReport.pose: pose diversity, and\n"
    "pose-copying evidence against the training frames when the export is readable here) that\n"
    "`gate --min-pose-diversity` reads. Only this host is ever contacted, redirects are not followed, and a busy 503\n"
    "is retried a few times. Unset: the suite-wide ARGUS_PUPPET_URL; with neither, no pose block (warned about;\n"
    "`--require-scorers pose` refuses). `off` turns it off for proof. A URL that is set but not an absolute http(s)\n"
    "URL is an error. Puppet down or erroring never fails a run.",
    "PROOF_PUPPET_URL",
    example="http://<PUPPET_HOST>:8220",
    section=_POSE,
)
PUPPET_TIMEOUT = _proof(
    "PUPPET_TIMEOUT",
    "Seconds per read from puppet; each call's overall deadline is three times it. Unset: 60.",
    "PROOF_PUPPET_TIMEOUT",
    section=_POSE,
)

# ── Remote (cloud) backend ───────────────────────────────────────────
REMOTE_URL = _proof(
    "REMOTE_URL",
    "The hosted generation endpoint. Leave both this and the key unset until you have a real endpoint: a copied file\n"
    "with only the key filled in would otherwise send that key to a placeholder host.",
    "PROOF_REMOTE_URL",
    example="https://your-proof-gen.example.com",
    section=_REMOTE,
)
REMOTE_API_KEY = _proof(
    "REMOTE_API_KEY", "The hosted endpoint's bearer token.", "PROOF_REMOTE_API_KEY", secret=True, section=_REMOTE
)
REMOTE_ALLOW_HTTP = _proof(
    "REMOTE_ALLOW_HTTP",
    "1 allows sending ARGUS_PROOF_REMOTE_API_KEY over plain http:// to a non-loopback LAN host.",
    "PROOF_REMOTE_ALLOW_HTTP",
    example="1",
    section=_REMOTE,
)

# ── Speech (argus-echo) ──────────────────────────────────────────────
ECHO_URL = _proof(
    "ECHO_URL",
    "The argus-echo engine speech runs go through (its origin). Unset: the engine's suite-wide variable,\n"
    "ARGUS_XTTS_URL for xtts, ARGUS_TTS_URL for qwen. `off` turns it off for proof.",
    "PROOF_ECHO_URL",
    section=_SPEECH,
)
ECHO_ADMIN_TOKEN = _proof(
    "ECHO_ADMIN_TOKEN",
    "Echo's admin token, for the routes that need it. Unset: the suite-wide ARGUS_ECHO_ADMIN_TOKEN.",
    "PROOF_ECHO_ADMIN_TOKEN",
    secret=True,
    section=_SPEECH,
)
ECHO_IMAGE = _proof(
    "ECHO_IMAGE", "The echo image a run records as the one it spoke through.", "PROOF_ECHO_IMAGE", section=_SPEECH
)
ECHO_TIMEOUT = _proof(
    "ECHO_TIMEOUT",
    "Seconds per echo call (one utterance, long ones included). Unset: 300.",
    "PROOF_ECHO_TIMEOUT",
    section=_SPEECH,
)
SUITE_ECHO_ADMIN_TOKEN = Setting(
    "ARGUS_ECHO_ADMIN_TOKEN",
    "The suite-wide copy of echo's admin token, so a host keeps one in its suite file.",
    secret=True,
    section=_SPEECH,
)

SETTINGS: tuple[Setting, ...] = (
    PORT,
    API_TOKEN,
    CORS_ORIGINS,
    TRUSTED_HOSTS,
    GRACEFUL_TIMEOUT,
    BACKEND,
    MODELS_DIR,
    WORKFLOW_TEMPLATE,
    REPORTS_DIR,
    RUNS_DIR,
    EXPORTS_DIR,
    READ_ONLY,
    DEVMODE,
    GPU_BROKER_URL,
    GPU_BROKER_TOKEN,
    COMFYUI_BASE_URL,
    A1111_BASE_URL,
    LIKENESS_MODEL,
    NUDENET_URL,
    NUDENET_TIMEOUT,
    PUPPET_URL,
    PUPPET_TIMEOUT,
    REMOTE_URL,
    REMOTE_API_KEY,
    REMOTE_ALLOW_HTTP,
    ECHO_URL,
    ECHO_ADMIN_TOKEN,
    ECHO_IMAGE,
    ECHO_TIMEOUT,
    SUITE_ECHO_ADMIN_TOKEN,
)
