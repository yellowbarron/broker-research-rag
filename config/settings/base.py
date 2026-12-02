"""Base Django settings shared by all environments.

Values are read from the environment (via django-environ), so the same code runs
locally, in CI, and in production by changing only `.env`. See `.env.example`.
"""
from pathlib import Path

import environ

# .../broker-research-rag/  (three parents up from config/settings/base.py)
BASE_DIR = Path(__file__).resolve().parent.parent.parent

env = environ.Env(
    DEBUG=(bool, False),
    ALLOWED_HOSTS=(list, ["localhost", "127.0.0.1"]),
    EMBED_DIM=(int, 1024),
    LLM_PROVIDER=(str, "stub"),
    EMBEDDING_PROVIDER=(str, "stub"),
    CELERY_TASK_ALWAYS_EAGER=(bool, False),
    # --- Retrieval (read path) knobs — see doc/decisions.md ---
    DENSE_POOL=(int, 50),         # dense candidates fetched before fusion
    BM25_POOL=(int, 50),          # keyword candidates fetched before fusion
    RRF_K=(int, 60),              # Reciprocal Rank Fusion constant (canonical default)
    FINAL_K=(int, 10),            # chunks sent to the synthesizer after fusion
    RETRIEVAL_RERANKER=(bool, False),  # OFF: eval showed rerank-2-lite hurts recall/nDCG (D20)
    RERANK_POOL=(int, 40),        # fused candidates re-scored by the reranker (then cut to FINAL_K)
    RERANK_MODEL=(str, "rerank-2-lite"),  # Voyage reranker (lite = fast/cheap; rerank-2 = precise)
    RERANK_PROVIDER=(str, "stub"),  # stub (offline, identity) | voyage — set voyage in .env
    COMPARE_MAX_ENTITIES=(int, 3),  # cap on entities in a comparative fan-out (bounds cost/latency)
    ANALYSIS_AGENT_ENABLED=(bool, False),  # grounded analysis agent (opt-in beta)
    ANALYSIS_MAX_STEPS=(int, 8),    # cap on plan length (bounds the agent's cost/latency)
    CONVERSATION_MEMORY_TURNS=(int, 5),  # in-session memory: prior exchanges per follow-up (0=off)
    CONVERSATION_MEMORY_SYNTHESIS=(bool, True),  # show history to the synthesizer too (kill-switch)
)
# Load .env if present (never required — env vars win either way).
environ.Env.read_env(BASE_DIR / ".env")

SECRET_KEY = env("SECRET_KEY", default="dev-insecure-change-me")
DEBUG = env("DEBUG")
ALLOWED_HOSTS = env("ALLOWED_HOSTS")
# Origins allowed to POST (chat submit, uploads). Local dev over localhost needs none; when
# serving on a VPS IP or a tunnel host, set e.g. CSRF_TRUSTED_ORIGINS=http://203.0.113.4:8000
# in .env, or Django rejects the form POST with a 403.
CSRF_TRUSTED_ORIGINS = env.list("CSRF_TRUSTED_ORIGINS", default=[])

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    # Local apps (two-system architecture — see doc/decisions.md)
    "apps.core",           # shared: LLM/embedding provider interfaces
    "apps.ingestion",      # System 1 (write path): corpus + extracted data + pipeline
    "apps.marketdata",     # external price data (Yahoo) — contextualizes research, kept separate
    "apps.retrieval",      # System 2 (read path): tools + orchestrator
    "apps.chat",           # chat UI + endpoints
    "apps.observability",  # query traces + tool-call logs + metrics
    "apps.eval",           # golden-set eval harness (retrieval metrics + answer judge)
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    # Serves collected static files straight from the app process, so no nginx is needed for a
    # single-node deploy. Must sit directly after SecurityMiddleware. No-ops under `runserver`
    # (Django's dev static handler wins), so local development is unaffected.
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

DATABASES = {
    "default": env.db(
        "DATABASE_URL",
        default="postgres://broker_rag:broker_rag@localhost:5432/broker_research_rag",
    ),
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
MEDIA_URL = "media/"
MEDIA_ROOT = BASE_DIR / "media"

# WhiteNoise compresses (gzip/brotli) collected static files at `collectstatic` time and serves
# them with far-future caching. Non-manifest storage is used deliberately: it won't hard-fail the
# build if a template references a static file that isn't present.
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedStaticFilesStorage"},
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# --- Celery (async ingestion) ---
CELERY_BROKER_URL = env("REDIS_URL", default="redis://localhost:6379/0")
CELERY_RESULT_BACKEND = env("REDIS_URL", default="redis://localhost:6379/0")
CELERY_TASK_ALWAYS_EAGER = env("CELERY_TASK_ALWAYS_EAGER")  # True => run inline, no worker
CELERY_TASK_SERIALIZER = "json"
CELERY_RESULT_SERIALIZER = "json"
CELERY_ACCEPT_CONTENT = ["json"]

# --- RAG / providers ---
EMBED_DIM = env("EMBED_DIM")
LLM_PROVIDER = env("LLM_PROVIDER")            # stub | anthropic
EMBEDDING_PROVIDER = env("EMBEDDING_PROVIDER")  # stub | voyage
ANTHROPIC_API_KEY = env("ANTHROPIC_API_KEY", default="")
VOYAGE_API_KEY = env("VOYAGE_API_KEY", default="")

# --- Retrieval (read path) knobs — see doc/decisions.md ---
DENSE_POOL = env("DENSE_POOL")
BM25_POOL = env("BM25_POOL")
RRF_K = env("RRF_K")
FINAL_K = env("FINAL_K")
RETRIEVAL_RERANKER = env("RETRIEVAL_RERANKER")
RERANK_POOL = env("RERANK_POOL")
RERANK_MODEL = env("RERANK_MODEL")
RERANK_PROVIDER = env("RERANK_PROVIDER")  # stub | voyage
COMPARE_MAX_ENTITIES = env("COMPARE_MAX_ENTITIES")
ANALYSIS_AGENT_ENABLED = env("ANALYSIS_AGENT_ENABLED")  # opt-in grounded analysis agent
ANALYSIS_MAX_STEPS = env("ANALYSIS_MAX_STEPS")
CONVERSATION_MEMORY_TURNS = env("CONVERSATION_MEMORY_TURNS")  # in-session memory depth (0 disables)
CONVERSATION_MEMORY_SYNTHESIS = env("CONVERSATION_MEMORY_SYNTHESIS")  # synth-history kill-switch
