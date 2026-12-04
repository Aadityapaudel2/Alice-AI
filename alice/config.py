"""Settings for Alice's chat app. Everything else imports from here instead of hard-coding values."""
import os

# Where Alice's own model is served (model/serve.py, Phase 8). Any server that speaks the
# /v1/chat/completions protocol works here.
BASE_URL = os.environ.get("ALICE_BASE_URL", "http://127.0.0.1:8700/v1")

# Which trained checkpoint the server should use.
MODEL = os.environ.get("ALICE_MODEL", "alice")

TEMPERATURE = 0.7
TIMEOUT = 300  # seconds to wait for the server

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../alice
PERSONA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "persona.md")
DATA_DIR = os.path.join(ROOT, "data")
