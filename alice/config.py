"""Settings for Alice. Everything else imports from here instead of hard-coding values."""
import os

# LM Studio's local server (OpenAI-style API). Start it from LM Studio or with `lms server start`.
BASE_URL = os.environ.get("ALICE_BASE_URL", "http://127.0.0.1:1234/v1")

# Fast coding model for development. The 120B general model is "gpt-oss-120b".
MODEL = os.environ.get("ALICE_MODEL", "qwen/qwen3.6-35b-a3b")

TEMPERATURE = 0.7
TIMEOUT = 300  # seconds to wait for the server; the first reply after loading a model is slow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../alice
PERSONA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "persona.md")
DATA_DIR = os.path.join(ROOT, "data")
