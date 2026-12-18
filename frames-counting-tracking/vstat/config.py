from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TRACKS_DIR = ROOT / "tracks"

# Molmo2 is loaded from the copy made by scripts/prepare_molmo.py.
MODELS = {
    "qwen3-vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "molmo2-4b": str(ROOT / "models" / "Molmo2-4B"),
}
NUM_FRAMES = 64  # the best frame budget for Qwen3-VL-4B in the VSTAT paper

TRACKED_TASKS = {"shuffle_puzzle"}  # tasks answered with the help of the tracker

# Video sampling and Qwen3-VL settings as in the official lmms-eval setup.
SYSTEM_PROMPT = "You are a helpful assistant."
SAMPLE_FPS = 2.0
MIN_PIXELS = 784
MAX_PIXELS = 50176
PATCH_SIZE = 16
MAX_NEW_TOKENS = 16384

FRAME_MAX_SIDE = 640  # decoded frames are shrunk to at most this size
