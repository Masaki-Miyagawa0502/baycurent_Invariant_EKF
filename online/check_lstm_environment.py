"""Check that the container can load an L07 model bundle."""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "ekf_inekf_sbg_pipeline" / "pipeline"
sys.path.insert(0, str(BASE))

import torch  # noqa: E402
from l07_model import load_bundle  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: check_lstm_environment.py MODEL_DIRECTORY")
    model_dir = Path(sys.argv[1])
    model, _, _, manifest = load_bundle(model_dir)
    print(f"PyTorch: {torch.__version__}")
    print(f"Model: {model_dir}")
    print(f"Input: {model.config.sample_rate_hz:g} Hz, {model.config.window_seconds:g} s, six IMU axes")
    print(f"Output: {', '.join(manifest['output_names'])}")
    print("LSTM environment: OK")


if __name__ == "__main__":
    main()
