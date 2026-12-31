"""Validate the local vLLM deployment before importing any model code."""

import os
import re
from pathlib import Path


def require_api_key() -> str:
    key = os.environ.get("VLLM_API_KEY", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,}", key):
        raise SystemExit("Set VLLM_API_KEY to a random URL-safe token (32+ characters).")
    return key


def model_directory() -> Path:
    # Only the operator provisions MODEL_ROOT. Each direct child is an
    # approved, read-only snapshot; neither setting comes from an API request.
    root = Path(os.environ.get("MODEL_ROOT", ""))
    model = root / os.environ.get("MODEL_PATH", "")
    if not root.is_absolute():
        raise SystemExit("Set MODEL_ROOT to an absolute, dedicated model directory.")
    if model.parent != root or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model.name):
        raise SystemExit("MODEL_PATH must select a direct child of MODEL_ROOT.")

    try:
        base = root.resolve(strict=True)
        if base == base.parent or model.is_symlink() or model.resolve(strict=True).parent != base:
            raise SystemExit("Invalid model root or snapshot directory.")
        if any(entry.is_symlink() for entry in model.rglob("*")):
            raise SystemExit("Use a self-contained snapshot without symbolic links.")
        if not (model / "config.json").is_file() or not any(
            weight.is_file() for weight in model.glob("*.safetensors")
        ):
            raise SystemExit("The snapshot needs config.json and safetensors weights.")
    except (OSError, RuntimeError):
        raise SystemExit("Cannot access the configured model snapshot.") from None
    return model


if __name__ == "__main__":
    require_api_key()
    print(model_directory().name)
