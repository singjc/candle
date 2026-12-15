#!/usr/bin/env python3
"""Validate exported ONNX models with `onnx.checker` (full check, including shape inference).

Usage (no global install needed):

    CANDLE_ONNX_EXPORT_DUMP_DIR=target/onnx-models \
        cargo test --features ort-parity --test ort_parity
    uv run --with onnx scripts/check_models.py target/onnx-models

Exits non-zero if any model fails the checker or if the directory has no models.
"""

import pathlib
import sys

import onnx


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <dir-with-onnx-models>", file=sys.stderr)
        return 2
    models = sorted(pathlib.Path(sys.argv[1]).glob("*.onnx"))
    if not models:
        print(f"no .onnx files found in {sys.argv[1]}", file=sys.stderr)
        return 1

    failures = 0
    for path in models:
        try:
            # Pass the path (not a loaded proto) so external data and >2GB models are handled.
            onnx.checker.check_model(str(path), full_check=True)
            print(f"ok    {path.name}")
        except Exception as err:  # noqa: BLE001 - report every failure, keep going
            failures += 1
            print(f"FAIL  {path.name}: {err}")
    print(f"{len(models) - failures}/{len(models)} models passed onnx.checker (onnx {onnx.__version__})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
