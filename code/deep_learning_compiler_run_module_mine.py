# SPDX-License-Identifier: Apache-2.0
#
# Copyright contributors to the deep-learning-compiler-container-images project
#
# Description: Python Example for calling model APIs (refactored for state & pipeline use)

import argparse
import json
import os
import time
import numpy as np

from PyRuntime import OMExecutionSession

DTYPE_MAP = {
    "f32": np.float32,
    "f16": np.float16,
    "i32": np.int32,
    "i64": np.int64,
    "u8": np.uint8,
}


def parse_args():
    parser = argparse.ArgumentParser("IBM zDLC Python runner")
    parser.add_argument("model_so", help="Pfad zur kompilierten .so-Modellbibliothek")
    parser.add_argument(
        "--inputs-json",
        help="Optionaler JSON-Pfad mit Liste von Eingabe-Arrays (sonst synthetischer Fallback)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Wert für dynamische Dimensionen (-1) zur Laufzeit (Standard: 1)",
    )
    parser.add_argument(
        "--state-out",
        help="Optionaler Pfad zum Schreiben eines kompakten State-/Summary-JSONs",
    )
    return parser.parse_args()


def resolve_dtype(signature_type: str):
    if signature_type not in DTYPE_MAP:
        raise NotImplementedError(
            f"Nicht unterstützter Signatur-Typ '{signature_type}'. "
            f"Unterstützt: {', '.join(sorted(DTYPE_MAP))}"
        )
    return DTYPE_MAP[signature_type]


def resolve_shape(signature_dims: list[int], batch_size: int, idx: int) -> list[int]:
    if signature_dims.count(-1) > 1:
        raise NotImplementedError(
            f"Nur eine dynamische Dimension (-1) wird unterstützt, "
            f"gefunden bei input[{idx}] mit dims={signature_dims}"
        )
    return [batch_size if dim == -1 else dim for dim in signature_dims]


def build_inputs(session: OMExecutionSession, batch_size: int, inputs_json: str | None) -> list[np.ndarray]:
    signature = json.loads(session.input_signature())
    provided = None

    if inputs_json:
        with open(inputs_json, "r", encoding="utf-8") as f:
            provided = json.load(f)
        if not isinstance(provided, list) or len(provided) != len(signature):
            raise ValueError(
                f"--inputs-json muss eine Liste mit {len(signature)} Elementen enthalten."
            )

    tensors: list[np.ndarray] = []
    for idx, spec in enumerate(signature):
        dtype = resolve_dtype(spec["type"])
        shape = resolve_shape(spec["dims"], batch_size, idx)

        if provided is not None:
            arr = np.asarray(provided[idx], dtype=dtype)
            if list(arr.shape) != shape:
                raise ValueError(
                    f"input[{idx}] hat Shape {list(arr.shape)}, erwartet wurde {shape}."
                )
        else:
            if np.issubdtype(dtype, np.floating):
                arr = np.random.rand(*shape).astype(dtype)
            elif np.issubdtype(dtype, np.integer):
                arr = np.zeros(shape, dtype=dtype)
            else:
                arr = np.zeros(shape, dtype=dtype)

        tensors.append(arr)

    return tensors


def run_session(model_so: str, batch_size: int = 1, inputs_json: str | None = None) -> dict:
    if not os.path.isfile(model_so):
        raise FileNotFoundError(f"Kompiliertes Modell nicht gefunden: {model_so}")

    t0 = time.perf_counter()
    session = OMExecutionSession(model_so)
    inputs = build_inputs(session, batch_size=batch_size, inputs_json=inputs_json)
    outputs = session.run(inputs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    output_signature = []
    try:
        output_signature = json.loads(session.output_signature())
    except Exception:
        output_signature = []

    report = {
        "model_so": os.path.abspath(model_so),
        "elapsed_ms": round(elapsed_ms, 3),
        "inputs": [
            {"index": i, "shape": list(t.shape), "dtype": str(t.dtype)}
            for i, t in enumerate(inputs)
        ],
        "outputs": [
            {
                "index": i,
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "min": float(np.min(t)) if t.size else None,
                "max": float(np.max(t)) if t.size else None,
            }
            for i, t in enumerate(outputs)
        ],
        "output_signature": output_signature,
    }
    return report


def main():
    args = parse_args()
    report = run_session(
        model_so=args.model_so,
        batch_size=args.batch_size,
        inputs_json=args.inputs_json,
    )

    for item in report["inputs"]:
        print(f"input[{item['index']}] shape={item['shape']} dtype={item['dtype']}")
    for item in report["outputs"]:
        print(
            f"output[{item['index']}] shape={item['shape']} dtype={item['dtype']} "
            f"min={item['min']} max={item['max']}"
        )

    if args.state_out:
        with open(args.state_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
