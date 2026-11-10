---
layout: default
title: Getting Started
nav_order: 2
---

# Getting Started with IBM Z Deep Learning Compiler

## Overview

The IBM Z Deep Learning Compiler (IBM zDLC) compiles `.onnx` deep learning models into shared libraries optimized for IBM Z systems. The compiled libraries integrate directly into C, C++, Java, or Python applications and automatically take advantage of IBM Z hardware including SIMD on IBM z13 and later, and the Integrated Accelerator for AI (NNPA) on IBM z16 and later.

ONNX is an open, vendor-neutral format for representing AI models. Some frameworks (PyTorch, TensorFlow, etc.) support exporting to `.onnx` directly. For others, open source converters are available — see [ONNX Support Tools](https://onnx.ai/supported-tools.html) for a full list.

**End-to-end workflow:**
1. Obtain an ONNX model (create, convert, or download one).
2. Pull the `zdlc` container image from the IBM Z and LinuxONE Container Registry.
3. Compile the model to a shared library.
4. Import the shared library into your application.
5. Run your application.

---

## Prerequisites

- Docker installed and running on an IBM Z (s390x) system or a system with cross-compilation support.
- Access to the [IBM Z and LinuxONE Container Registry](https://ibm.github.io/ibm-z-oss-hub/main/main.html) (`icr.io`).

---

## Step 1 — Pull the IBM zDLC container image

Credentials for `icr.io` are required. See [IBM Z and LinuxONE Container Registry](https://ibm.github.io/ibm-z-oss-hub/main/main.html) for access instructions.

Set the image version you want to use:

```bash
ZDLC_IMAGE=icr.io/ibmz/zdlc:5.1.1
```

Pull the image:

```bash
docker pull ${ZDLC_IMAGE}
```

---

## Step 2 — Clone the examples repository

```bash
git clone https://github.com/IBM/zDLC
ZDLC_DIR=$(pwd)/zDLC
```

---

## Step 3 — Set environment variables

These variables are used throughout all examples. Set them once in your shell session.

```bash
GCC_IMAGE_ID=icr.io/ibmz/gcc:15.2
JDK_IMAGE_ID=icr.io/ibmz/openjdk:21-jammy
ZDLC_CODE_DIR=${ZDLC_DIR}/code
ZDLC_LIB_DIR=${ZDLC_DIR}/lib
ZDLC_BUILD_DIR=${ZDLC_DIR}/build
ZDLC_MODEL_DIR=${ZDLC_DIR}/models
ZDLC_MODEL_NAME=mnist-12
if [ -z ${ZDLC_IMAGE} ]; then echo ERROR: ZDLC_IMAGE must be set first; fi
if [ -z ${ZDLC_DIR} ] || [ ! -d ${ZDLC_DIR} ]; then echo ERROR: ZDLC_DIR must be set to an existing zDLC directory first; fi
```

| Variable | Purpose |
|---|---|
| `ZDLC_IMAGE` | The zDLC compiler container image and version. |
| `ZDLC_DIR` | Root of the cloned example repository. |
| `GCC_IMAGE_ID` | GCC container used to compile and run C++ examples. |
| `JDK_IMAGE_ID` | OpenJDK container used to compile and run Java examples. |
| `ZDLC_CODE_DIR` | Directory containing example source code. |
| `ZDLC_LIB_DIR` | Directory where the PyRuntime library will be extracted. |
| `ZDLC_BUILD_DIR` | Directory for C++/Java build artifacts and runtime headers. |
| `ZDLC_MODEL_DIR` | Directory containing `.onnx` model files. |
| `ZDLC_MODEL_NAME` | Model name without file extension (e.g. `mnist-12`). |

---

## Step 4 — Obtain a model

There are several ways to obtain an `.onnx` model. Choose the option that fits your situation.

### Option A — Download from the ONNX Model Zoo

```bash
wget --directory-prefix $ZDLC_MODEL_DIR \
  https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/${ZDLC_MODEL_NAME}.onnx
```

Browse [Verified ONNX Models](https://github.com/IBM/zDLC/blob/main/models/README.md) for the full list of verified models.

### Option B — Download from Hugging Face

The same MNIST model is mirrored on Hugging Face under the `onnxmodelzoo` organisation:

```bash
wget --directory-prefix $ZDLC_MODEL_DIR \
  https://huggingface.co/onnxmodelzoo/mnist-12/resolve/main/mnist-12.onnx
```

Browse [Hugging Face ONNX models](https://huggingface.co/models?library=onnx) for thousands of community-converted `.onnx` models across many architectures and tasks.

### Option C — Download from onnx-community on Hugging Face

The [`onnx-community`](https://huggingface.co/onnx-community) organisation on Hugging Face publishes ONNX exports of many recent models. For example, MediaPipe selfie segmentation, a 462 KB image-segmentation model with a float32 input of shape `[batch, 3, 144, 256]`:

```bash
ZDLC_MODEL_NAME=mediapipe_selfie_segmentation_landscape
wget -O $ZDLC_MODEL_DIR/${ZDLC_MODEL_NAME}.onnx \
  https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape/resolve/main/onnx/model.onnx
```

> `onnx-community` repositories typically name the file `onnx/model.onnx`, so use `-O` to save it under the name set in `ZDLC_MODEL_NAME`. Use the full-precision `model.onnx` rather than the `_fp16`, `_int8` or `_q4` variants.

### Option D — Export a PyTorch model to ONNX

If you have a PyTorch model, export it to `.onnx` using `torch.onnx.export`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallNet(nn.Module):
    def forward(self, x):
        return torch.relu(F.linear(x, torch.ones(10, 4)))

model = SmallNet().eval()
dummy_input = torch.randn(1, 4)

torch.onnx.export(
    model,
    dummy_input,
    "my_model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=17,
)
```

Move the exported file into your model directory and update `ZDLC_MODEL_NAME` to match:

```bash
mv my_model.onnx $ZDLC_MODEL_DIR/
ZDLC_MODEL_NAME=my_model
```

For other frameworks see [ONNX Support Tools](https://onnx.ai/supported-tools.html) for the appropriate converter.

### Option E — Build a custom ONNX model from the ONNX spec

Construct an `.onnx` model directly using the [ONNX Python API](https://onnx.ai/onnx/api/), without any training framework:

```python
import onnx
from onnx import TensorProto, helper

input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])
relu_node = helper.make_node("Relu", inputs=["input"], outputs=["output"])

graph = helper.make_graph([relu_node], "relu-graph", [input_tensor], [output_tensor])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
onnx.checker.check_model(model)

onnx.save(model, "my_custom_model.onnx")
```

Move the file into your model directory and update `ZDLC_MODEL_NAME` to match:

```bash
mv my_custom_model.onnx $ZDLC_MODEL_DIR/
ZDLC_MODEL_NAME=my_custom_model
```

See the [ONNX operator reference](https://onnx.ai/onnx/operators/) for the full list of available operators.

---

## Step 5 — Compile the model

Use `--EmitLib` to compile the `.onnx` file into a `.so` shared library:

```bash
docker run --rm \
  -v ${ZDLC_MODEL_DIR}:/workdir:z \
  ${ZDLC_IMAGE} \
  --EmitLib --O3 -march=z17 --mtriple=s390x-ibm-loz \
  ${ZDLC_MODEL_NAME}.onnx
```

| Flag | Description |
|---|---|
| `--EmitLib` | Output a `.so` shared library. |
| `--O3` | Highest optimization level. |
| `-march=z17` | Target CPU architecture. Use `z16` for z16 systems. |
| `--mtriple=s390x-ibm-loz` | Target triple for IBM Z Linux. |

The compiled `.so` is written to `${ZDLC_MODEL_DIR}`.

> For a full description of all compiler flags, see [Compiler Options — CPU](compiler_options_cpu.html).  
> To target the Integrated Accelerator for AI, see [Compiler Options — NNPA](compiler_options_nnpa.html).

---

## Step 6 — Run your application

Choose the language that fits your application:

| Language | Next step |
|---|---|
| **Python** | See [Python, C++ and Java Inference](use_cases/cpp_java_python.html) for the generic Python example, or [Encoder LLM](use_cases/bert_base.html) / [Credit Card Fraud Detection](use_cases/credit_card_fraud.html) for full end-to-end examples. |
| **C++** | See [Python, C++ and Java Inference](use_cases/cpp_java_python.html) for the full build and run walkthrough. |
| **Java** | See [Python, C++ and Java Inference](use_cases/cpp_java_python.html) for the full build and run walkthrough. |

---

## Verify the compiler CLI

Running the image with no arguments prints the full compiler help:

```bash
docker run --rm ${ZDLC_IMAGE}
```

Or with `--help` for the same output.
