# Release Notes

## What's new in releases

:::{dropdown} 4.2
:open:


* New use case: **Gaze Estimation (GE)**.
* New use case: **Time Series Classification (TSC)**.
* Added PyTorch support for **Semantic Segmentation**.
* New use case: **Time Series Regression (TSR)**.
* Added **STM32H7P** deployment support for **Audio Event Detection (AED)**.
* Replaced the model zoo repo with the **ST Edge AI Model Explorer**.
* Added a graphical UI for **YAML Generator and Experiment Launcher**.
* Support of **STEdgeAI Core v4.1.0**.
* Updated documentation across use cases.
* Optimized calibration dataset generation for quantization.
* Added 4-, 8-, and 16-bit quantization schemes, including mixed-precision support.
:::

:::{dropdown} 4.1
:open:

* Support of **STEdgeAI Core v4.0.0**.
* Updated **Audio Event Detection (AED)** to support deployment on **STM32U3**.
* Added support for the **YOLO26** model.
* Multiple bug fixes and overall quality improvements.
:::

:::{dropdown} 4.0

* Major PyTorch support for Image Classification (IC) and Object Detection (OD)
* Support of **STEdgeAI Core from v3.0.0 to latest**
* New training and evaluation scripts for PyTorch models
* Expanded model selection and improved documentation
* Unified workflow for TensorFlow and PyTorch
* Performance and usability improvements
* New use cases: **Face Detection (FD)**, **Arc Fault Detection (AFD)**, **Re-Identification (ReID)**
* New mixed precision models (Weights 4-bits, Activations 8-bits) for IC and OD use cases
* Support for Keras 3.8.0, TensorFlow 2.18.0, PyTorch 2.7.1, and ONNX 1.16.1
* Python software architecture rework
* Docker-based setup available, with a ready-to-use image including the full software stack.
:::

:::{dropdown} 3.2

* Support of **STEdgeAI Core v2.2.0**.
* Support of **X-Linux-AI v6.1.0** support for MPU.
* New use cases added: **StyleTransfer** and **FastDepth**.
* New models added: **Face Detection**, available in the Object Detection use case, and **Face Landmarks**, available in the Pose Estimation use case.
* Architecture and codebase clean-up.
:::

:::{dropdown} 3.1

* Support for **STEdgeAI Core v2.1.0**.
* Application code for STM32N6 board is now directly available in the STM32 model zoo repository, eliminating the need for separate downloads.
* Support of **On device evaluation** and **On device prediction** on the **STM32N6570-DK** boards integrated in evaluation and prediction services.
* More models supported: Yolov11, LSTM model added in Speech Enhancement, ST Yolo X variants.
* ClearML support.
* A few bug fixes and improvements, such as proper imports and OD metrics alignment.
:::

:::{dropdown} 3.0

* Full support of the new [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk) board.
* Included additional models compatible with the `STM32N6`.
* Included support for **STEdgeAI Core v2.0.0**.
* Split of model zoo and services into two GitHub repositories
* Integrated support for `ONNX model` quantization and evaluation from h5 models.
* Expanded use case support to include **Instance Segmentation** and **Speech Enhancement**.
* Added `Pytorch` support through the speech enhancement Use Case.
* Support of **On device evaluation and prediction** on the **STM32N6570-DK** boards.
* Model Zoo hosted on [Hugging Face](#hugging-face-host)
:::

:::{dropdown} 2.1

* Included additional models compatible with the [STM32MP257F-EV1](https://www.st.com/en/evaluation-tools/stm32mp257f-ev1) board.
* Added support for per-tensor quantization.
* Integrated support for `ONNX model` quantization and evaluation.
* Included support for **STEdgeAI Core v1.0.0**.
* Expanded use case support to include **Pose Estimation** and **Semantic Segmentation**.
* Standardized logging information for a unified experience.
:::

:::{dropdown} 2.0

* An aligned and **uniform architecture** for all the use cases
* A modular design to run different operation modes (training, benchmarking, evaluation, deployment, quantization) independently or with an option of chaining multiple modes in a single launch.
* A simple and `single entry point` to the code: a .yaml configuration file to configure all the needed services.
* Support of the `Bring Your Own Model (BYOM)` feature to allow the user (re-)training his own model.
* Support of the `Bring Your Own Data (BYOD)` feature to allow the user finetuning some pretrained models with his own datasets.
:::
