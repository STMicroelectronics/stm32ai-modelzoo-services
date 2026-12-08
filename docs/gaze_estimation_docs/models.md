# Gaze Estimation STM32 models (PyTorch)

Gaze estimation predicts continuous **pitch and yaw angles in radians** from a cropped RGB face image. The model registry provides MobileNetV2 and STResNet variants with two-output gaze heads. The following model families are available in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models)

- MobileNet v2
- STResNet

## 1. Supported model families

| `model_name` | Architecture |
| --- | --- |
| `mobilenetv2_w035_pt` | MobileNetV2 with width multiplier 0.35 and a gaze regression head. |
| `st_resnetmicro_actrelu_pt` | STResNet Micro with ReLU activation. |
| `st_resnetnano_actrelu_pt` | STResNet Nano with ReLU activation. |
| `st_resnettiny_actrelu_pt` | STResNet Tiny with ReLU activation. |

The supplied configurations use `input_shape: [3, 224, 224]` in **channel-first** order. The model input is a float32 tensor `(N, 3, 224, 224)` after [preprocessing](datasets.md#5-apply-preprocessing), and the output is `(N, 2)` in the order `[pitch, yaw]`. These are regression models, not angle-bin classifiers; no class list is required.

## 2. Configure a model for training

Start from a [training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/training_config_stresnet_micro.yaml):

```yaml
model:
  framework: torch
  model_name: st_resnetmicro_actrelu_pt
  input_shape: [3, 224, 224]
  pretrained: true
  pretrained_dataset_name: imagenet
  model_path: null
```

With `pretrained: true` and `pretrained_dataset_name: imagenet`, the wrapper loads an architecture-matching ImageNet backbone and retains a randomly initialized gaze head. Provide a local classification checkpoint in `model_path`, or leave it null to use the registered ImageNet checkpoint. Registered ImageNet checkpoints are available for all four model names above at the listed input shape. Automatic checkpoint lookup covers ImageNet initialization; a complete gaze checkpoint requires an explicit path.

To train from random initialization, set `pretrained: false` and leave `model_path` null. To initialize from a complete gaze checkpoint, set `pretrained: true`, `pretrained_dataset_name: ethxgaze`, and provide its path. Complete gaze restoration requires matching model keys and tensor shapes, including the regression head; it does not convert an incompatible architecture. See [training](training_torch.md) for the separate checkpoint-resume workflow.

The checkpoint loader accepts raw state dictionaries or dictionaries containing `state_dict`, `model_state_dict`, `model_state`, `student_state_dict`, or `model`. It removes common `module.` and `model.` prefixes before validating weights. Load only trusted checkpoint files.

## 3. Use a trained model with inference services

For [evaluation](evaluation.md), [prediction](prediction.md), [quantization](quantization.md), or [benchmarking](benchmarking.md), explicitly select the model to use. An exported ONNX model can be loaded directly:

```yaml
model:
  framework: torch
  model_name: st_resnetmicro_actrelu_pt
  input_shape: [3, 224, 224]
  model_path: /path/to/gaze_model.onnx
```

Alternatively, provide a compatible complete PyTorch gaze checkpoint:

```yaml
model:
  framework: torch
  model_name: st_resnetmicro_actrelu_pt
  input_shape: [3, 224, 224]
  pretrained: true
  pretrained_dataset_name: ethxgaze
  model_path: /path/to/best.pth
```

The entry point exports a constructed PyTorch model to ONNX before these services. Training also exports the selected best model to ONNX. Float and QDQ-quantized ONNX models used for gaze inference retain float32 external inputs and outputs.

An ONNX file must implement the same one-image-input, one-pitch/yaw-output contract and use the preprocessing configured for its training. Do not treat selecting only an architecture name as loading your locally trained weights.

Some shipped non-training configurations omit `model_path`. **Add it explicitly** under `model` before launching those workflows; architecture selection alone is not trained gaze-weight selection. For a Hydra command-line addition use `+model.model_path=/absolute/path/to/gaze_model.onnx` when the key is absent; use `model.model_path=...` without `+` when overriding an existing key. This applies to evaluation, prediction, quantization, benchmarking, and the evaluation-first chains.

## 4. Choose or extend a model

Use the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) for released assets and their model cards, training configurations, and license terms. Match architecture, precision, preprocessing, and input shape before loading an asset. ImageNet classification accuracy is not a gaze-estimation accuracy result.

Compare candidate gaze models on the same held-out split using [angular error](evaluation.md), then obtain [memory/computation and board timing](benchmarking.md) for the actual exported model and target. Do not infer measured latency or gaze accuracy from architecture names alone.

To add an architecture, follow the [custom-model tutorial](../tutorials/how_to_define_and_train_my_own_model_ge.md). It shows the `nn.Module` contract and the required imports and `MODEL_FNS` registration. For weights-only adaptation rather than a new architecture, use the [fine-tuning tutorial](../tutorials/how_to_finetune_a_model_zoo_model_on_my_own_dataset_ge.md).
