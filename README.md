# STM32 model zoo services

**Welcome to the STM32 AI Model Zoo, part of ST's Model Factory. Whether you are an embedded engineer bringing intelligence to a device or an AI practitioner turning a model into a real-world application, the Model Zoo helps make edge AI more accessible. Start with a ready-to-use reference model, adapt it to your own data, or create a model from scratch. Then take it from training and evaluation through quantization and benchmarking to deployment on STM32. With practical workflows, tools, and application examples in one place, you can focus on what your model will do—not on mastering every step of the toolchain.**

---

<div align="center" style="margin-top: 80px; padding: 20px 0;">
    <p align="center">
      <a href="https://stedgeai-dc.st.com/home"><img src="https://img.shields.io/badge/ST%20EdgeAI-Model%20Bench-00AEEF?style=flat&logo=stmicroelectronics&logoColor=white"/></a>
      <a href="https://edgeai.st.com/model-explorer/models"><img src="https://img.shields.io/badge/ST%20Edge%20AI-Model%20Explorer-00AEEF?style=flat&logo=stmicroelectronics&logoColor=white"/></a>
      <br/>
      <a href="https://www.python.org/downloads/" target="_blank"><img src="https://img.shields.io/badge/python-3.13-blue" /></a>
      <a href="https://www.tensorflow.org/install/pip" target="_blank"><img src="https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?style=flat&logo=tensorflow&logoColor=white&link=https://www.tensorflow.org/install/pip"/></a>
      <a href="https://onnx.ai/" target="_blank"><img src="https://img.shields.io/badge/ONNX-1.21.0-0094C4?style=flat&logo=onnx&logoColor=white&link=https://onnx.ai/"/></a>
      <br/>
      <a href="https://pytorch.org/" target="_blank"><img src="https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?style=flat&logo=pytorch&logoColor=white&link=https://pytorch.org/"/></a>
    </p>
</div>

The STM32 AI Model Zoo supports a wide range of computer vision, audio, and sensing tasks. Start with a model from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models), or bring your own model and dataset. Train a model from scratch, or use transfer learning and fine-tuning to adapt an existing model to your application.

Ready-to-use workflows take you from training and evaluation through prediction, quantization, and benchmarking to deployment. Get started with the provided YAML examples, customize configuration files yourself, or create them with the graphical configurator. Run services individually or chain them together to suit your development process.

## Available use-cases


<div align="center" style="width:100%; margin: auto;">

![Application showcase](./img/application_showcase.gif)

</div>

<ul style="columns: 2; column-gap: 2rem;">
  <li>Arc Fault Detection</li>
  <li>Audio Event Detection</li>
  <li>Depth Estimation</li>
  <li>Face Detection</li>
  <li>Gaze Estimation</li>
  <li>Hand Posture Recognition</li>
  <li>Human Activity Recognition</li>
  <li>Image Classification</li>
  <li>Instance Segmentation</li>
  <li>Neural Style Transfer</li>
  <li>Object Detection</li>
  <li>Pose Estimation</li>
  <li>Re-Identification</li>
  <li>Semantic Segmentation</li>
  <li>Speech Enhancement</li>
  <li>Time Series Classification</li>
  <li>Time Series Regression</li>
</ul>


## ST Edge AI Model Explorer

The [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) is a web-based interface to find the best model for STM32 Edge AI project, giving access to ST's curated collection of **pre-trained models** and **reference examples** for common **edge AI** use cases, providing ready-to-use **starting points** and **benchmarks**. 

## Config Generator UI

Bring your STM32 AI projects to life with ST Edge AI Model Configurator. Its intuitive graphical interface makes it easy to create, import, and customize configurations without editing YAML by hand. Choose your use case, framework, and operation mode, then let built-in validation help you catch configuration errors before launching your experiments. Save your settings, track progress, and explore logs, metrics, and generated artifacts—all from one interface. To access it, start the UI from the repository root:

```bash
python run-ui.py
```

Keep the launcher running, then open http://127.0.0.1:8050/st-edge-ai-model-configurator/ in your browser. See [Getting Started](getting_started.md) for setup instructions and the [Config Generator documentation](docs/common/config_generator.md) for supported workflows and capabilities.

# Documentation
Explore the [STM32 AI Model Zoo Services Documentation](https://dev.st.com/edge-ai-docs/stm32ai-modelzoo-services/4.2.0/en/docs/overview/introduction.html) through our dedicated, easy-to-navigate documentation portal.

Find everything you need to get started and make the most of the STM32 AI Model Zoo Services