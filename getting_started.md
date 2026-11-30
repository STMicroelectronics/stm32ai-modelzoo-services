# Getting Started

## Before You Start

For a detailed guide on installing and setting up the model zoo and its requirements, especially when operating behind a proxy in a corporate environment, refer to the wiki article [How to install STM32 model zoo](https://wiki.st.com/stm32mcu/index.php?title=AI:How_to_install_STM32_model_zoo).

- Create an account on myST and sign in to [ST Edge AI Model Bench](https://edgeai.st.com/model-bench) to access the service.
- Alternatively, install [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html) locally and obtain the path to the `stm32ai` executable.
- If using a GPU, install the appropriate GPU driver. For NVIDIA GPUs, refer to the [CUDA and cuDNN installation guide](https://docs.nvidia.com/deeplearning/cudnn/install-guide/index.html). On Windows, for optimal GPU training performance, avoid using WSL. If using conda, see below for installation.
- For Docker-based execution of the Model Zoo, see [docker/README.md](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/docker).
- Python **3.13** is required. Download it from [python.org](https://www.python.org/downloads/).
  - On Windows, ensure the **Add python.exe to PATH** option is selected during installation.
  - On Windows, if you plan to use the `pesq` library (for speech quality evaluation), you must have Visual Studio with C++ build tools installed. Download from [Visual Studio Downloads](https://visualstudio.microsoft.com/visual-cpp-build-tools/).

Clone this repository:

```bash
git clone https://github.com/STMicroelectronics/stm32ai-modelzoo-services.git --depth 1
cd stm32ai-modelzoo-services
```

Create a Python environment using either venv or conda:

With venv:
```bash
python -m venv st_zoo
```

With conda:
```bash
conda create -n st_zoo python=3.13
```

Activate your environment:

venv (Windows):
```bash
st_zoo\Scripts\activate.bat
```

venv (Unix/Mac):
```bash
source st_zoo/bin/activate
```

conda:
```bash
conda activate st_zoo
```

If using an NVIDIA GPU with conda, install CUDA libraries and set the path:
```bash
conda install -c conda-forge cudatoolkit=11.8 cudnn
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib/' > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
```

Then install all required Python packages:
```bash
pip install -r requirements.txt
```


<div align="center" style="margin-top: 80px; padding: 20px 0;">
    <p align="center">
      <a href="https://www.python.org/downloads/" target="_blank"><img src="https://img.shields.io/badge/python-3.13-blue" /></a>
      <a href="https://www.tensorflow.org/install/pip" target="_blank"><img src="https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?style=flat&logo=tensorflow&logoColor=white&link=https://www.tensorflow.org/install/pip"/></a>
      <br/>
      <a href="https://onnx.ai/" target="_blank"><img src="https://img.shields.io/badge/ONNX-1.21.0-0094C4?style=flat&logo=onnx&logoColor=white&link=https://onnx.ai/"/></a>
      <a href="https://pytorch.org/" target="_blank"><img src="https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?style=flat&logo=pytorch&logoColor=white&link=https://pytorch.org/"/></a>
      <a href="https://stedgeai-dc.st.com/home"><img src="https://img.shields.io/badge/STEdgeAI-Developer%20Cloud-FFD700?style=flat&logo=stmicroelectronics&logoColor=white"/></a>
    </p>
</div>


## Initialize Git Submodules

Some application code in this repository is provided as git submodules. These submodules contain essential code for specific use cases and are not included in the main repository by default. To ensure all features and application examples work correctly, you need to initialize and update the submodules after cloning the repository:

```bash
git submodule update --init --recursive
```

This command will download all necessary submodules content, it is only needed if you plan to use deployment features.

## YAML Generator

From the repository root, run:

```bash
python run-ui.py
```

The launcher checks that the backend and prebuilt frontend assets are available, then starts the production server. Open http://127.0.0.1:8050/st-edge-ai-model-configurator/ in your browser, or use the URL printed in the terminal.

## Practical Notes

:::{caution}
If there are any white spaces in the paths (for Python, STM32CubeIDE, or STEdgeAI Core local installation), this can result in errors. Avoid having paths with white spaces.
:::

:::{tip}
In this project, we are using the ClearML library to log the results of different runs.
:::

### ClearML Setup

1. **Sign Up**: Sign up for free to the [ClearML Hosted Service](https://app.clear.ml). Alternatively, you can set up your own server as described [here](https://clear.ml/docs/latest/docs/deploying_clearml/).

2. **Create Credentials**: Go to your ClearML workspace and create new credentials.

3. **Configure ClearML**: Create a `clearml.conf` file and paste the credentials into it. If you are behind a proxy or using SSL portals, add `verify_certificate = False` to the configuration to make it work. Here is an example of what your `clearml.conf` file might look like:

```ini
api {
    web_server: https://app.clear.ml
    api_server: https://api.clear.ml
    files_server: https://files.clear.ml
    # Add this line if you are behind a proxy or using SSL portals
    verify_certificate = False
    credentials {
        "access_key" = "YOUR_ACCESS_KEY"
        "secret_key" = "YOUR_SECRET_KEY"
    }
}
```

Once configured, your experiments will be logged directly and shown in the project section under the name of your project.

### MLflow Setup

In this project, we are also using the MLflow library to log the results of different runs.

#### Windows Path Length Limitation

Depending on which version of Windows OS you are using or where you place the project, the output log files might have a very long path, which might result in an error at the time of logging the results. By default, Windows uses a path length limitation (MAX_PATH) of 256 characters. To avoid this potential error, follow these steps:

1. **Enable Long Paths**: Create (or edit) a variable named `LongPathsEnabled` in the Registry Editor under `Computer\HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem` and assign it a value of `1`. This will change the maximum length allowed for the file path on Windows machines and will avoid any errors resulting due to this. For more details, refer to [Naming Files, Paths, and Namespaces](https://docs.microsoft.com/en-us/windows/win32/fileio/naming-a-file).

2. **GIT Configuration**: If you are using Git, the line below may help solve the long path issue:

```bash
git config --system core.longpaths true
```
