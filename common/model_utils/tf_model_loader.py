# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025-2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
import tensorflow as tf
import onnxruntime
import os
import shutil
from importlib import import_module
from urllib.parse import urlparse
from common.utils.cfg_utils import download_file
from common.utils.models_utils import get_model_key
from hydra.core.hydra_config import HydraConfig
from pathlib import Path



def _get_pretrained_model_urls(use_case : str, 
                               framework : str):
    if framework.lower() == "torch":
        # Try use-case-specific subdirectories in order: tsai_adapter (for tsai-based UCs), then pt.
        candidate_paths = [
            f"{use_case}.tsai_adapter.wrappers.models.models_urls",
            f"{use_case}.pt.wrappers.models.models_urls",
        ]
    else:
        # Get models from TF side
        candidate_paths = [f"{use_case}.tf.wrappers.models.models_urls"]
    for module_path in candidate_paths:
        try:
            print("module_path : ", module_path)
            return import_module(module_path).PRETRAINED_MODEL_URLS
        except (ModuleNotFoundError, AttributeError):
            continue
    raise ValueError(f"No pretrained model URL registry found for use_case '{use_case}' (tried: {candidate_paths}).")


def _download_pretrained_model(cfg, pretrained_url, model_dir_name):
    """
    Materialize a pretrained artifact into the current run output directory.

    The source may be an HTTP(S) URL or a local filesystem path. The artifact is
    stored under ``<output_dir>/<saved_models_dir>/<model_dir_name>/`` and named
    ``<model_dir_name><extension>`` where ``extension`` comes from the source.

    Args:
        cfg: Runtime/config object containing Hydra output directory and general settings.
        pretrained_url: Remote URL or local path to the pretrained artifact.
        model_dir_name: Target subdirectory and base filename used in saved_models.

    Returns:
        str: Local path to the materialized pretrained artifact.

    Raises:
        ValueError: If ``pretrained_url`` is a local path that does not exist.
    """
    parsed_url = urlparse(str(pretrained_url))
    output_dir = HydraConfig.get().runtime.output_dir
    model_dir = os.path.join(output_dir, cfg.general.saved_models_dir, model_dir_name)
    os.makedirs(model_dir, exist_ok=True)

    source_path = str(pretrained_url)
    original_filename = os.path.basename(parsed_url.path) if parsed_url.path else os.path.basename(source_path)
    _, extension = os.path.splitext(original_filename)
    local_filename = f"{model_dir_name}{extension}"
    local_path = os.path.join(model_dir, local_filename)

    if parsed_url.scheme in ["http", "https"]:
        if not os.path.exists(local_path):
            download_file(pretrained_url, local_path)
    else:
        if not os.path.exists(source_path):
            raise ValueError(f"Local pretrained model path does not exist: {source_path}")
        if not os.path.exists(local_path):
            shutil.copy2(source_path, local_path)
    return local_path
    

def fetch_pretrained_model(cfg, exact_match=True):
    """
    Resolve, materialize, and load a pretrained model artifact.

    The function first builds a model key from the current configuration and
    looks for an exact match in the pretrained URL registry. If no exact match
    is found and ``exact_match`` is False, it searches compatible candidates
    (same model, dataset, subset, and precision) and selects the closest input
    shape using L1 distance over shape dimensions.

    Once resolved, the selected artifact is copied/downloaded into the current
    run ``saved_models`` directory under ``<model_name>_weights`` and then
    loaded via ``load_model_from_path``.

    Args:
        cfg: Runtime/config object containing model, dataset, and output settings.
        exact_match (bool): If True, require an exact registry key match.
            If False, allow closest-shape fallback when no exact match exists.

    Returns:
        Union[tf.keras.Model, tf.lite.Interpreter, onnxruntime.InferenceSession]:
            Loaded model object corresponding to the resolved pretrained artifact.

    Raises:
        ValueError: If no pretrained artifact can be resolved for the requested
            configuration.
    """
    pretrained_model_urls = _get_pretrained_model_urls(use_case=cfg.use_case,
                                                       framework=str(cfg.model.framework))
    model_key = get_model_key(cfg=cfg)
    pretrained_url = pretrained_model_urls.get(model_key)
    model_name = cfg.model.model_name
    if not pretrained_url and not exact_match:
        dataset_name = cfg.model.pretrained_dataset_name.lower()
        dataset_subsetname = f'_{cfg.dataset.dataset_subsetname.lower()}' if getattr(cfg.dataset, 'dataset_subsetname', None) else ''
        input_shape = cfg.model.input_shape
        model_precision = cfg.model.model_precision if hasattr(cfg.model, 'model_precision') else 'float32'
        prefix = f"{model_name}_{dataset_name}{dataset_subsetname}_"
        suffix = f"_{model_precision}"
        candidate_entries = []
        for key, url in pretrained_model_urls.items():
            if not key.startswith(prefix) or not key.endswith(suffix):
                continue
            shape_str = key[len(prefix):-len(suffix)]
            try:
                candidate_shape = tuple(int(x) for x in shape_str.split('x'))
            except ValueError:
                continue
            if len(candidate_shape) != len(input_shape):
                continue
            distance = sum(abs(a - b) for a, b in zip(candidate_shape, input_shape))
            candidate_entries.append((distance, candidate_shape, key, url))

        if candidate_entries:
            _, candidate_shape, candidate_key, pretrained_url = min(candidate_entries, key=lambda item: item[0])
            print(
                "No exact pretrained model registered for requested input_shape. "
                f"Using closest available registered model '{candidate_key}' with input_shape {candidate_shape}."
            )

    if not pretrained_url:
        raise ValueError(
            "No registered pretrained model found for the requested configuration:\n"
        )
    
    model_dir_name = f"{model_name}_weights"
    pretrained_url = _download_pretrained_model(cfg, pretrained_url, model_dir_name)
    return load_model_from_path(cfg, pretrained_url)


def load_model_from_path(cfg, model_path):
    """
    Loads a model from the given file path.

    Supported formats:
    - Keras (.h5, .keras): Returns a compiled Keras model.
    - TFLite (.tflite): Returns a TensorFlow Lite Interpreter.
    - ONNX (.onnx): Returns an ONNX Runtime InferenceSession.
    - tsai (.pkl): Returns a fastai/tsai Learner.

    Args:
        model_path (str): Path to the model file.

    Returns:
        model object: Loaded model (Keras model, TFLite Interpreter, or ONNX InferenceSession) with 'model_path' and 'input_shape' attributes.

    Raises:
        ValueError: If the file format is not supported.
    """
    file_extension = str(model_path).split('.')[-1]
    model = None
    input_shape = None
    if cfg.training:
        resume_training = getattr(cfg.training, 'resume_training', None)
    else:
        resume_training = None
    if file_extension in ['h5', 'keras']:
        if resume_training:
            model = tf.keras.models.load_model(model_path, compile=True)
        else:
            model = tf.keras.models.load_model(model_path, compile=False)
        input_shape = (tuple(model.inputs[0].shape))[1:]
    elif file_extension == 'tflite':
        num_threads = getattr(cfg.general, 'num_threads_tflite', 1)
        model = tf.lite.Interpreter(model_path, num_threads=num_threads)
        model.allocate_tensors()
        input_details = model.get_input_details()
        input_shape = tuple(input_details[0]['shape'])
#        setattr(model, 'input_shape', input_shape)
    elif file_extension == 'onnx':
        model = onnxruntime.InferenceSession(model_path)
        input_shape = tuple(model.get_inputs()[0].shape)
#        setattr(model, 'input_shape', input_shape)
    elif file_extension == 'pkl':
        from tsai.basics import load_learner
        model = load_learner(str(model_path))
    else:
        raise ValueError(f"Unsupported model file format: {file_extension}. Supported formats are: h5, keras, tflite, onnx, pkl.")
    setattr(model, 'model_path', model_path)
    if input_shape is not None:
        cfg.model.input_shape = input_shape
    cfg.model.model_path = model_path
    print("model_path : ", model_path)
    return model
    
    
def fetch_exact_pretrained_model(cfg):
    """
    Resolve and load an exact pretrained artifact from the URL registry.

    Args:
        pretrained_model_urls (dict): Mapping of model keys to URLs.
        model_kwargs (dict): Should include 'model_name', 'pretrained_dataset_name', 'input_shape', 'output_dir', and 'saved_models_dir'.

    Returns:
        Union[tf.keras.Model, tf.lite.Interpreter, onnxruntime.InferenceSession, None]:
            Loaded model object if found and supported, otherwise None.
    """
    pretrained_model_urls = _get_pretrained_model_urls(use_case=cfg.use_case,
                                                       framework=str(cfg.model.framework))

    model_key = get_model_key(cfg=cfg)

    print("model_key : ", model_key)
    pretrained_url = pretrained_model_urls.get(model_key)
    print("pretrained_url : ", pretrained_url)
    if not pretrained_url:
        raise ValueError(
            "No registered pretrained model found for the requested configuration:\n"
        )

    pretrained_url = _download_pretrained_model(cfg, pretrained_url, cfg.model.model_name)
    return load_model_from_path(cfg, pretrained_url)
