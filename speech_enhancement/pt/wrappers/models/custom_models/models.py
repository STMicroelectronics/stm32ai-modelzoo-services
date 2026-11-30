# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.model_registry import MODEL_WRAPPER_REGISTRY
#import speech_enhancement.pt.src.models
from speech_enhancement.pt.src.models import *
import torch
from common.utils import log_to_file


PT_CUSTOM_MODEL_FNS = {
    # Key: model name, Value: (wrapper function, dict of static kwargs)
    'stft_tcnn_medium_sigmoid': (get_stfttcnn, {}),
    'convlstm': (get_convlstm, {}),
    'custom': (get_custom, {}),
}

# model.model_path values with these extensions are PyTorch checkpoints to load into the model
CHECKPOINT_EXTENSIONS = ('.pt', '.pth', '.pth.tar')


def _register_pt_model_wrapper(model_fn, model_name, **model_init_kwargs):
    """
    Register a TensorFlow model wrapper in the global registry.

    Args:
        model_fn (callable): The model-building function.
        model_name (str): Name to register the model under.
        **model_init_kwargs: Static keyword arguments for the model_fn.

    Returns:
        function: The registered build_model_fn function.
    """
    def build_model_fn(cfg):
        """
        Build and return the model instance for the registry.

        Args:
            cfg (dict): top level config

        Returns:
            keras.Model: The constructed model.
        """
        # Note : model is sent to the appropriate device in the trainer/evaluator class and not here
        # Keep compatibility with the old config files by still accepting model.model_type
        model_type = cfg.model.model_name if cfg.model.model_name else cfg.model.model_type
        model_specific_args = cfg.model_specific

        merged_kwargs = {**model_specific_args, **model_init_kwargs}  # model_init_kwargs kept in case of conflicts
        model = model_fn(**merged_kwargs)
        log_to_file(cfg.output_dir, f"Model type: {model_type}")
        # Load weights from a checkpoint given in model.model_path, or from the
        # deprecated model.state_dict_path attribute (kept for old config files)
        model_path = cfg.model.model_path
        if model_path and str(model_path).lower().endswith(CHECKPOINT_EXTENSIONS):
            weights_path = model_path
        else:
            weights_path = cfg.model.state_dict_path
        if weights_path:
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            model.load_state_dict(state_dict)
            print(f"Loaded state dict at {weights_path}")
            log_to_file(cfg.output_dir, f"Loaded model state dict at: {weights_path}")

        return model

    # Register the model in the global registry
    build_model_fn = MODEL_WRAPPER_REGISTRY.register(
        framework='torch',
        model_name=model_name,
        use_case='speech_enhancement',
    )(build_model_fn)
    # Set a unique function name for clarity
    build_model_fn.__name__ = f'{model_name}_pt'
    return build_model_fn


# Register all custom models defined in TF_CUSTOM_MODEL_FNS
for _model_name, (_model_fn, _model_kwargs) in PT_CUSTOM_MODEL_FNS.items():
    wrapper_fn = _register_pt_model_wrapper(_model_fn, _model_name, **_model_kwargs)
    # Expose the wrapper in the module's global namespace
    globals()[wrapper_fn.__name__] = wrapper_fn
