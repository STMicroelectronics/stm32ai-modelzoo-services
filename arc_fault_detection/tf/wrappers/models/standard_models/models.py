# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import tensorflow as tf
from common.registries.model_registry import MODEL_WRAPPER_REGISTRY
from arc_fault_detection.tf.src.models import *
from arc_fault_detection.tf.src.models import prepare_kwargs_for_model
from common.model_utils.tf_model_loader import fetch_pretrained_model


TF_MODEL_FNS = {
    # Key: model name, Value: (wrapper function, dict of static kwargs)
    'st_conv_freq': (get_st_conv, {}),
    'st_conv_time': (get_st_conv, {}),
    'st_dense_freq': (get_st_dense_model, {}),
    'st_dense_time': (get_st_dense_model, {}),
}


def register_tf_model_wrapper(model_fn, model_name, **model_init_kwargs):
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
            cfg: Parsed configuration object, passed to `prepare_kwargs_for_model`.

        Returns:
            keras.Model: The constructed model.
        """
        model_kwargs = prepare_kwargs_for_model(cfg)
        merged_kwargs = {**model_kwargs, **model_init_kwargs}  # model_init_kwargs kept in case of conflicts
        num_classes = getattr(cfg.dataset, 'num_classes', None)
        model = model_fn(num_classes=num_classes, **merged_kwargs)
        if getattr(cfg.model, 'pretrained', False):
            try:
                pretrained_model = fetch_pretrained_model(cfg, exact_match=False)
                if not isinstance(pretrained_model, tf.keras.Model):
                    raise TypeError(
                        f"Expected a tf.keras.Model for pretrained weights, got {type(pretrained_model).__name__}."
                    )
                model.set_weights(pretrained_model.get_weights())
            except Exception as e:
                print(
                    "[WARNING] : Could not load pretrained weights. "
                    f"Using randomly initialized model weights instead. Reason: {e}"
                )
        return model

    # Register the model in the global registry
    build_model_fn = MODEL_WRAPPER_REGISTRY.register(
        framework='tf',
        model_name=model_name,
        use_case='arc_fault_detection',
    )(build_model_fn)
    # Set a unique function name for clarity
    build_model_fn.__name__ = f'{model_name}_tf'
    return build_model_fn

# Register all models defined in TF_MODEL_FNS
for _model_name, (_model_fn, _model_kwargs) in TF_MODEL_FNS.items():
    wrapper_fn = register_tf_model_wrapper(_model_fn, _model_name, **_model_kwargs)
    # Expose the wrapper in the module's global namespace
    globals()[wrapper_fn.__name__] = wrapper_fn
