# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import tensorflow as tf
from common.registries.model_registry import MODEL_WRAPPER_REGISTRY
from common.model_utils.tf_model_loader import fetch_pretrained_model
from pose_estimation.tf.src.models import *



POSE_ESTIMATION_MODEL_FNS = {
    'custom_models': (get_custom_model, {}),
    'st_movenet_lightning_a100_heatmaps': (get_st_movenet_lightning_heatmaps, {"alpha":1}),
    'st_movenet_lightning_heatmaps': (get_st_movenet_lightning_heatmaps, {}),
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
            cfg (dict): top level config

        Returns:
            keras.Model: The constructed model.
        """
        model_kwargs = prepare_kwargs_for_model(cfg)
        merged_kwargs = {**model_kwargs, **model_init_kwargs}
        model = model_fn(**merged_kwargs)
        if getattr(cfg.model, 'pretrained', False):
            try:
                pretrained_model = fetch_pretrained_model(cfg, exact_match=False)
                if not isinstance(pretrained_model, tf.keras.Model):
                    raise TypeError(
                        f"Expected a tf.keras.Model for pretrained weights, got {type(pretrained_model).__name__}."
                    )
                try:
                    model.set_weights(pretrained_model.get_weights())
                except ValueError:
                    # The pretrained model has another number of keypoints: keep the new output head
                    transferred, reinitialized = transfer_compatible_weights(model, pretrained_model)
                    print(f"[INFO] : The pretrained model has a different number of keypoints. {len(transferred)} layers were "
                          f"initialized with its weights, the output layers {reinitialized} are randomly initialized.")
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
        use_case='pose_estimation',
    )(build_model_fn)
    # Set a unique function name for clarity
    build_model_fn.__name__ = f'{model_name}_tf'
    return build_model_fn

# Register all models defined in TF_MODEL_FNS
for _model_name, (_model_fn, _model_kwargs) in POSE_ESTIMATION_MODEL_FNS.items():
    wrapper_fn = register_tf_model_wrapper(_model_fn, _model_name, **_model_kwargs)
    # Expose the wrapper in the module's global namespace
    globals()[wrapper_fn.__name__] = wrapper_fn
