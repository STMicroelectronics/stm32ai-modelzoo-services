# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.model_registry import MODEL_WRAPPER_REGISTRY
from gaze_estimation.pt.src.models import (
    GazeMobileNetV2,
    STResNetMicro,
    STResNetNano,
    STResNetTiny,
)
from gaze_estimation.pt.wrappers.models.utils import load_checkpoint_ge
from gaze_estimation.pt.wrappers.models.checkpoints import MODEL_CHECKPOINTS

__all__ = []

MODEL_FNS = {
    "mobilenetv2_w035_pt": (GazeMobileNetV2, {"width_mult": 0.35}),
    "st_resnetmicro_actrelu_pt": (STResNetMicro, {}),
    "st_resnetnano_actrelu_pt": (STResNetNano, {}),
    "st_resnettiny_actrelu_pt": (STResNetTiny, {}),
}

def register_model_wrapper(model_fn, model_name, **model_init_kwargs):
    def get_model(cfg):
        init_kwargs = dict(model_init_kwargs)
        if model_fn is GazeMobileNetV2:
            init_kwargs.update(
                dropout=getattr(cfg.model, "dropout", 0.1),
                input_size=cfg.model.input_shape[-1],
            )
        model = model_fn(num_classes=2, **init_kwargs)
        # The trainer restores model/optimizer state on resume; initialization
        # must not require the original pretrained checkpoint to still exist.
        resume_training_from = getattr(
            getattr(cfg, "training", None), "resume_training_from", None,
        )
        if cfg.model.pretrained and not resume_training_from:
            model = load_checkpoint_ge(model, cfg)
        return model

    get_model = MODEL_WRAPPER_REGISTRY.register(
        framework="torch",
        model_name=model_name,
        use_case="gaze_estimation",
        has_checkpoint=any(k.startswith(model_name) for k in MODEL_CHECKPOINTS),
    )(get_model)

    get_model.__name__ = f"{model_name}"
    return get_model


for _model_name, (_model_fn, _model_kwargs) in MODEL_FNS.items():
    globals()[_model_name] = register_model_wrapper(_model_fn, _model_name, **_model_kwargs)
    __all__.append(_model_name)