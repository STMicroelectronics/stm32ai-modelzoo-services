# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from dataclasses import dataclass
from copy import deepcopy

from torch import nn
from tsai.models.FCN import FCN
from tsai.models.FCNPlus import FCNPlus
from tsai.models.InceptionTime import InceptionTime
from tsai.models.InceptionTimePlus import (
    InceptionTimePlus,
    InceptionTimePlus17x17,
    InceptionTimePlus32x32,
    InceptionTimePlus47x47,
    InceptionTimePlus62x62,
    InceptionTimeXLPlus,
    MultiInceptionTimePlus,
)
from tsai.models.MLP import MLP
from tsai.models.OmniScaleCNN import OmniScaleCNN
from tsai.models.ResCNN import ResCNN
from tsai.models.ResNet import ResNet
from tsai.models.ResNetPlus import ResNetPlus
from tsai.models.RNN import GRU, LSTM
from tsai.models.RNNPlus import GRUPlus, LSTMPlus
from tsai.models.RNN_FCN import LSTM_FCN
from tsai.models.TCN import TCN
from tsai.models.TST import TST
from tsai.models.XceptionTimePlus import XceptionTimePlus
from tsai.models.XCM import XCM
from tsai.models.XResNet1d import xresnet1d18, xresnet1d34, xresnet1d50, xresnet1d101, xresnet1d152
from tsai.models.XResNet1dPlus import (
    XResNet1dPlus,
    xresnet1d18plus,
    xresnet1d34plus,
    xresnet1d50plus,
    xresnet1d101plus,
    xresnet1d152plus,
)
from tsai.models.gMLP import gMLP

from time_series_regression.tsai_adapter.src.models.custom_models import SimpleCNN1dRegressor, DeepPMSM_CNN


@dataclass
class TsaiModelSpec:
    """Container describing a tsai-native model factory output.

    Attributes:
        arch: Callable/class used by `TSRegressor` to instantiate the model.
        arch_config: Dictionary of architecture keyword arguments.
        model_path: Optional path to a persisted model artifact.
    """

    arch: object
    arch_config: dict

_STANDARD_MODEL_SPECS = {
    "mlp": {
        "arch": MLP,
        "arch_config": {
            "layers": [500, 500, 500],
            "ps": [0.1, 0.2, 0.2],
            "act": nn.ReLU(inplace=True),
            "use_bn": False,
            "bn_final": False,
            "lin_first": False,
            "fc_dropout": 0.0,
            "y_range": None,
        },
    },
    "gmlp": {
        "arch": gMLP,
        "arch_config": {
            "patch_size": 1,
            "d_model": 256,
            "d_ffn": 512,
            "depth": 6,
        },
    },
    "fcn": {
        "arch": FCN,
        "arch_config": {
            "layers": [128, 256, 128],
            "kss": [7, 5, 3],
        },
    },
    "fcnplus": {
        "arch": FCNPlus,
        "arch_config": {
            "layers": [128, 256, 128],
            "kss": [7, 5, 3],
            "coord": False,
            "separable": False,
            "use_bn": False,
            "fc_dropout": 0.0,
            "zero_norm": False,
            "act": nn.ReLU,
            "act_kwargs": {},
            "residual": False,
        },
    },
    "rescnn": {
        "arch": ResCNN,
        "arch_config": {
            "coord": False,
            "separable": False,
            "zero_norm": False,
        },
    },
    "omniscalecnn": {
        "arch": OmniScaleCNN,
        "arch_config": {
            "layers": [8 * 128, 5 * 128 * 256 + 2 * 256 * 128],
        },
    },
    "resnet": {
        "arch": ResNet,
        "arch_config": {},
    },
    "resnetplus": {
        "arch": ResNetPlus,
        "arch_config": {
            "nf": 64,
            "sa": False,
            "se": None,
            "fc_dropout": 0.0,
            "concat_pool": False,
            "flatten": False,
            "ks": [7, 5, 3],
            "coord": False,
            "separable": False,
            "bn_1st": True,
            "zero_norm": False,
            "act": nn.ReLU,
            "act_kwargs": {},
        },
    },
    "inceptiontime": {
        "arch": InceptionTime,
        "arch_config": {
            "nf": 32,
            "ks": 40,
            "bottleneck": True,
            "residual": True,
            "depth": 6,
        },
    },
    "inceptiontimeplus": {
        "arch": InceptionTimePlus,
        "arch_config": {
            "nf": 32,
            "ks": 40,
            "bottleneck": True,
            "padding": "same",
            "coord": False,
            "separable": False,
            "dilation": 1,
            "stride": 1,
            "conv_dropout": 0.0,
            "sa": False,
            "norm": "Batch",
            "zero_norm": False,
            "bn_1st": True,
            "act": nn.ReLU,
            "residual": True,
            "depth": 6,
        },
    },
    "inceptiontimeplus17x17": {
        "arch": InceptionTimePlus17x17,
        "arch_config": {},
    },
    "inceptiontimeplus32x32": {
        "arch": InceptionTimePlus32x32,
        "arch_config": {},
    },
    "inceptiontimeplus47x47": {
        "arch": InceptionTimePlus47x47,
        "arch_config": {},
    },
    "inceptiontimeplus62x62": {
        "arch": InceptionTimePlus62x62,
        "arch_config": {},
    },
    "inceptiontimexlplus": {
        "arch": InceptionTimeXLPlus,
        "arch_config": {
            "nf": 64,
            "ks": 40,
            "bottleneck": True,
            "padding": "same",
            "coord": False,
            "separable": False,
            "dilation": 1,
            "stride": 1,
            "conv_dropout": 0.0,
            "sa": False,
            "norm": "Batch",
            "zero_norm": False,
            "bn_1st": True,
            "act": nn.ReLU,
            "residual": True,
            "depth": 12,
        },
    },
    "multiinceptiontimeplus": {
        "arch": MultiInceptionTimePlus,
        "arch_config": {
            "nf": 32,
            "depth": 6,
            "stoch_depth": 1.0,
            "flatten": False,
            "concat_pool": False,
            "fc_dropout": 0.0,
            "bn": False,
        },
    },
    "xceptiontimeplus": {
        "arch": XceptionTimePlus,
        "arch_config": {
            "nf": 16,
            "coord": False,
            "norm": "Batch",
            "concat_pool": False,
            "adaptive_size": 50,
        },
    },
    "tcn": {
        "arch": TCN,
        "arch_config": {
            "layers": 8 * [25],
            "ks": 7,
            "conv_dropout": 0.0,
            "fc_dropout": 0.0,
        },
    },
    "xresnet1dplus": {
        "arch": XResNet1dPlus,
        "arch_config": {
            "expansion": 4,
            "layers": [3, 4, 6, 3],
            "fc_dropout": 0.0,
            "stem_szs": (32, 32, 64),
            "widen": 1.0,
            "sa": False,
            "ks": 3,
            "stride": 2,
            "coord": False,
        },
    },
    "xresnet1d18": {
        "arch": xresnet1d18,
        "arch_config": {},
    },
    "xresnet1d34": {
        "arch": xresnet1d34,
        "arch_config": {},
    },
    "xresnet1d50": {
        "arch": xresnet1d50,
        "arch_config": {},
    },
    "xresnet1d101": {
        "arch": xresnet1d101,
        "arch_config": {},
    },
    "xresnet1d152": {
        "arch": xresnet1d152,
        "arch_config": {},
    },
    "xresnet1d18plus": {
        "arch": xresnet1d18plus,
        "arch_config": {
            "act": nn.ReLU,
            "fc_dropout": 0.0,
            "stem_szs": (32, 32, 64),
            "widen": 1.0,
            "sa": False,
            "ks": 3,
            "stride": 2,
            "coord": False,
            "block_szs_base": (64, 128, 256, 512),
        },
    },
    "xresnet1d34plus": {
        "arch": xresnet1d34plus,
        "arch_config": {
            "act": nn.ReLU,
            "fc_dropout": 0.0,
            "stem_szs": (32, 32, 64),
            "widen": 1.0,
            "sa": False,
            "ks": 3,
            "stride": 2,
            "coord": False,
            "block_szs_base": (64, 128, 256, 512),
        },
    },
    "xresnet1d50plus": {
        "arch": xresnet1d50plus,
        "arch_config": {
            "act": nn.ReLU,
            "fc_dropout": 0.0,
            "stem_szs": (32, 32, 64),
            "widen": 1.0,
            "sa": False,
            "ks": 3,
            "stride": 2,
            "coord": False,
            "block_szs_base": (64, 128, 256, 512),
        },
    },
    "xresnet1d101plus": {
        "arch": xresnet1d101plus,
        "arch_config": {
            "act": nn.ReLU,
            "fc_dropout": 0.0,
            "stem_szs": (32, 32, 64),
            "widen": 1.0,
            "sa": False,
            "ks": 3,
            "stride": 2,
            "coord": False,
            "block_szs_base": (64, 128, 256, 512),
        },
    },
    "xresnet1d152plus": {
        "arch": xresnet1d152plus,
        "arch_config": {
            "act": nn.ReLU,
            "fc_dropout": 0.0,
            "stem_szs": (32, 32, 64),
            "widen": 1.0,
            "sa": False,
            "ks": 3,
            "stride": 2,
            "coord": False,
            "block_szs_base": (64, 128, 256, 512),
        },
    },
    "xcm": {
        "arch": XCM,
        "arch_config": {
            "nf": 64,
            "fc_dropout": 0.1,
            "bn": True,
        },
    },
    "tst": {
        "arch": TST,
        "arch_config": {
            "d_model": 128,
            "n_heads": 8,
            "d_ff": 256,
            "n_layers": 3,
            "dropout": 0.1,
            "fc_dropout": 0.1,
        },
    },
    "lstm": {
        "arch": LSTM,
        "arch_config": {
            "hidden_size": 128,
            "n_layers": 2,
            "rnn_dropout": 0.1,
            "bidirectional": False,
            "fc_dropout": 0.1,
        },
    },
    "gru": {
        "arch": GRU,
        "arch_config": {
            "hidden_size": 128,
            "n_layers": 2,
            "rnn_dropout": 0.1,
            "bidirectional": False,
            "fc_dropout": 0.1,
        },
    },
    "lstmplus": {
        "arch": LSTMPlus,
        "arch_config": {
            "hidden_size": [128],
            "n_layers": 2,
            "rnn_dropout": 0.1,
            "bidirectional": False,
            "fc_dropout": 0.1,
            "last_step": True,
            "bn": False,
        },
    },
    "gruplus": {
        "arch": GRUPlus,
        "arch_config": {
            "hidden_size": [128],
            "n_layers": 2,
            "rnn_dropout": 0.1,
            "bidirectional": False,
            "fc_dropout": 0.1,
            "last_step": True,
            "bn": False,
        },
    },
    "lstm_fcn": {
        "arch": LSTM_FCN,
        "arch_config": {
            "hidden_size": 128,
            "rnn_layers": 2,
            "fc_dropout": 0.1,
            "rnn_dropout": 0.5,
            "shuffle": False,
        },
    },
}

# Model zoo variants: LUT from the full model_name (zoo naming convention) to the tsai
# base architecture and the arch_config overrides that define the variant.
_MODEL_VARIANTS = {
    "fcnplusres": {
        "base": "fcnplus",
        "arch_config": {
            "layers": [128, 256, 128],
            "kss": [7, 5, 3],
            "separable": True,
            "residual": True,
            "use_bn": True,
            "fc_dropout": 0.1,
        },
    },
    "fcnplusres64": {
        "base": "fcnplus",
        "arch_config": {
            "layers": [64, 128, 64],
            "kss": [7, 5, 3],
            "separable": False,
            "residual": True,
            "use_bn": True,
            "fc_dropout": 0.25,
        },
    },
    "inceptiontime16": {
        "base": "inceptiontime",
        "arch_config": {
            "nf": 16,
            "ks": 20,
            "bottleneck": True,
            "residual": True,
            "depth": 6,
        },
    },
}

for _variant_name, _variant in _MODEL_VARIANTS.items():
    _base_spec = _STANDARD_MODEL_SPECS[_variant["base"]]
    _STANDARD_MODEL_SPECS[_variant_name] = {
        "arch": _base_spec["arch"],
        "arch_config": {**_base_spec["arch_config"], **_variant["arch_config"]},
    }

# -----------------------------------------------------------------------
# Custom architectures — add new models below this line.
# See docs/tuto/how_to_add_a_model.md for instructions.
# -----------------------------------------------------------------------
_CUSTOM_MODEL_SPECS = {
    "simplecnn1d": {
        "arch": SimpleCNN1dRegressor,
        "arch_config": {
            "nf": 64,
            "ks": 7,
            "depth": 3,
            "fc_dropout": 0.0,
        },
    },
    "deeppmsm_cnn": {
        "arch": DeepPMSM_CNN,
        "arch_config": {
            "nf": 126,         # filters found by BayesOpt in the published paper
            "ks": 2,           # kernel_size=2 (exact match to deep-pmsm)
            "fc_dropout": 0.0, # no dropout in the published best model
        },
    },
}

_MODEL_SPECS = {**_STANDARD_MODEL_SPECS, **_CUSTOM_MODEL_SPECS}


def _merge_arch_params(base: dict, overrides) -> dict:
    """Merge model architecture overrides into defaults.

    Args:
        base: Default architecture arguments.
        overrides: Optional user-defined overrides from `cfg.model.arch_params`.

    Returns:
        dict: Final architecture argument map used to instantiate the model.
    """

    merged = deepcopy(base)
    if not overrides:
        return merged
    for key, value in dict(overrides).items():
        merged[key] = value
    return merged


def _build_spec(cfg) -> TsaiModelSpec:
    """Build a `TsaiModelSpec` from configuration.

    Args:
        cfg: Parsed runtime configuration object. Uses `cfg.model.model_name` and
            optional `cfg.model.arch_params`.

    Returns:
        TsaiModelSpec: Ready-to-use architecture specification for tsai training/evaluation.
    """

    model_name = cfg.model.model_name.lower()
    spec = _MODEL_SPECS[model_name]
    arch_config = _merge_arch_params(spec["arch_config"], getattr(cfg.model, "arch_params", None))
    return TsaiModelSpec(arch=spec["arch"], arch_config=arch_config)
