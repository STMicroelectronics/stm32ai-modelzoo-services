# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.trainer_registry import TRAINER_WRAPPER_REGISTRY
from time_series_classification.tsai_adapter.src.training.tsai_classifier_trainer import TsaiClassifierTrainer

__all__ = ["TsaiClassifierTrainer"]

TRAINER_WRAPPER_REGISTRY.register(
    trainer_name="tsai_classifier_trainer",
    framework="torch",
    use_case="time_series_classification",
)(TsaiClassifierTrainer)
