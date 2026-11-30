# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torchvision.models import MobileNetV2 as TorchvisionMobileNetV2


__all__ = ["GazeMobileNetV2", "MobileNetV2"]


class MobileNetV2(TorchvisionMobileNetV2):
    """Torchvision backbone with gaze-service defaults and native checkpoint names.

    Using the same definition as the model-zoo ImageNet checkpoints avoids
    layer-name conversion. The final projection lives in features, and the
    classifier is torchvision's Dropout/Linear sequence.
    """

    def __init__(self, num_classes=2, width_mult=0.35):
        super().__init__(num_classes=num_classes, width_mult=width_mult)
        self.num_classes = num_classes
        self.width_mult = width_mult


class GazeMobileNetV2(nn.Module):
    """MobileNetV2 backbone with the gaze regression head."""

    def __init__(
        self,
        num_classes=2,
        width_mult=0.35,
        dropout=0.1,
        input_size=224,
    ):
        super().__init__()
        if num_classes != 2:
            raise ValueError(
                f"GazeMobileNetV2 predicts pitch and yaw, so num_classes must be 2, got {num_classes}"
            )
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout must be between 0 and 1, got {dropout}")

        self.num_classes = num_classes
        self.alpha = width_mult
        self.input_size = input_size
        self.backbone_name = "mobilenet_v2"

        self.net = MobileNetV2(num_classes=1000, width_mult=width_mult)
        self.feature_extractor = self.net.features
        self.feat_dim = self.net.last_channel

        self.regressor = nn.Sequential(
            nn.Linear(self.feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, inputs, return_features=False):
        features = self.feature_extractor(inputs)
        features = functional.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)
        pooled_features = features

        predictions = self.regressor(features)
        if return_features:
            return predictions, pooled_features
        return predictions