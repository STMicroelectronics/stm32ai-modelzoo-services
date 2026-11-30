# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import torch
import torch.nn.functional as functional


def pitchyaw_to_vector(pitchyaw):
    """Convert pitch-yaw angles in radians to normalized 3D gaze vectors."""
    if not isinstance(pitchyaw, torch.Tensor):
        raise TypeError("pitchyaw must be a torch.Tensor")
    if pitchyaw.ndim == 0 or pitchyaw.shape[-1] != 2:
        raise ValueError(f"Expected pitchyaw shape (..., 2), got {tuple(pitchyaw.shape)}")

    pitch = pitchyaw[..., 0]
    yaw = pitchyaw[..., 1]
    vector = torch.stack(
        (
            -torch.cos(pitch) * torch.sin(yaw),
            -torch.sin(pitch),
            -torch.cos(pitch) * torch.cos(yaw),
        ),
        dim=-1,
    )
    return functional.normalize(vector, dim=-1)


def angular_error_deg(prediction, target, reduction="mean"):
    """Calculate angular gaze error in degrees from pitch-yaw tensors."""
    if not isinstance(prediction, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("prediction and target must be torch.Tensor instances")
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes must match, got {tuple(prediction.shape)} "
            f"and {tuple(target.shape)}"
        )

    prediction_vector = pitchyaw_to_vector(prediction)
    target_vector = pitchyaw_to_vector(target)
    cosine_similarity = torch.sum(prediction_vector * target_vector, dim=-1)
    angles = torch.rad2deg(torch.acos(torch.clamp(cosine_similarity, -1.0, 1.0)))

    if reduction == "none":
        return angles
    if reduction == "mean":
        return angles.mean()
    if reduction == "sum":
        return angles.sum()
    raise ValueError(f'Unsupported reduction "{reduction}"')


def geodesic_loss(prediction, target):
    """Deployment-script cosine/geodesic surrogate, not acos (stable gradients)."""
    prediction_vector = pitchyaw_to_vector(prediction)
    target_vector = pitchyaw_to_vector(target)
    cosine = torch.sum(prediction_vector * target_vector, dim=1).clamp(-1.0, 1.0)
    return (1.0 - cosine).mean()
