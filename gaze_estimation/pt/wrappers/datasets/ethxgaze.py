# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.dataset_registry import DATASET_WRAPPER_REGISTRY
from common.utils import LOGGER
from gaze_estimation.pt.src.datasets import prepare_kwargs_for_dataloader
from gaze_estimation.pt.src.datasets.ethxgaze import (
    create_training_dataset,
    create_validation_dataset,
    create_test_dataset,
    create_quantization_dataset,
    create_prediction_dataset,
)

__all__ = ["get_ethxgaze"]


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="ethxgaze",
    use_case="gaze_estimation",
)
def get_ethxgaze(cfg):
    args = prepare_kwargs_for_dataloader(cfg)
    train_loader = val_loader = test_loader = quant_loader = pred_loader = None

    args["data_dir"] = getattr(cfg.dataset, "data_dir", None)
    mode = getattr(cfg, "operation_mode", None)
    training = mode in (None, "training", "chain_tqe", "chain_tqeb")
    evaluation = mode in ("evaluation", "chain_eqe", "chain_eqeb", "chain_tqeb", "chain_tqe")
    quantization_cfg = getattr(cfg, "quantization", None)
    if quantization_cfg and (
        quantization_cfg.operating_mode in ("calib_dataset_search", "full_auto_w4w8a8", "full_auto_w8a8a16") or quantization_cfg.created_dataset_path
    ):
        evaluation = True
    quantization = mode in (None, "quantization", "chain_tqe", "chain_tqeb", "chain_eqe", "chain_eqeb", "chain_qb", "chain_qd")

    if training and args["data_dir"]:
        augmentation = getattr(cfg, "data_augmentation", None)
        augmentation_config = (
            getattr(augmentation, "config", None)
            if augmentation is not None
            else None
        )
        if augmentation_config is not None:
            args["augmentation_mode"] = augmentation_config.get(
                "augmentation_mode", "none"
            )
            args["degradation"] = augmentation_config.get("degradation", {})
            args["training_hflip_probability"] = float(
                augmentation_config.get("shared_hflip_probability", 0.0)
            )
        else:
            args["augmentation_mode"] = "none"
            args["degradation"] = {}
            args["training_hflip_probability"] = 0.0
        LOGGER.info(
            f"Loading training data from "
            f"{args['data_dir']}/{args.get('train_split', 'train')} -> ethxgaze"
        )
        train_loader = create_training_dataset(args)

        LOGGER.info(
            f"Loading validation data from "
            f"{args['data_dir']}/{args.get('val_split', 'val')} -> ethxgaze"
        )
        val_loader = create_validation_dataset(args)
    else:
        LOGGER.info("No path available for training and validation data")

    if evaluation:
        if not args["data_dir"]:
            raise ValueError("ETH-XGaze evaluation requires dataset.data_dir")

        args["test_split"] = getattr(cfg.dataset, "test_split", "test")
        args["reference_path"] = cfg.dataset.reference_path

        LOGGER.info(
            f"Loading test images from {args['data_dir']}/{args['test_split']} -> ethxgaze"
        )
        LOGGER.info(
            f"Loading test labels from {args['reference_path']} -> {cfg.dataset.test_split}"
        )
        test_loader = create_test_dataset(args)
    else:
        LOGGER.info("No path available for test data")

    if quantization:
        quant_loader = create_quantization_dataset(args)

    if getattr(cfg.dataset, "prediction_path", None):
        args["prediction_path"] = cfg.dataset.prediction_path
        LOGGER.info(f"Loading prediction data from {args['prediction_path']}")
        pred_loader = create_prediction_dataset(args)
    else:
        LOGGER.info("No path available for prediction data")

    return {
        "train": train_loader,
        "valid": val_loader,
        "test": test_loader,
        "quantization": quant_loader,
        "predict": pred_loader,
    }