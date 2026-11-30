# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.dataset_registry import (
    DATASET_WRAPPER_REGISTRY,
)

from semantic_segmentation.pt.src.dataloaders.segmentation_dataloader import (
    build_train_dataloader,
    build_validation_dataloader,
    build_test_dataloader,
    build_quantization_dataloader,
    build_prediction_dataloader,
)

def get_dataloader_type_dict(cfg): 
    train = test = valid = quantization = predict = False
    if getattr(cfg.dataset, "train_annotations_path", None) and getattr(cfg.dataset, "train_images_path", None):
        train = True
    if getattr(cfg.dataset, "val_annotations_path", None) and getattr(cfg.dataset, "val_images_path", None):
        valid = True
    if getattr(cfg.dataset, "test_annotations_path", None) and getattr(cfg.dataset, "test_images_path", None):
        test = True
    if getattr(cfg.dataset, "quantization_path", None) or train:
        quantization = True
    if getattr(cfg.dataset, "prediction_path", None):
        predict = True
    
    return {
        "train": train,
        "valid": valid,  
        "test": test,   
        "quantization": quantization,
        "predict": predict,
    }

@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="cocostuff",
    use_case="semantic_segmentation",
)
def get_cocostuff_dataloaders(cfg):

    loader_types = get_dataloader_type_dict(cfg)

    train_loader = None
    val_loader = None
    test_loader = None
    quant_loader = None
    pred_loader = None
    if loader_types["train"]:
        train_loader = build_train_dataloader(cfg)

    if loader_types["valid"]:
        val_loader = build_validation_dataloader(cfg)

    if loader_types["test"]:
        test_loader = build_test_dataloader(cfg)

    elif loader_types["valid"]:
        test_loader = build_validation_dataloader(cfg)

    if loader_types["quantization"]:
        quant_loader = build_quantization_dataloader(cfg)

    if loader_types["predict"]:
        pred_loader = build_prediction_dataloader(cfg)

    return {
        "train": train_loader,
        "valid": val_loader,
        "test": test_loader,
        "quantization": quant_loader,
        "predict": pred_loader,
    }


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="custom",
    use_case="semantic_segmentation",
)
def get_custom_dataloaders(cfg):
    return get_cocostuff_dataloaders(cfg)