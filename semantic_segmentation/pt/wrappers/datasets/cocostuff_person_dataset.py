# /*---------------------------------------------------------------------------------------------
#  * Dataloader wrapper for the binary person COCO-Stuff dataset.
#  *
#  * Registers `cocostuff_person`. The underlying builders pick the dataset class by
#  * `cfg.dataset.dataset_name` (via DATASET_FACTORY), so this reuses the generic
#  * COCO-Stuff dataloader assembly unchanged.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.dataset_registry import (
    DATASET_WRAPPER_REGISTRY,
)

from semantic_segmentation.pt.wrappers.datasets.cocostuff_dataset import (
    get_cocostuff_dataloaders,
)


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="cocostuff_person",
    use_case="semantic_segmentation",
)
def get_cocostuff_person_dataloaders(cfg):
    return get_cocostuff_dataloaders(cfg)
