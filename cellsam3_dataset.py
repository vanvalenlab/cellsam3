"""
CellSAM3 Dataset wrapper for SAM3 trainer integration.

Wraps CompiledCellDataset to work with SAM3's TorchDataset infrastructure.
"""

from typing import Optional
from compiled_dataset import CompiledCellDataset, CompiledCellDatasetConfig


class CellSAM3Dataset:
    """
    Dataset wrapper for SAM3 trainer.

    This class follows SAM3's dataset interface and can be used with
    sam3.train.data.torch_dataset.TorchDataset.

    Usage in Hydra config:
        data:
            train:
                _target_: sam3.train.data.torch_dataset.TorchDataset
                dataset:
                    _target_: cellsam3_dataset.CellSAM3Dataset
                    data_dir: /data1/cellsam/compiled
                    split: train
                    text_prompt: wholecell
                shuffle: True
                batch_size: 2
                num_workers: 4
                collate_fn:
                    _target_: compiled_dataset.collate_fn
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        text_prompt: str = "wholecell",
        max_objects_per_image: int = 50,
        min_mask_area: int = 100,
        image_size: tuple = (1024, 1024),
        apply_augmentation: bool = False,
        augmentation_type: str = "simple",
        data_prefix: str = None,
        use_label_types: bool = False,
    ):
        """
        Initialize CellSAM3 dataset.

        Args:
            data_dir: Path to compiled data directory
            split: Dataset split ("train", "val", or "test")
            text_prompt: Text prompt for queries (fallback if use_label_types=False)
            max_objects_per_image: Maximum objects per image
            min_mask_area: Minimum mask area in pixels
            image_size: Image size (height, width)
            apply_augmentation: Whether to apply augmentation
            augmentation_type: Type of augmentation ("simple" or "advanced")
            data_prefix: Prefix for data files (e.g., "combined" -> combined_train_images.npy)
                        If None, uses text_prompt as prefix
            use_label_types: If True, load per-sample text prompts from label_types.npy
        """
        config = CompiledCellDatasetConfig(
            data_dir=data_dir,
            split=split,
            text_prompt=text_prompt,
            max_objects_per_image=max_objects_per_image,
            min_mask_area=min_mask_area,
            image_size=image_size,
            apply_augmentation=apply_augmentation,
            augmentation_type=augmentation_type,
            data_prefix=data_prefix,
            use_label_types=use_label_types,
        )

        self.dataset = CompiledCellDataset(config)
        self.text_prompt = text_prompt

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def get_loader(self, epoch: Optional[int] = None):
        """
        Get data loader for this epoch.

        SAM3's TorchDataset expects datasets to implement this method.
        For our static dataset, we just return self since the loader
        is created by TorchDataset.

        Args:
            epoch: Current epoch number (unused for static datasets)

        Returns:
            self (the dataset is the same across epochs)
        """
        # For static datasets, we don't need to do anything special
        # The TorchDataset wrapper will create the DataLoader
        return self


def get_cellsam3_collate_fn(with_seg_masks=True):
    """
    Get collate function for CellSAM3.

    Returns a collate function that wraps our compiled_dataset.collate_fn
    """
    from compiled_dataset import collate_fn as base_collate_fn

    def cellsam3_collate_fn(batch):
        """
        Collate function for CellSAM3 batches.

        Wraps the base collate_fn to match SAM3's expected format.
        """
        return base_collate_fn(batch)

    return cellsam3_collate_fn
