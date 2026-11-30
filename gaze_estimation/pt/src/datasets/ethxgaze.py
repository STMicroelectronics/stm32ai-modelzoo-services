# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import json
import os
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from common.utils import LOGGER
from .augmentations import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    get_ethxgaze_transforms,
    _resolve_image_size,
)
from .dataset_utils import create_loader


class ETHXGazeDataset(Dataset):
    """
    ETH-XGaze dataset reader for preprocessed HDF5 files.

    Supports:
    - labeled files: contain "face_gaze"
    - unlabeled files: may omit "face_gaze" and export labels from reference_path

    Expected layout:
        root/
            train/
            val/
            test/ OR test_person_specific/
    """

    def __init__(
        self,
        root,
        split="train",
        transform=None,
        use_head_pose=False,
        return_metadata=False,
        subject_files=None,
        is_load_label=None,
        reference_path=None,
        training_hflip_probability=0.0,
        unwrap_transform_metadata=False,
    ):
        super().__init__()

        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.use_head_pose = use_head_pose
        self.return_metadata = return_metadata
        self.is_load_label = is_load_label
        self.reference_path = Path(reference_path) if reference_path else None
        self.evaluation_protocol = {
                                    "test": "within",
                                    "test_person_specific": "person_specific",
                                }.get(split)
        self.training_hflip_probability = float(training_hflip_probability)
        if not 0.0 <= self.training_hflip_probability <= 1.0:
            raise ValueError("The training_hflip_probability must be a float in [0, 1]")
        self.unwrap_transform_metadata = unwrap_transform_metadata

        self.split_root = self.root / split
        if not self.split_root.exists():
            raise FileNotFoundError(f"Split folder not found: {self.split_root}")
        if not self.split_root.is_dir():
            raise NotADirectoryError(f"Split path is not a folder: {self.split_root}")

        all_files = sorted(self.split_root.glob("*.h5"))
        self.files = self._select_files(all_files, subject_files)

        if len(self.files) == 0:
            raise ValueError(f"No HDF5 files found for split={split} in {self.split_root}")

        self._h5_handles = {}
        self._handle_pid = os.getpid()
        self.index_map = []
        gaze_presence = []
        head_pose_presence = []
        file_sample_counts = {}

        for fp in self.files:
            with h5py.File(fp, "r") as f:
                if "face_patch" not in f:
                    raise KeyError(f'Missing required key "face_patch" in file: {fp}')
                face_patch = f["face_patch"]
                if face_patch.ndim != 4 or face_patch.shape[-1] != 3:
                    raise ValueError(
                        f'Expected "face_patch" to have shape (N, H, W, 3) in {fp}, '
                        f"got {face_patch.shape}"
                    )
                n = face_patch.shape[0]
                file_sample_counts[fp.name] = n
                gaze_presence.append("face_gaze" in f)
                head_pose_presence.append("face_head_pose" in f)
                self._validate_sample_counts(f, fp, n)

        if len(set(gaze_presence)) != 1:
            raise ValueError(f'Inconsistent presence of "face_gaze" across split={split}')
        if len(set(head_pose_presence)) != 1:
            raise ValueError(f'Inconsistent presence of "face_head_pose" across split={split}')

        with h5py.File(self.files[0], "r") as f:
            self.available_keys = set(f.keys())

        self.has_gaze = gaze_presence[0]
        self.has_head_pose = head_pose_presence[0]

        if self.training_hflip_probability > 0 and not self.is_load_label:
            raise ValueError("Training horizontal flips require gaze labels")
        if self.training_hflip_probability > 0 and self.use_head_pose:
            raise ValueError(
                "Training horizontal flips with use_head_pose require a matching "
                "head-pose label transform; disable the flip or implement that transform."
            )

        external_labels_by_file = self._load_external_labels(file_sample_counts)


        if self.evaluation_protocol == "person_specific":
            # Only indexed rows have reference labels. Omit unlabeled HDF5 rows.
            for fp in self.files:
                labels_by_row = external_labels_by_file[fp.name]
                for row_index in sorted(labels_by_row):
                    self.index_map.append(
                        (str(fp), row_index, labels_by_row[row_index])
                    )
        elif self.evaluation_protocol == "within":
            # Labels are consumed in file order, then HDF5 row order.
            within_labels = external_labels_by_file["__within__"]
            label_index = 0

            for fp in self.files:
                n = file_sample_counts[fp.name]
                for row_index in range(n):
                    self.index_map.append(
                        (str(fp), row_index, within_labels[label_index])
                    )
                    label_index += 1

            if label_index != len(within_labels):
                raise ValueError(
                    "Within-reference label count does not match the number "
                    f"of test HDF5 samples: {len(within_labels)} labels for "
                    f"{label_index} samples"
                )
        else:
            # Training/validation datasets use labels stored in their HDF5 files.
            for fp in self.files:
                n = file_sample_counts[fp.name]
                self.index_map.extend(
                    (str(fp), row_index, None)
                    for row_index in range(n)
                )

        if not self.index_map:
            raise ValueError(f"No samples found for split={split} in {self.split_root}")

        self.is_load_label = (
            self.has_gaze
            or self.evaluation_protocol in ("within", "person_specific")
            if is_load_label is None
            else bool(is_load_label)
        )

        if self.is_load_label and not self.has_gaze and self.evaluation_protocol is None:
            raise ValueError(
                f'Labels requested for split={split}, but files have no "face_gaze" '
                "and no external reference labels were configured."
            )

        if self.use_head_pose and not self.has_head_pose:
            raise ValueError(
                f'Head pose requested, but split={split} has no "face_head_pose" data'
            )

        with h5py.File(self.files[0], "r") as f:
            self.available_keys = set(f.keys())

    def _select_files(self, all_files, subject_files):
        if subject_files is None:
            split_file = self.root / "train_test_split.json"
            if split_file.is_file():
                with split_file.open("r", encoding="utf-8") as file:
                    split_definition = json.load(file)
                subject_files = split_definition.get(self.split)

        if subject_files is None:
            return all_files
        if isinstance(subject_files, (str, os.PathLike)):
            subject_files = [subject_files]

        requested_names = [Path(file).name for file in subject_files]
        if len(requested_names) != len(set(requested_names)):
            raise ValueError(f"Duplicate subject files requested for split={self.split}")

        files_by_name = {file.name: file for file in all_files}
        missing_files = [name for name in requested_names if name not in files_by_name]
        if missing_files:
            missing = ", ".join(missing_files)
            raise FileNotFoundError(f"Subject files not found in {self.split_root}: {missing}")
        return [files_by_name[name] for name in requested_names]

    def _load_external_labels(self, file_sample_counts):
        """Return reference labels keyed by HDF5 file and row, or within order."""
        if self.evaluation_protocol is None:
            return {}

        if self.reference_path is None:
            raise ValueError(
                "External ETH-XGaze test labels require reference_path."
            )

        if self.evaluation_protocol == "within":
            path = (
                self.reference_path
                / "evaluation_test_set_within_dataset_setting"
                / "ref"
                / "reference_within"
                / "within_test_labels.txt"
            )
            if not path.is_file():
                raise FileNotFoundError(f"Within reference file not found: {path}")

            labels = np.loadtxt(path, delimiter=",", dtype=np.float32)
            labels = np.atleast_2d(labels)

            if labels.ndim != 2 or labels.shape[1] != 2:
                raise ValueError(
                    f"Expected two comma-separated gaze values per row in {path}; "
                    f"got shape {labels.shape}"
                )
            if not np.isfinite(labels).all():
                raise ValueError(f"Non-finite gaze labels found in {path}")

            expected = sum(file_sample_counts.values())
            if len(labels) != expected:
                raise ValueError(
                    f"Within reference has {len(labels)} rows, but the selected "
                    f"HDF5 files contain {expected} samples."
                )

            return {"__within__": labels}

        if self.evaluation_protocol == "person_specific":
            reference_dir = (
                self.reference_path
                / "evaluation_test_set_person_specific_setting"
                / "ref"
                / "reference_specific"
            )
            if not reference_dir.is_dir():
                raise FileNotFoundError(
                    f"Person-specific reference directory not found: {reference_dir}"
                )

            labels_by_file = {}

            for filename, sample_count in file_sample_counts.items():
                subject = Path(filename).stem
                path = reference_dir / f"{subject}_test.txt"

                if not path.is_file():
                    raise FileNotFoundError(
                        f"Person-specific reference for {filename} not found: {path}"
                    )

                rows = np.loadtxt(path, dtype=np.float64)
                rows = np.atleast_2d(rows)

                if rows.ndim != 2 or rows.shape[1] != 3:
                    raise ValueError(
                        f"Expected index, pitch, yaw columns in {path}; "
                        f"got shape {rows.shape}"
                    )
                if not np.isfinite(rows).all():
                    raise ValueError(f"Non-finite reference values found in {path}")

                indices_float = rows[:, 0]
                indices = indices_float.astype(np.int64)

                if not np.array_equal(indices_float, indices):
                    raise ValueError(f"Non-integer row index found in {path}")
                if len(np.unique(indices)) != len(indices):
                    raise ValueError(f"Duplicate row indices found in {path}")
                if np.any(indices < 0) or np.any(indices >= sample_count):
                    raise ValueError(
                        f"Reference row index out of bounds in {path}; "
                        f"HDF5 has {sample_count} rows"
                    )

                labels_by_file[filename] = {
                    int(index): np.asarray(gaze, dtype=np.float32)
                    for index, gaze in zip(indices, rows[:, 1:3])
                }

            return labels_by_file

        raise ValueError(
            "evaluation_protocol must be 'within' or 'person_specific'."
        )

    @staticmethod
    def _validate_sample_counts(h5_file, file_path, expected_count):
        for key in ("face_gaze", "face_head_pose", "cam_index", "frame_index"):
            if key in h5_file and h5_file[key].shape[0] != expected_count:
                raise ValueError(
                    f'Expected "{key}" to contain {expected_count} samples in {file_path}, '
                    f"got {h5_file[key].shape[0]}"
                )

    def __len__(self):
        return len(self.index_map)

    def _get_h5(self, fp):
        current_pid = os.getpid()
        if self._handle_pid != current_pid:
            self.close()
            self._handle_pid = current_pid
        if fp not in self._h5_handles:
            self._h5_handles[fp] = h5py.File(fp, "r", swmr=True)
        return self._h5_handles[fp]

    @staticmethod
    def _bgr_to_rgb(img):
        return img[:, :, ::-1].copy()

    def __getitem__(self, idx):
        fp, i, external_gaze = self.index_map[idx]
        f = self._get_h5(fp)

        gaze = None
        if self.is_load_label:
            if external_gaze is not None:
                gaze = np.asarray(external_gaze, dtype=np.float32).copy()
            elif self.has_gaze:
                gaze = np.asarray(f["face_gaze"][i], dtype=np.float32).copy()
            else:
                raise ValueError(
                    f"No gaze label is available for {Path(fp).name}, row {i}"
                )

        image = f["face_patch"][i]   # HWC, uint8, BGR
        image = self._bgr_to_rgb(image)
        image = Image.fromarray(image)

        did_hflip = (
            gaze is not None
            and self.training_hflip_probability > 0.0
            and random.random() < self.training_hflip_probability
        )

        if did_hflip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        if self.transform is not None:
            transformed = self.transform(image)

            if self.unwrap_transform_metadata and isinstance(transformed, tuple):
                if len(transformed) != 2:
                    raise ValueError(
                        "Expected training transform to return (image, metadata)"
                    )
                image = transformed[0]
            else:
                image = transformed
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        sample = {
            "image": image,
            "subject": Path(fp).stem,
            "cam_index": int(f["cam_index"][i][0]) if "cam_index" in f else -1,
            "frame_index": int(f["frame_index"][i][0]) if "frame_index" in f else -1,
        }

        if self.has_head_pose:
            sample["head_pose"] = torch.from_numpy(
                np.asarray(f["face_head_pose"][i], dtype=np.float32)
            )

        if did_hflip:
            gaze[1] *= -1.0  # yaw

        if self.is_load_label:
            sample["gaze"] = torch.as_tensor(gaze, dtype=torch.float32)

        if self.return_metadata:
            return sample

        if self.is_load_label:
            if self.use_head_pose:
                return sample["image"], sample["head_pose"], sample["gaze"]
            return sample["image"], sample["gaze"]
        if self.use_head_pose:
            return sample["image"], sample["head_pose"]
        return sample["image"]

    def close(self):
        for handle in getattr(self, "_h5_handles", {}).values():
            try:
                handle.close()
            except Exception:
                pass
        if hasattr(self, "_h5_handles"):
            self._h5_handles.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5_handles"] = {}
        state["_handle_pid"] = None
        return state

    def __del__(self):
        self.close()


class PredictionImageDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.files = sorted([
            p for p in self.root.rglob("*")
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        ])
        if len(self.files) == 0:
            raise ValueError(f"No image files found in prediction path: {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.files[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img


def _build_train_transforms(args):
    mode = str(args.get("augmentation_mode", "none")).lower()

    if mode == "deployment":
        from .augmentations.gaze_degradation import (
            GazeDegradationConfig,
            GazeDegradationTransform,
        )

        settings = dict(args.get("degradation", {}))
        resolved_size = _resolve_image_size(args["img_size"])
        if isinstance(resolved_size, (tuple, list)):
            if len(resolved_size) != 2 or resolved_size[0] != resolved_size[1]:
                raise ValueError(
                    f"Deployment degradation requires square input, got {resolved_size}"
                )
            gaze_input_size = int(resolved_size[-1])
        else:
            gaze_input_size = int(resolved_size)

        settings = dict(args.get("degradation", {}))
        settings["gaze_input_size"] = gaze_input_size

        config = GazeDegradationConfig(**settings)
        return GazeDegradationTransform(
            config,
            mean=args["mean"] or IMAGENET_DEFAULT_MEAN,
            std=args["std"] or IMAGENET_DEFAULT_STD,
        )

    train_tfms, _ = get_ethxgaze_transforms(
        args["img_size"],
        mean=args["mean"] or IMAGENET_DEFAULT_MEAN,
        std=args["std"] or IMAGENET_DEFAULT_STD,
        augmentation_mode=mode,
        color_jitter=args["color_jitter"],
        blur_prob=args.get("blur_prob", 0.2),
    )
    return train_tfms


def _build_eval_transforms(args):
    _, eval_tfms = get_ethxgaze_transforms(
        args["img_size"],
        mean=args["mean"] or IMAGENET_DEFAULT_MEAN,
        std=args["std"] or IMAGENET_DEFAULT_STD,
    )
    return eval_tfms


def create_training_dataset(args):
    data_root = args["data_dir"]
    train_tfms = _build_train_transforms(args)

    dataset_train = ETHXGazeDataset(
        root=data_root,
        split=args.get("train_split", "train"),
        transform=args.get("train_transforms", train_tfms),
        use_head_pose=args["use_head_pose"],
        training_hflip_probability=args.get("shared_hflip_probability", 0.0),
        unwrap_transform_metadata=True,
    )

    train_loader = create_loader(
        dataset_train,
        batch_size=args["batch_size"],
        is_training=True,
        num_workers=args["num_workers"],
        distributed=args["distributed"],
        pin_memory=args["pin_memory"],
        use_multi_epochs_loader=args["use_multi_epochs_loader"],
        worker_seeding=args["worker_seeding"],
    )
    return train_loader


def create_validation_dataset(args):
    data_root = args["data_dir"]
    eval_tfms = _build_eval_transforms(args)

    dataset_val = ETHXGazeDataset(
        root=data_root,
        split=args.get("val_split", "val"),
        transform=args.get("val_transforms", eval_tfms),
        use_head_pose=args["use_head_pose"],
    )

    val_loader = create_loader(
        dataset_val,
        batch_size=args.get("test_batch_size", args["batch_size"]),
        is_training=False,
        num_workers=args["num_workers"],
        distributed=args["distributed"],
        pin_memory=args["pin_memory"],
    )
    return val_loader


def create_test_dataset(args):
    eval_tfms = _build_eval_transforms(args)

    dataset_test = ETHXGazeDataset(
        root=args["data_dir"],
        split=args["test_split"],
        transform=args.get("test_transforms", eval_tfms),
        reference_path=args["reference_path"],
        use_head_pose=args["use_head_pose"],
        is_load_label=True,
    )

    test_loader = create_loader(
        dataset_test,
        batch_size=args.get("test_batch_size", args["batch_size"]),
        is_training=False,
        num_workers=args["num_workers"],
        distributed=args["distributed"],
        pin_memory=args["pin_memory"],
    )
    return test_loader


def create_quantization_dataset(args):
    if args.get('train_split', 'train') in ('test', 'test_person_specific'):
        raise ValueError('Official test splits cannot be used for calibration; use the training split')
    if args.get("quantization_path"):
        data_path = args["quantization_path"]
        LOGGER.info(f"Loading quantization HDF5 data from: {data_path}")
    elif args.get("data_dir"):
        LOGGER.info(f"Loading quantization data from training data at: {args['data_dir']}")
        data_path = args["data_dir"]
    else:
        LOGGER.info("No path available for quantization data")
        return None

    eval_tfms = _build_eval_transforms(args)
    calibration_dataset = ETHXGazeDataset(
        root=data_path,
        split=args.get("train_split", "train"),
        transform=args.get("quantization_transforms", eval_tfms),
        use_head_pose=False,
        is_load_label=False,
    )

    quantization_split = args.get("quantization_split", 1.0)
    if not 0 < quantization_split <= 1:
        raise ValueError("dataset.quantization_split must be > 0 and <= 1")
    if quantization_split == 1.0:
        LOGGER.info("100 percent data is being used for quantization")

    num_quant_samples = max(1, int(len(calibration_dataset) * quantization_split))
    max_samples = args.get("quantization_max_samples")
    if max_samples is not None:
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
            raise ValueError('dataset.quantization_max_samples must be a positive integer')
        num_quant_samples = min(num_quant_samples, max_samples)
    quant_indices = random.Random(args.get("seed", 123)).sample(
        range(len(calibration_dataset)), min(num_quant_samples, len(calibration_dataset))
    )
    quant_subset = Subset(calibration_dataset, quant_indices)

    quant_loader = DataLoader(
        quant_subset,
        batch_size=1,
        shuffle=False,
        num_workers=args["num_workers"],
        pin_memory=args["pin_memory"],
    )
    return quant_loader


def create_prediction_dataset(args):
    eval_tfms = _build_eval_transforms(args)
    dataset_pred = PredictionImageDataset(args["prediction_path"], eval_tfms)

    pred_loader = DataLoader(
        dataset_pred,
        batch_size=1,
        shuffle=False,
        num_workers=args["num_workers"],
        pin_memory=args["pin_memory"],
    )
    return pred_loader