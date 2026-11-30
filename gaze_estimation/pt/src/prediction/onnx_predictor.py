# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import csv
import math
import os
from pathlib import Path

import cv2
import numpy as np
from tabulate import tabulate

from common.utils import (
    LOGGER,
    ai_interp_input_quant,
    ai_interp_outputs_dequant,
    ai_runner_interp,
)


SUPPORTED_TARGETS = {"host", "stedgeai_host", "stedgeai_n6", "stedgeai_h7p"}


def pitchyaw_to_vector(pitchyaw):
    """Convert ``[..., pitch, yaw]`` angles in radians to unit gaze vectors."""
    angles = np.asarray(pitchyaw, dtype=np.float32)
    if angles.ndim == 1:
        angles = angles[None, :]
    if angles.ndim != 2 or angles.shape[1] != 2:
        raise ValueError(f"Expected pitch/yaw shape (N, 2), got {angles.shape}")

    pitch = angles[:, 0]
    yaw = angles[:, 1]
    vectors = np.stack(
        (
            -np.cos(pitch) * np.sin(yaw),
            -np.sin(pitch),
            -np.cos(pitch) * np.cos(yaw),
        ),
        axis=1,
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float32).eps)


class ONNXModelPredictor:
    """Predict pitch and yaw from previously cropped face images."""

    def __init__(self, cfg, model, dataloaders):
        if not dataloaders or dataloaders.get("predict") is None:
            raise ValueError("A prediction dataloader is required")

        self.cfg = cfg
        self.model = model
        self.predict_ds = dataloaders["predict"]
        prediction_cfg = getattr(cfg, "prediction", None)
        self.target = getattr(prediction_cfg, "target", "host").lower()
        if self.target not in SUPPORTED_TARGETS:
            raise ValueError(
                f'Unsupported prediction target "{self.target}". '
                f"Expected one of: {', '.join(sorted(SUPPORTED_TARGETS))}"
            )

        self.input_chpos = getattr(prediction_cfg, "input_chpos", "chlast").lower()
        if self.input_chpos not in {"chfirst", "chlast"}:
            raise ValueError("prediction.input_chpos must be 'chfirst' or 'chlast'")

        self.prediction_result_dir = Path(cfg.output_dir) / "predictions"
        self.prediction_result_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.prediction_result_dir / "gaze_predictions.csv"
        self.results = []
        general_cfg = getattr(cfg, "general", None)
        self.display_figures = bool(getattr(general_cfg, "display_figures", False))

        model_path = getattr(model, "model_path", None)
        self.model_name = Path(model_path).name if model_path else "gaze_model.onnx"
        self.ai_runner_interpreter = ai_runner_interp(self.target, self.model_name)

    @staticmethod
    def _to_numpy(images):
        if hasattr(images, "detach"):
            images = images.detach()
        if hasattr(images, "cpu"):
            images = images.cpu()
        if hasattr(images, "numpy"):
            images = images.numpy()

        images = np.asarray(images, dtype=np.float32)
        if images.ndim == 3:
            images = images[None, ...]
        if images.ndim != 4:
            raise ValueError(f"Expected a four-dimensional image batch, got {images.shape}")
        return images

    @staticmethod
    def _contains_paths(value):
        if isinstance(value, (str, bytes, os.PathLike)):
            return True
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return bool(value) and all(
                isinstance(item, (str, bytes, os.PathLike)) for item in value
            )
        return False

    @staticmethod
    def _as_paths(paths):
        if isinstance(paths, bytes):
            return [paths.decode("utf-8")]
        if isinstance(paths, (str, os.PathLike)):
            return [str(paths)]
        if isinstance(paths, np.ndarray):
            paths = paths.tolist()
        normalized_paths = []
        for path in paths:
            if isinstance(path, bytes):
                path = path.decode("utf-8")
            normalized_paths.append(str(path))
        return normalized_paths

    def _dataset_paths(self, start_index, batch_size):
        dataset = getattr(self.predict_ds, "dataset", None)
        files = getattr(dataset, "files", None)
        if files is None:
            return [f"sample_{index}" for index in range(start_index, start_index + batch_size)]

        paths = [str(path) for path in files[start_index:start_index + batch_size]]
        if len(paths) != batch_size:
            raise ValueError("Prediction dataloader produced more samples than its dataset file list")
        return paths

    def _unpack_batch(self, batch, start_index):
        paths = None
        if isinstance(batch, dict):
            if "image" not in batch:
                raise KeyError('Prediction batch dictionary must contain an "image" key')
            images = batch["image"]
            paths = batch.get("path", batch.get("image_path"))
        elif (
            isinstance(batch, (tuple, list))
            and len(batch) == 2
            and self._contains_paths(batch[1])
        ):
            images, paths = batch
        else:
            images = batch

        images = self._to_numpy(images)
        batch_size = images.shape[0]
        if paths is None:
            paths = self._dataset_paths(start_index, batch_size)
        else:
            paths = self._as_paths(paths)
            if len(paths) != batch_size:
                raise ValueError("The number of image paths must match the image batch size")
        return images, paths

    def _prepare_input(self, images):
        if self.target == "host" or self.input_chpos == "chfirst":
            return images
        return np.transpose(images, (0, 2, 3, 1))

    def _run_inference(self, images):
        if self.target == "host":
            inputs = self.model.get_inputs()
            if len(inputs) != 1:
                raise ValueError(f"Gaze prediction expects one model input, got {len(inputs)}")
            outputs = self.model.run(None, {inputs[0].name: images})
        else:
            quantized_images = ai_interp_input_quant(
                self.ai_runner_interpreter,
                images,
                ".onnx",
            )
            outputs, _ = self.ai_runner_interpreter.invoke(quantized_images)
            outputs = ai_interp_outputs_dequant(self.ai_runner_interpreter, outputs)

        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            output_count = len(outputs) if isinstance(outputs, (list, tuple)) else 0
            raise ValueError(f"Gaze prediction expects one model output, got {output_count}")

        predictions = np.asarray(outputs[0], dtype=np.float32)
        if predictions.ndim == 1:
            predictions = predictions[None, :]
        if predictions.ndim < 2:
            raise ValueError(f"Invalid gaze output shape: {predictions.shape}")
        predictions = predictions.reshape(predictions.shape[0], -1)
        if predictions.shape[1] != 2:
            raise ValueError(
                f"Gaze model output must contain pitch and yaw, got {predictions.shape}"
            )
        if not np.isfinite(predictions).all():
            raise ValueError("Gaze model output contains non-finite values")
        return predictions

    @staticmethod
    def _prediction_rows(predictions, paths):
        vectors = pitchyaw_to_vector(predictions)
        rows = []
        for path, angles, vector in zip(paths, predictions, vectors):
            pitch, yaw = (float(value) for value in angles)
            rows.append(
                {
                    "image_path": path,
                    "pitch_rad": pitch,
                    "yaw_rad": yaw,
                    "pitch_deg": math.degrees(pitch),
                    "yaw_deg": math.degrees(yaw),
                    "gaze_x": float(vector[0]),
                    "gaze_y": float(vector[1]),
                    "gaze_z": float(vector[2]),
                }
            )
        return rows

    def _save_csv(self):
        fieldnames = (
            "image_path",
            "pitch_rad",
            "yaw_rad",
            "pitch_deg",
            "yaw_deg",
            "gaze_x",
            "gaze_y",
            "gaze_z",
        )
        with self.csv_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.results)

    def _view_image_and_gaze_vector(self, image_path, pitch, yaw):
        """Draw the predicted gaze direction on a cropped face and save it."""
        image_path = Path(image_path)
        if not image_path.is_file():
            LOGGER.warning("Could not load prediction image for annotation: %s", image_path)
            return None

        image = cv2.imread(str(image_path))
        if image is None:
            LOGGER.warning("Could not load prediction image for annotation: %s", image_path)
            return None

        height, width = image.shape[:2]
        origin = (width // 2, int(round(0.42 * height)))
        arrow_length = max(20, int(round(0.35 * min(width, height))))
        delta_x = -arrow_length * math.cos(pitch) * math.sin(yaw)
        delta_y = -arrow_length * math.sin(pitch)
        endpoint = (
            int(round(origin[0] + delta_x)),
            int(round(origin[1] + delta_y)),
        )

        line_thickness = max(2, int(round(min(width, height) / 112)))
        cv2.arrowedLine(
            image,
            origin,
            endpoint,
            color=(0, 0, 255),
            thickness=line_thickness,
            line_type=cv2.LINE_AA,
            tipLength=0.2,
        )
        cv2.circle(
            image,
            origin,
            radius=max(3, line_thickness + 1),
            color=(255, 255, 0),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

        label = f"pitch: {pitch:.4f} rad  yaw: {yaw:.4f} rad"
        font_scale = max(0.4, min(width, height) / 500.0)
        text_thickness = max(1, line_thickness // 2)
        text_size, baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_thickness,
        )
        text_origin = (8, max(text_size[1] + 12, 20))
        cv2.rectangle(
            image,
            (4, 4),
            (
                min(width - 1, text_origin[0] + text_size[0] + 4),
                min(height - 1, text_origin[1] + baseline + 4),
            ),
            color=(0, 0, 0),
            thickness=-1,
        )
        cv2.putText(
            image,
            label,
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color=(255, 255, 255),
            thickness=text_thickness,
            lineType=cv2.LINE_AA,
        )

        output_path = self.prediction_result_dir / f"{image_path.stem}_predict.jpg"
        if not cv2.imwrite(str(output_path), image):
            raise OSError(f"Could not save annotated gaze prediction to {output_path}")

        if self.display_figures:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(6, 6))
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.tight_layout(pad=0)
            plt.show()
            plt.close()

        return output_path

    def _print_results(self):
        table = [
            (
                Path(row["image_path"]).name,
                f'{row["pitch_rad"]:.6f}',
                f'{row["yaw_rad"]:.6f}',
                f'({row["gaze_x"]:.6f}, {row["gaze_y"]:.6f}, {row["gaze_z"]:.6f})',
            )
            for row in self.results
        ]
        print(tabulate(table, headers=("image", "pitch (rad)", "yaw (rad)", "gaze vector")))

    def predict(self):
        """Run inference, persist the predictions, and return structured results."""
        self.results = []
        sample_index = 0
        for batch in self.predict_ds:
            images, paths = self._unpack_batch(batch, sample_index)
            model_input = self._prepare_input(images)
            predictions = self._run_inference(model_input)
            if predictions.shape[0] != images.shape[0]:
                raise ValueError("The model output batch size does not match the input batch size")
            batch_results = self._prediction_rows(predictions, paths)
            for result in batch_results:
                self._view_image_and_gaze_vector(
                    result["image_path"],
                    result["pitch_rad"],
                    result["yaw_rad"],
                )
            self.results.extend(batch_results)
            sample_index += images.shape[0]

        if not self.results:
            raise ValueError("The prediction dataloader did not produce any samples")

        self._save_csv()
        self._print_results()
        print(f"[INFO] : Gaze predictions saved to {self.csv_path}")
        return list(self.results)
