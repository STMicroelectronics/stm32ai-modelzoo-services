# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

# Import necessary libraries
import os
import sys
from pathlib import Path
from omegaconf import DictConfig
from tabulate import tabulate
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from hydra.core.hydra_config import HydraConfig

# Suppress warnings and TensorFlow logs for cleaner output
import warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Import utility functions for AI runner and ONNX prediction
from common.utils import ai_runner_interp, ai_interp_input_quant, ai_interp_outputs_dequant
from common.data_augmentation import remap_pixel_values_range
from object_detection.tf.src.postprocessing  import get_nmsed_detections
from object_detection.tf.src.utils import ai_runner_invoke, bbox_normalized_to_abs_coords, plot_bounding_boxes
from object_detection.tf.src.models import model_family


class TFLiteQuantizedModelPredictor:
    """
    A class to handle predictions using a TFLite quantized model. This class includes methods for:
    - Loading and preprocessing images
    - Running inference on the TFLite model
    - Annotating and saving prediction results
    - Displaying results in a tabular format
    """
    def __init__(self, cfg, model, dataloaders):
        """
        Initialize the predictor with configuration, model, and dataloaders.

        Args:
            cfg: Configuration object containing settings for the predictor.
            model: The TFLite model to use for predictions.
            dataloaders: A dictionary containing the prediction dataset.
        """
        self.cfg = cfg
        self.model = model
        self.predict_ds = dataloaders['predict']
        self.class_names = cfg.dataset.class_names
        self.prediction_result_dir = os.path.join(cfg.output_dir, 'predictions')
        os.makedirs(self.prediction_result_dir, exist_ok=True)
        self.results_table = []
        self.target = getattr(cfg.prediction, 'target', 'host') if hasattr(cfg, 'prediction') else 'host'
        self.model_name = os.path.basename(model.model_path)
        self.display_figures = cfg.general.display_figures

        # Initialize the TFLite interpreter for the quantized model
        self.interpreter_quant = tf.lite.Interpreter(model_path=model.model_path)
        self.interpreter_quant.allocate_tensors()
        self.input_details = self.interpreter_quant.get_input_details()[0]
        self.input_index_quant = self.input_details["index"]
        self.output_details = self.interpreter_quant.get_output_details()[0]
        self.output_index_quant = self.output_details["index"]

        # Initialize the AI runner interpreter for edge devices
        self.ai_runner_interpreter = ai_runner_interp(self.target, self.model_name)

    def _view_image_and_boxes(self, image, img_path, boxes=None, classes=None, scores=None, class_names=None):
        """
        Display image and bounding boxes, optionally cropping and saving detected regions.

        Args:
            cfg: Configuration object.
            image: Image array.
            img_path: Path to the image file.
            boxes: Bounding boxes.
            classes: Class indices.
            scores: Detection scores.
            class_names: List of class names.
        """
        # Convert TF tensors to numpy
        image = np.array(image, dtype=np.float32)
        boxes = np.array(boxes, dtype=np.int32)
        classes = np.array(classes, dtype=np.int32)

        file_name_with_extension = os.path.basename(img_path.numpy().decode('utf-8'))
        file_name, _ = os.path.splitext(file_name_with_extension)
        output_dir = "{}/{}".format(HydraConfig.get().runtime.output_dir,"predictions")
        os.makedirs(output_dir, exist_ok=True)

        # Calculate dimensions for the displayed image
        image_width, image_height = np.shape(image)[:2]
        display_size = 7
        if image_width >= image_height:
            x_size = display_size
            y_size = round((image_width / image_height) * display_size)
        else:
            x_size = round((image_height / image_width) * display_size)
            y_size = display_size

        # Display the image and the bounding boxes
        fig, ax = plt.subplots(figsize=(x_size, y_size))
        if self.cfg.preprocessing.color_mode.lower() == 'bgr':
            image = image[...,::-1]
        ax.imshow(image)
        plot_bounding_boxes(ax, boxes, classes, scores, class_names)
        # turning off the grid
        plt.grid(visible=False)
        plt.axis('off')
        plt.savefig('{}/{}_predict.jpg'.format(output_dir,file_name))
        if self.cfg.general.display_figures:
            plt.show()
        plt.close()

    def predict(self):
        """
        Run inference using a loaded TFLite Interpreter object.
        """
        input_details = self.interpreter_quant.get_input_details()[0]
        batch_size = 1
        input_shape = tuple(input_details['shape'][1:])
        image_size = input_shape[:2]

        output_details = self.interpreter_quant.get_output_details()

        cpr = self.cfg.preprocessing.rescaling
        pixels_range = (cpr.offset, 255 * cpr.scale + cpr.offset)

        for images, image_paths in self.predict_ds:
            batch_size = tf.shape(images)[0]

            # Allocate input tensor to predict the batch of images
            input_index = input_details['index']
            tensor_shape = (batch_size,) + input_shape
            self.interpreter_quant.resize_tensor_input(input_index, tensor_shape)
            self.interpreter_quant.allocate_tensors()

            input_dtype = input_details['dtype']
            is_float = np.issubdtype(input_dtype, np.floating)

            if is_float:
                predict_images = images
            else:
                # Rescale the image using the model's coefficients
                scale = input_details['quantization'][0]
                zero_points = input_details['quantization'][1]
                predict_images = images / scale + zero_points

            # Convert the image data type to the model input data type
            predict_images = tf.cast(predict_images, input_dtype)
            # and clip to the min/max values of this data type
            if is_float:
                min_val = np.finfo(input_dtype).min
                max_val = np.finfo(input_dtype).max
            else:
                min_val = np.iinfo(input_dtype).min
                max_val = np.iinfo(input_dtype).max

            predict_images = tf.clip_by_value(predict_images, min_val, max_val)

            if self.target == 'host':
                # Predict the images
                self.interpreter_quant.set_tensor(input_index, predict_images)
                self.interpreter_quant.invoke()
            elif self.target in ['stedgeai_host', 'stedgeai_n6', 'stedgeai_h7p']:
                data        = ai_interp_input_quant(self.ai_runner_interpreter,images.numpy(),'.tflite')
                predictions = ai_runner_invoke(data,self.ai_runner_interpreter)
                predictions = ai_interp_outputs_dequant(self.ai_runner_interpreter,predictions)

            if model_family(self.cfg.model.model_type) in ["ssd", "st_yoloxn"]:
                if self.target == 'host':
                    # Model outputs are scores, boxes and anchors.
                    predictions = (self.interpreter_quant.get_tensor(output_details[0]['index']),
                                self.interpreter_quant.get_tensor(output_details[1]['index']),
                                self.interpreter_quant.get_tensor(output_details[2]['index']))
            else:
                if self.target == 'host':
                    predictions = self.interpreter_quant.get_tensor(output_details[0]['index'])
                elif self.target in ['stedgeai_host', 'stedgeai_n6', 'stedgeai_h7p']:
                    predictions = predictions[0]

            # The TFLITE version of yolov8 has channel-first outputs
            if model_family(self.cfg.model.model_type) in ["yolov8n"]:
                predictions = tf.transpose(predictions, perm=[0, 2, 1])

            # Decode and NMS the predictions
            boxes, scores, classes = get_nmsed_detections(self.cfg, predictions, image_size)

            # Display images and boxes
            images = remap_pixel_values_range(images, pixels_range, (0, 1))
            boxes = bbox_normalized_to_abs_coords(boxes, image_size=image_size)
            for i in range(batch_size):
                self._view_image_and_boxes(images[i],
                                        image_paths[i],
                                        boxes[i],
                                        classes[i],
                                        scores[i],
                                        class_names=self.cfg.dataset.class_names)