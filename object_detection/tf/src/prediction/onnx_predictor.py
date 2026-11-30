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
import onnxruntime
from tqdm import tqdm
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

class ONNXModelPredictor:
    """
    A class to handle predictions using an ONNX model. This class includes methods for:
    - Loading and preprocessing images
    - Running inference on the ONNX model
    - Annotating and saving prediction results
    - Displaying results in a tabular format
    """
    def __init__(self, cfg, model, dataloaders):
        """
        Initialize the predictor with configuration, model, and dataloaders.

        Args:
            cfg: Configuration object containing settings for the predictor.
            model: The ONNX model to use for predictions.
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
        self.input_chpos = getattr(cfg.prediction, 'input_chpos', 'chlast') if hasattr(cfg, 'prediction') else 'chlast'

        # Initialize ONNX runtime session and AI runner interpreter
        self.sess = onnxruntime.InferenceSession(model.model_path)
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

        if hasattr(img_path, 'numpy'):
            img_path = img_path.numpy().decode('utf-8')
        file_name_with_extension = os.path.basename(img_path)
        file_name, _ = os.path.splitext(file_name_with_extension)
        output_dir = "{}/{}".format(HydraConfig.get().runtime.output_dir,"predictions")
        os.makedirs(output_dir, exist_ok=True)

        # Load the original image
        original_image = cv2.imread(img_path)
        if original_image is None:
             raise FileNotFoundError(f"Image not found at path: {img_path}")
        # Convert BGR to RGB
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

        # Calculate dimensions
        orig_h, orig_w = original_image.shape[:2]
        
        # Calculate dimensions for the displayed image
        if image.ndim == 3 and image.shape[0] == 3:
            image_disp = image.transpose(1, 2, 0)  # CHW → HWC
        else:
            image_disp = image
            
        model_h, model_w = image_disp.shape[:2]

        # Calculate scaling and padding
        scale = min(model_w / orig_w, model_h / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        if model_family(self.cfg.model.model_type) == "st_yolod":
             pad_x = 0
             pad_y = 0
        else:
             pad_x = (model_w - new_w) / 2
             pad_y = (model_h - new_h) / 2

        # Transform boxes back to original image coordinates
        new_boxes = []
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            
            # Remove padding
            xmin -= pad_x
            ymin -= pad_y
            xmax -= pad_x
            ymax -= pad_y
            
            # Scale back
            xmin /= scale
            ymin /= scale
            xmax /= scale
            ymax /= scale
            
            # Clip to original image dimensions
            xmin = max(0, min(orig_w, xmin))
            ymin = max(0, min(orig_h, ymin))
            xmax = max(0, min(orig_w, xmax))
            ymax = max(0, min(orig_h, ymax))
            
            new_boxes.append([xmin, ymin, xmax, ymax])
        
        new_boxes = np.array(new_boxes, dtype=np.int32)

        # Display the image and the bounding boxes on the ORIGINAL image
        display_size = 7
        if orig_w >= orig_h:
            x_size = display_size
            y_size = (orig_h / orig_w) * display_size
        else:
            x_size = (orig_w / orig_h) * display_size
            y_size = display_size

        fig, ax = plt.subplots(figsize=(x_size, y_size))
        # Remove whitespace around the plot
        plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        plt.margins(0,0)

        ax.imshow(original_image)
        plot_bounding_boxes(ax, new_boxes, classes, scores, class_names)
        # turning off the grid
        plt.grid(visible=False)
        plt.axis('off')
        plt.savefig('{}/{}_predict.jpg'.format(output_dir,file_name))
        if self.cfg.general.display_figures:
            plt.show()
        plt.close()

    def predict(self):
        """
        Run inference using a loaded ONNX InferenceSession object.
        """
        input_shape = self.model.get_inputs()[0].shape
        batch_size = 1
        input_shape = (input_shape[2], input_shape[3], input_shape[1])
        image_size = input_shape[:2]

        if model_family(self.cfg.model.model_type) == "st_yolod":
             pixels_range = (0, 255)
        elif hasattr(self.cfg.preprocessing, 'mean') and self.cfg.preprocessing.mean is not None and hasattr(self.cfg.preprocessing, 'std') and self.cfg.preprocessing.std is not None:
            mean = np.mean(self.cfg.preprocessing.mean)
            std = np.mean(self.cfg.preprocessing.std)
            # Calculate range for (0 - mean)/std to (255 - mean)/std
            min_val = (0.0 - mean) / std
            max_val = (255.0 - mean) / std
            pixels_range = (min_val, max_val)
        else:
            cpr = self.cfg.preprocessing.rescaling
            # if the scale and offsets are 3 number lists instead of scalars using averages
            offset = np.mean(cpr.offset) if isinstance(cpr.offset, (list, tuple)) else cpr.offset
            scale = np.mean(cpr.scale) if isinstance(cpr.scale, (list, tuple)) else cpr.scale

            # calculating pixels range
            pixels_range = (offset, 255 * scale + offset)

        inputs  = self.model.get_inputs()
        outputs = self.model.get_outputs()

        for images, image_paths in tqdm(self.predict_ds, desc="Predicting", unit="batch"):
            batch_size = tf.shape(images)[0]

            # If the user declares that input will be chfirst, a transpose of the input is needed else
            # the compiler will have added a transpose in the onnx model
            if self.cfg.model.framework == "tf":
                # Dataloader is channel last uint8 with TF
                if self.input_chpos=="chfirst" or self.target == 'host':
                    # The transpose is doing chlast -> chfirst as the host model is onnx channel first
                    channel_first_images = np.transpose(images, [0,3,1,2])
                else:
                    channel_first_images = images
            else:
                # PyTorch: Dataloader is already channel first
                # Convert torch tensors to numpy for ONNX runtime
                if hasattr(images, 'cpu'):
                    images_np = images.cpu().numpy()
                else:
                    images_np = images
                if self.input_chpos == "chfirst" or self.target == 'host':
                    channel_first_images = images_np
                else:
                    # Transpose from NCHW to NHWC if needed
                    channel_first_images = np.transpose(images_np, [0, 2, 3, 1])

            if self.target == 'host':
                predictions = self.model.run([o.name for o in outputs], {inputs[0].name: channel_first_images})
            elif self.target in ['stedgeai_host', 'stedgeai_n6', 'stedgeai_h7p']:
                data        = ai_interp_input_quant(self.ai_runner_interpreter,channel_first_images,'.onnx')
                predictions = ai_runner_invoke(data,self.ai_runner_interpreter)
                predictions = ai_interp_outputs_dequant(self.ai_runner_interpreter,predictions)

            # Here we consider that the post processing is always expecting chlast data
            # If the user declares that output will be chfirst, a transpose of the output is needed else
            # the compiler will have added a transpose in the onnx model
            # if self.cfg.evaluation.output_chpos=="chfirst" or self.target == 'host':
                # For each output of the model, make the transpose chfirst -> chlast
            for p in range(len(predictions)):
                if hasattr(predictions[p], 'numpy'):
                    predictions[p] = predictions[p].numpy()
                
                if len(predictions[p].shape) == 3:
                    # Heuristic: if dim1 < dim2 (e.g. 21 < 3000), it is likely (N, C, L). Transpose to (N, L, C).
                    if predictions[p].shape[1] < predictions[p].shape[2]:
                        predictions[p] = np.transpose(predictions[p], [0, 2, 1])
                elif len(predictions[p].shape) == 4:
                     # Heuristic: if dim1 < dim2, assume (N, C, H, W) -> (N, H, W, C)
                    if predictions[p].shape[1] < predictions[p].shape[2]:
                        predictions[p] = np.transpose(predictions[p], [0, 2, 3, 1])

            if len(predictions) == 1:
                predictions = predictions[0]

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


