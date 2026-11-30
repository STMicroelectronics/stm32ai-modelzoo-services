#  *---------------------------------------------------------------------------------------------*/
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
import onnxruntime
import numpy as np
from onnxruntime.quantization import CalibrationDataReader


class DataReader(CalibrationDataReader):
    '''
    DataReader for the calibration during onnx quantization.
    The initiation takes as input:
        quantization_samples: an np array containing the calibration samples dataset
        model_path: path of the model to be quantized
    '''
    def __init__(self,
                 quantization_samples,
                 model_path: str):
        # Random fallback data must not drive data-dependent corrections (int32 bias, accumulator range)
        self.is_fake_data = quantization_samples is None
        # Use inference session to get input shape
        session = onnxruntime.InferenceSession(model_path, None)
        input_shape = session.get_inputs()[0].shape
        if len(input_shape) == 4:
            (_, channel, height, width) = input_shape
            # Convert image to input data
            if quantization_samples is not None:
                self.data_list = np.expand_dims(quantization_samples, axis=1)
            else:
                self.data_list = self._preprocess_random_images(height,
                                                                width,
                                                                channel)
        else:
            (_, variables, seq_len) = input_shape
            # Convert time series to input data
            if quantization_samples is not None:
                self.data_list = np.expand_dims(quantization_samples, axis=1)
            else:
                self.data_list = self._preprocess_random_time_series(variables, seq_len)

        self.input_name = session.get_inputs()[0].name
        self.datasize = len(self.data_list)

        self.enum_data = None  # Enumerator for calibration data

    def _preprocess_random_time_series(self, variables: int, seq_len: int, size_limit=10):
        """
        Loads a batch of time series data and preprocess them
        parameter variables: number of variables in the time series
        parameter seq_len: length of the time series
        parameter size_limit: number of time series to load. Default is 10
        return: list of matrices characterizing multiple time series
        """
        unconcatenated_batch_data = []
        for i in range(size_limit):
            random_vals = np.random.uniform(0, 1, variables*seq_len).astype('float32')
            random_time_series = random_vals.reshape(1, variables, seq_len)
            unconcatenated_batch_data.append(random_time_series)
        batch_data = np.concatenate(np.expand_dims(unconcatenated_batch_data, axis=0), axis=0)
        print(f'[INFO] : random dataset with {size_limit} random time series is prepared!')
        return batch_data

    def _preprocess_random_images(self, height: int, width: int, channel: int, size_limit=10):
        """
        Loads a batch of images and preprocess them
        parameter height: image height in pixels
        parameter width: image width in pixels
        parameter size_limit: number of images to load. Default is 10
        return: list of matrices characterizing multiple images
        """
        unconcatenated_batch_data = []
        for i in range(size_limit):
            random_vals = np.random.uniform(0, 1, channel*height*width).astype('float32')
            random_image = random_vals.reshape(1, channel, height, width)
            unconcatenated_batch_data.append(random_image)
            batch_data = np.concatenate(np.expand_dims(unconcatenated_batch_data, axis=0), axis=0)
        print(f'[INFO] : random dataset with {size_limit} random images is prepared!')
        return batch_data    

    def get_next(self):
        if self.enum_data is None:
            # Create an iterator that generates input dictionaries
            # with input name and corresponding data
            self.enum_data = iter(
                [{self.input_name: data} for data in self.data_list]
            )
        try:
            return next(self.enum_data)
        except StopIteration:
            return None

    def rewind(self):
        self.enum_data = None  # Reset the enumeration of calibration dataclass DataReader
