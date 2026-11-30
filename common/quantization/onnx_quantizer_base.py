#  *---------------------------------------------------------------------------------------------*/
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import pathlib
import numpy as np
import tensorflow as tf
import os, shutil
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
import onnxruntime
import onnx
from munch import DefaultMunch

# Import utility functions and modules
from common.utils import tf_dataset_to_np_array, torch_dataset_to_np_array
from common.quantization import set_AdaQuant, set_Qmn, use_external_quantizer, set_qk_config, set_weightType, set_activType
from common.quantization import define_extra_options, tensors_inspection, onnx_tensor_names, \
                                count_weights, update_bit_width, composite_score_layer_ranking, \
                                count_activations, activation_ranking, inspect_dataloader, \
                                quantize_keras_model, quantize_onnx_model, save_mixed_precision_model, \
                                step_values_list_generator, get_quantized_model_path, log_for_debug, \
                                convert_to_onnx_opset, fold_and_save, select_and_save_mixed_precision_model

from common.model_utils.tf_model_loader import load_model_from_path
from common.utils import log_to_file


# Define a use-case independent class for ONNX Post-Training Quantization (PTQ)
class BaseOnnxPTQQuantizer:
    """
    Common ONNX Post-Training Quantization (PTQ) logic shared by all use cases.
    Subclasses must set `onnx_evaluator_cls`, `keras_evaluator_cls` and `metric_name`, and may override
    `_postproc_evaluation_metric`, `labels_included` and `input_channels_last`.

    Args:
        cfg (DictConfig): Configuration object for quantization.
        model (object): The model to quantize (TensorFlow or ONNX).
        dataloaders (dict): Dictionary containing datasets for quantization and testing.
        current_extra_options: ONNX quantizer extra options settings
    """
    onnx_evaluator_cls = None
    keras_evaluator_cls = None
    data_reader_cls = None
    metric_name = None
    # Subclasses may override defaults; explicit user options take precedence.
    quark_default_options = {
        "EnableQuarkPatches": False,
        # ####### BEGIN ACCUMULATOR RANGE #######
        "AccumulatorRange": False,
        # ####### END ACCUMULATOR RANGE #######
    }
    adaquant_default_options = {
        "num_iterations": 500,
        "batch_size": 1,
        "update_bias": False,
    }
    # Whether the quantization dataset yields (inputs, labels) when converted from a torch dataloader
    labels_included = True
    # Whether the ONNX model keeps the channels-last input layout of the Keras model
    input_channels_last = False

    def __init__(self, cfg: DictConfig = None, model: object = None, 
                 dataloaders: dict = None, current_extra_options: dict = None, q_mode: str = None):
        self.cfg = cfg
        if self.input_channels_last:
            self.cfg.model.input_channels_last = True
        self.model = model
        self.dataloaders = dataloaders
        self.quantization_ds = dataloaders['quantization']

        self.output_dir = HydraConfig.get().runtime.output_dir
        self.quantized_model = None
        self.q_mode = q_mode if q_mode is not None else cfg.quantization.operating_mode
        self.extra_options = current_extra_options
        self.q_method = None
        self.AdaQuant = set_AdaQuant(cfg=self.cfg)
        self.Qmn = set_Qmn(cfg=self.cfg)
        self.use_external_quantizer = use_external_quantizer(cfg=self.cfg, AdaQuant=self.AdaQuant, Qmn=self.Qmn)
        if self.use_external_quantizer:
            if self.extra_options is None:
                self.extra_options = define_extra_options(cfg=self.cfg)
            self.extra_options = {**self.quark_default_options, **self.extra_options}
            parameters = getattr(self.cfg.quantization, "onnx_quant_parameters", None)
            self.adaquant_options = {}
            for name, default in self.adaquant_default_options.items():
                value = getattr(parameters, name, None)
                self.adaquant_options[name] = default if value is None else value
            self.qk_config = set_qk_config(
                cfg=self.cfg, AdaQuant=self.AdaQuant, Qmn=self.Qmn,
                extra_options=self.extra_options,
                model_path=getattr(self.model, "model_path", None),
                **self.adaquant_options,
            )
        else:
            self.qk_config = None
        if self.q_mode in ['full_auto_w4w8a8', 'full_auto_w8a8a16']:
            auxiliary_model_path, self.root_model_name, self.common_suffix, self.extension = get_quantized_model_path(cfg=self.cfg,
                                                                                                                      model=self.model,
                                                                                                                      output_dir=self.output_dir)
            self.w8a8_model_path = auxiliary_model_path + "_w8a8.onnx"
            self.w4a8_model_path = auxiliary_model_path + "_w4a8.onnx"
            self.w8a16_model_path = auxiliary_model_path + "_w8a16.onnx"

        if self.cfg.quantization.iterative_quant_parameters:
            self.tolerance = self.cfg.quantization.iterative_quant_parameters.accuracy_tolerance
        else: self.tolerance = 0.3
        self.tolerance = self.tolerance if self.tolerance is not None else 0.3
        self.log_quantization_split = True

    def _postproc_evaluation_metric(self, metric_value):
        """
            Converts the evaluator output into a single float metric. Identity by default.
        """
        return metric_value

    def _log_quantization_split(self):
        if self.log_quantization_split:
            quant_split = getattr(self.cfg.dataset, 'quantization_split', None)
            quant_split = quant_split if quant_split else 1.0
            print(f'[INFO] : Quantizing by using {quant_split * 100} % of the provided dataset...')

    def _prepare_quantization(self):
        """
        Prepares the quantization process by setting options and selecting the quantization method.
        """
        # Define extra options for ONNX quantization
        if self.extra_options is None:
            self.extra_options = define_extra_options(cfg=self.cfg)

        # Determine the quantization method based on the model type
        if isinstance(self.model, tf.keras.Model):
            self.q_method = self._quantize_keras_model
        elif isinstance(self.model, onnxruntime.InferenceSession):
            self.q_method = self._quantize_onnx_model
        else:
            raise ValueError(f"Unsupported model format: {type(self.model)}. ")

    def _quantize_keras_model(self):
        """
        Quantizes a TensorFlow Keras model and converts it to ONNX format.
        """
        print("[INFO] : Starting ONNX PTQ quantization for Keras model.")
        self._log_quantization_split()

        # Convert the Keras model to ONNX format
        opset_model = convert_to_onnx_opset(cfg=self.cfg, model=self.model, output_dir=self.output_dir)

        # Convert the dataset to NumPy array
        if self.quantization_ds:
            data, _ = tf_dataset_to_np_array(self.quantization_ds, nchw=not self.input_channels_last)
        else:
            print(f'[INFO] : Quantizing by using fake dataset...')
            data = None
        data = self.data_reader_cls(quantization_samples=data, model_path=opset_model)
        
        self.quantized_model = quantize_keras_model(cfg=self.cfg, model=self.model, opset_model=opset_model, 
                                                    data=data, use_external_quantizer=self.use_external_quantizer, 
                                                    qk_config=self.qk_config, extra_options=self.extra_options, 
                                                    output_dir=self.output_dir)


    def _quantize_onnx_model(self):
        """
        Quantizes an ONNX model using ONNX quantization tools.
        """
        if self.cfg.quantization.quantizer.lower() == "onnx_quantizer" and self.cfg.quantization.quantization_type == "PTQ":
            opset_model = convert_to_onnx_opset(cfg=self.cfg, model=self.model, output_dir=self.output_dir)
            print("[INFO] : Starting ONNX PTQ quantization for ONNX model.")
            self._log_quantization_split()
            if self.cfg.model.framework == "tf":
                # Convert the tf dataset to NumPy array as dataloader was based on TF framework
                if self.quantization_ds:
                    data, _ = tf_dataset_to_np_array(self.quantization_ds, nchw=not self.input_channels_last)
                else:
                    print(f'[INFO] : Quantizing by using fake dataset...')
                    data = None
            elif self.cfg.model.framework == "torch":
                if self.quantization_ds:
                    data, _ = torch_dataset_to_np_array(self.quantization_ds, nchw=False,
                                                              labels_included=self.labels_included)
                else:
                    print(f'[INFO] : Quantizing by using fake dataset...')
                    data = None
            
            data = self.data_reader_cls(quantization_samples=data, model_path=opset_model)
            
            self.quantized_model = quantize_onnx_model(cfg=self.cfg, model=self.model, opset_model=opset_model, 
                                                       data=data, use_external_quantizer=self.use_external_quantizer, 
                                                       qk_config=self.qk_config, extra_options=self.extra_options, 
                                                       output_dir=self.output_dir)
        else:
            raise TypeError("Quantizer or quantization type not supported. "
                                                    "Check the `quantization` section of your user_config.yaml file!")    

    
    def _fold_save_and_evaluate(self):
        """
            Folds batch normalization layers, saves and evaluates the model.

            Args:
            
            Returns:
                metric_float (float): metric (example: accuracy,...) of the original float model.
            
        """
        folded_model = fold_and_save(model=self.model, output_dir=self.output_dir, root_model_name=self.root_model_name)
        self.model = folded_model
        if isinstance(self.model, tf.keras.Model):
            evaluator = self.keras_evaluator_cls(cfg=self.cfg, 
                                            model=self.model, 
                                            dataloaders=self.dataloaders)
        elif isinstance(self.model, onnxruntime.InferenceSession):
            evaluator = self.onnx_evaluator_cls(cfg=self.cfg, 
                                           model=self.model, 
                                           dataloaders=self.dataloaders)
        else:
            raise ValueError(f"Unsupported model format: {type(self.model)}. ")
        print("[INFO] : Evaluating the folded model...")
        metric = evaluator.evaluate()
        return metric


    def _search_weight_bit_width(self, onnx_flp_model, w_tensor_names, axis_list, ref_metric, out_model_name):
        """
            Iteratively search for a good mixed precision quantization

            Args:
                onnx_flp_model (InferenceSession): onnx float model
                w_tensor_names: list of weight tensor for the considered model, ordered in decreasing metric order
                axis_list: 'axis' parameter for every weight tensor
                ref_metric (float): float number, reference metric - metric_tolerance is the minimum metric 
                accepted as output of this algo
                out_model_name (str): root name of output mixed precision model

            Returns:

        """
        updated_bit_width_w = update_bit_width(tensor_type=self.cfg.quantization.onnx_quant_parameters.weightType, order=1, direction='up')
        step_values_list = step_values_list_generator(w_tensor_names)

        n_w_tensors = 0
        metric_quant = 0
        total_nb_weights_tensors = len(w_tensor_names)
        n_weights_match_value = total_nb_weights_tensors
 
        for idx, step in enumerate(step_values_list):
            if metric_quant >= (ref_metric - self.tolerance) and idx != 0:
                save_mixed_precision_model(q_mode=self.q_mode, quantized_model=quantized_model, w4_ratio=w4_ratio, w8_ratio=w8_ratio, 
                                           metric_value=metric_quant, metric_name=self.metric_name, out_model_name=out_model_name, 
                                           output_dir=self.output_dir)
                n_weights_match_value = n_w_tensors
                n_w_tensors -= step
            else:
                n_w_tensors += step

            selected_w_names = w_tensor_names[-n_w_tensors:]
            selected_axis = axis_list[-n_w_tensors:]
            current_extra_options = define_extra_options(cfg=self.cfg, list_weights_tensors=selected_w_names,
                                                         axis_list=selected_axis, bit_width_w=updated_bit_width_w)
            current_extra_options = DefaultMunch(None, current_extra_options)
            # new quantization, with parameters updated bit-widths for the current iteration
            log_to_file(self.output_dir, f"\nNew quantization with updated bit-widths for {n_w_tensors} / "
                                    f"{total_nb_weights_tensors} selected weights in {updated_bit_width_w}: ")
            for t in selected_w_names:
                log_to_file(self.output_dir, f"{t}")

            quantizer = type(self)(cfg=self.cfg, model=onnx_flp_model, dataloaders=self.dataloaders,
                                         current_extra_options=current_extra_options, q_mode='default')
            quantized_model = quantizer.quantize()

            # Estimate how many weights are in 4 bits and 8 bits
            w_4bits_count, w_8bits_count, total_n_weights = count_weights(onnx_model_path_quant=quantized_model.model_path,
                                                                          w_tensor_name=w_tensor_names)
            w8_ratio = np.round(w_8bits_count / total_n_weights * 100.0, 2)
            w4_ratio = np.round(100.0 - w8_ratio, 2)
            log_to_file(self.output_dir,
                        f"In this quantization attempt we have {w_8bits_count} weights in {updated_bit_width_w}"
                        f" over a total of {total_n_weights} weights so a ratio of {w8_ratio} %")

            # Evaluation of new quantized model
            print(f"\nEvaluation of the quantized model for {n_w_tensors} / {total_nb_weights_tensors} weights on "
                f"{updated_bit_width_w}...")
            evaluator = self.onnx_evaluator_cls(cfg=self.cfg, model=quantized_model, dataloaders=self.dataloaders)
            metric_quant = evaluator.evaluate()
            metric_quant = self._postproc_evaluation_metric(metric_quant)

        # latest model quantized. Could be the full 8 bit weights if not possible to find better
        if metric_quant >= ref_metric - self.tolerance or n_weights_match_value == total_nb_weights_tensors:
            save_mixed_precision_model(q_mode=self.q_mode, quantized_model=quantized_model, w4_ratio=w4_ratio, w8_ratio=w8_ratio,
                                       metric_value=metric_quant, metric_name=self.metric_name, out_model_name=out_model_name, 
                                       output_dir=self.output_dir)


    def _search_activation_bit_width(self, onnx_flp_model, a_tensor_names, ref_metric, out_model_name):
        """
            Iteratively search for a good mixed precision quantization

            Args:
                onnx_flp_model (InferenceSession): onnx float model
                a_tensor_names: list of activation tensor for the considered model, ordered in increasing SNR order
                ref_metric (float): float number, reference metric - metric_tolerance is the minimum metric 
                accepted as output of this algo
                out_model_name (str): root name of output mixed precision model

            Returns:

        """
        updated_bit_width_a = update_bit_width(tensor_type=self.cfg.quantization.onnx_quant_parameters.activType, order=1, direction='up')
        step_values_list = step_values_list_generator(a_tensor_names)
        # Assumption is that a limited number of tensor will have to be on 16 bits: not necessarily always true however
        step_values_list.reverse()
        fine_step_values_list = None

        n_a_tensors = 0
        metric_quant = 0
        total_nb_act_tensors = len(a_tensor_names)
        idx = 0

        # iteration on step_values_list + maximum length of fine step list, so it is worst case: idx < 2*len(step_values_list)
        while True:
            
            step = step_values_list[idx] if idx < len(step_values_list) else 0

            if metric_quant >= (ref_metric - self.tolerance) and idx != 0:
                save_mixed_precision_model(q_mode=self.q_mode, quantized_model=quantized_model, a8_ratio=a8_ratio, a16_ratio=a16_ratio,
                                           metric_value=metric_quant, metric_name=self.metric_name, out_model_name=out_model_name, 
                                           output_dir=self.output_dir)

                if fine_step_values_list is None:
                    # executed once. Fine step search lsit initialization
                    fine_step_values_list = step_values_list[:idx - 1]
                    fine_step_values_list.reverse()
                if fine_step_values_list:
                    n_a_tensors -= fine_step_values_list.pop(0)
                else: 
                    # at some point fine_step_values_list is empty. Search ends
                    break
            else:
                if fine_step_values_list is None: 
                    n_a_tensors += step
                elif fine_step_values_list:
                    n_a_tensors += fine_step_values_list.pop(0)
                else:
                    # at some point fine_step_values_list is empty. Search ends
                    break 
                    
            if step == 0 and fine_step_values_list is None: 
                # we used all steps and never get the opportunity for a fine adjustement
                # all activations will be in 16-bits. Quit the search loop
                break
            
            selected_a_names = a_tensor_names[0:n_a_tensors]
            current_extra_options = define_extra_options(cfg=self.cfg, list_weights_tensors=None, list_activation_tensors=selected_a_names,
                                                         axis_list=None, bit_width_w=None, bit_width_a=updated_bit_width_a)
            current_extra_options = DefaultMunch(None, current_extra_options)
            # new quantization, with parameters updated bit-widths for the current iteration
            log_to_file(self.output_dir, f"\nNew quantization with updated bit-widths for {n_a_tensors} / "
                                    f"{total_nb_act_tensors} selected activations in {updated_bit_width_a}: ")
            for t in selected_a_names:
                log_to_file(self.output_dir, f"{t}")

            quantizer = type(self)(cfg=self.cfg, model=onnx_flp_model, dataloaders=self.dataloaders,
                                         current_extra_options=current_extra_options, q_mode='default')
            quantized_model = quantizer.quantize()

            # Estimate how many activations are in 8 bits and 16 bits
            a_16bits_count, a_8bits_count, total_n_act = count_activations(onnx_model_path_quant=quantized_model.model_path,
                                                                          a_tensor_name=a_tensor_names)
            a16_ratio = np.round(a_16bits_count / total_n_act * 100.0, 2)
            a8_ratio = np.round(100.0 - a16_ratio, 2)
            log_to_file(self.output_dir,
                        f"In this quantization attempt we have {a_16bits_count} activation values in {updated_bit_width_a}"
                        f" over a total of {total_n_act} activation values so a ratio of {a16_ratio} %")

            # Evaluation of new quantized model
            print(f"\nEvaluation of the quantized model for {n_a_tensors} / {total_nb_act_tensors} activation values on "
                f"{updated_bit_width_a}...")
            evaluator = self.onnx_evaluator_cls(cfg=self.cfg, model=quantized_model, dataloaders=self.dataloaders)
            metric_quant = evaluator.evaluate()
            metric_quant = self._postproc_evaluation_metric(metric_quant)

            idx += 1


    def _full_auto_w4w8a8(self):
        """
        Processing:
            1. Compute float model quality metric (example: accuracy) for reference
            2. Perform a first quantization in full w8a8 + parameters in the yaml. This provides a quantized reference metric
            3. Perform a second quantization in full w4a8: gives an idea how much it degrades
            4. Compute score for each weight tensor on the float model. Rank them in descending order
            5. Based on the ranking, search which weights can stay in 4 bits and which one should be on 8 bits

        Inputs:

        Returns:
            log quantization inspection results
        """
        tmp_models_dir = pathlib.Path(os.path.join(self.output_dir, 'auxiliary_models'))
        if not os.path.isdir(tmp_models_dir):
            os.makedirs(tmp_models_dir)

        metric_float = self._fold_save_and_evaluate()
        metric_float = self._postproc_evaluation_metric(metric_float)
        
        # 1st quantization, force full w8a8 + parameters specified in config yaml
        self.cfg = set_weightType(self.cfg, type_override='Int8')
        self.cfg = set_activType(self.cfg, type_override='Int8')
        log_to_file(self.output_dir, f"\nBaseline quantization full w8a8 + parameters specified in config file:")
        log_for_debug(cfg=self.cfg, output_dir=self.output_dir)
        
        self.q_method()

        # Evaluation of full w8a8 quantized model
        print("Evaluation of the full w8a8 quantized model.......")
        evaluator = self.onnx_evaluator_cls(cfg=self.cfg,
                                       model=self.quantized_model,
                                       dataloaders=self.dataloaders)
        metric_ref_quant = evaluator.evaluate()
        metric_ref_quant = self._postproc_evaluation_metric(metric_ref_quant)

        # For validation/debug, we save full w8a8 model
        shutil.copy(getattr(self.quantized_model, 'model_path'), self.w8a8_model_path)

        # 2nd quantization, full w4a8, all the others parameters as specified in config yaml
        self.cfg = set_weightType(self.cfg, type_override='Int4')
        self.cfg = set_activType(self.cfg, type_override='Int8')
        log_to_file(self.output_dir, f"\nQuantization full w4a8 + parameters specified in config file:")
        log_for_debug(cfg=self.cfg, output_dir=self.output_dir)
        
        self.q_method()

        # Evaluation of full w4a8 quantized model
        print("Evaluation of full w4a8 quantized model..........")
        evaluator = self.onnx_evaluator_cls(cfg=self.cfg,
                                       model=self.quantized_model,
                                       dataloaders=self.dataloaders)
        metric_base_quant = evaluator.evaluate()
        metric_base_quant = self._postproc_evaluation_metric(metric_base_quant)
        # For validation/debug, we save full w4a8 model
        shutil.copy(getattr(self.quantized_model, 'model_path'), self.w4a8_model_path)

        # Before quantization, if original model was .keras it was automatically converted to ONNX and upgraded to opset
        # target if needed. If original model was .onnx it may have been updgraded to opset target too.
        # In both cases, the model may have benefited from some optimizations (BN fold, ONNX runtime optimizations). 
        # Therefore it is needed to copy this optimized floating point model in self.model so that conversion to onnx (tf2onnx)
        # is not done again in the processing and thus doesn't change tensor name again. In addition, this optimized model is closest
        # to the quantized qdq model in terms of topology. It is thus mandatory to consider it for the inspection of activations to avoid 
        # any tensor mismatch.
        self.extension = '.onnx'
        onnx_flp_model_path = os.path.join(tmp_models_dir, "optimized_model.onnx")
        onnx_flp_model = onnx.load(onnx_flp_model_path)
        self.model = onnxruntime.InferenceSession(onnx_flp_model.SerializeToString())
        setattr(self.model, 'model_path', onnx_flp_model_path)
        self._prepare_quantization()

        # ONNX layer ranking
        layer_rank = composite_score_layer_ranking(onnx_flp_model, self.extension)
        log_for_debug(cfg=self.cfg, q_mode=self.q_mode, output_dir=self.output_dir, layer_rank=layer_rank)

        onnx_w_tensor_names, axis_list = onnx_tensor_names(onnx_model_path_flp=onnx_flp_model_path,
                                                           onnx_model_path_quant=self.quantized_model.model_path,
                                                           layer_rank=layer_rank)


        # Need an InferenceSession object to enter search function
        onnx_flp_model = load_model_from_path(self.cfg, onnx_flp_model_path)
        self._search_weight_bit_width(onnx_flp_model=onnx_flp_model, w_tensor_names=onnx_w_tensor_names,
                                      axis_list=axis_list, ref_metric=metric_ref_quant,
                                      out_model_name=self.root_model_name + self.common_suffix)
        self._select_and_save_mixed_precision_model()
        print('Full_auto_w4w8a8 execution completed')


    def _full_auto_w8a8a16(self):
        """
        Processing:
            1. Compute float model quality metric (example: accuracy...) for reference
            2. Perform a first quantization full w8a8 + parameters in the yaml. This provides a quantized reference metric
            3. Perform a second quantization in full w8a16 for all activations: gives an idea how much it degrades
            4. Compute a criteria/score for each activation tensor. Rank them.
            5. Based on the ranking, search which activations should be kept in 8 bits and which activations should better be passed on 16 bits

        Inputs:

        Returns:
            log quantization inspection results
        """
        tmp_models_dir = pathlib.Path(os.path.join(self.output_dir, 'auxiliary_models'))
        if not os.path.isdir(tmp_models_dir):
            os.makedirs(tmp_models_dir)

        metric_float = self._fold_save_and_evaluate()
        metric_float = self._postproc_evaluation_metric(metric_float)
        
        # 1st quantization in full w8a8 + parameters specified in config yaml, CalibMovingAverage forced to False
        self.cfg = set_weightType(self.cfg, type_override='Int8')
        self.cfg = set_activType(self.cfg, type_override='Int8')
        if self.use_external_quantizer:
            self.qk_config = set_qk_config(cfg=self.cfg, AdaQuant=self.AdaQuant, Qmn=self.Qmn, 
                                           extra_options=self.extra_options, weight_type_override='Int8', activ_type_override='Int8', 
                                           model_path=getattr(self.model, "model_path", None), **self.adaquant_options)
        log_to_file(self.output_dir, f"\nBaseline quantization full w8a8 + parameters specified in config file:")
        if self.cfg.quantization.onnx_extra_options:
            if self.cfg.quantization.onnx_extra_options.CalibMovingAverage == True:
                # in general 16 bits activations works better results without moving avg
                self.cfg.quantization.onnx_extra_options.CalibMovingAverage = False
        log_for_debug(cfg=self.cfg, output_dir=self.output_dir)
   
        self.q_method()

        # Evaluation of 1st baseline quantized model - supposed to be full 8 bits
        print("Evaluation of the full w8a8 quantized model.......")
        evaluator = self.onnx_evaluator_cls(cfg=self.cfg,
                                       model=self.quantized_model,
                                       dataloaders=self.dataloaders)
        metric_ref_quant = evaluator.evaluate()
        metric_ref_quant = self._postproc_evaluation_metric(metric_ref_quant)

        # For validation/debug, we save full w8a8 bits model
        shutil.copy(getattr(self.quantized_model, 'model_path'), self.w8a8_model_path)

        # Before quantization, if original model was .keras it was automatically converted to ONNX and upgraded to opset
        # target if needed. If original model was .onnx it may have been updgraded to opset target too.
        # In both cases, the model may have benefited from some optimizations (BN fold, ONNX runtime optimizations). 
        # Therefore it is needed to copy this optimized floating point model in self.model so that conversion to onnx (tf2onnx)
        # is not done again in the processing and thus doesn't change tensor name again. In addition, this optimized model is closest
        # to the quantized qdq model in terms of topology. It is thus mandatory to consider it for the inspection of activations to avoid 
        # any tensor mismatch.
        onnx_flp_model_path = os.path.join(tmp_models_dir, "optimized_model.onnx")
        model_flp = onnx.load(onnx_flp_model_path)
        self.model = onnxruntime.InferenceSession(model_flp.SerializeToString())
        setattr(self.model, 'model_path', onnx_flp_model_path)
        self._prepare_quantization()
        
        # Inspect tensors activation 8 bits
        inspect_ds = inspect_dataloader(self.cfg, self.quantization_ds)
        
        log_to_file(self.output_dir, f"\n8-bits activations quantized model (config file parameters), SNR analysis (dB):")
        _, list_act_names_8bits, list_act_SNR_8bits, _ = tensors_inspection(self.cfg, float_model_path=onnx_flp_model_path,
                                                                            quantized_model_path=str(self.w8a8_model_path),
                                                                            insp_set=inspect_ds, threshold_weights=None, 
                                                                            threshold_activation=None, data_reader_cls=self.data_reader_cls, 
                                                                            output_dir=self.output_dir)

        # 2nd quantization in full w8a16 + others parameters as specified in config yaml, 
        # CalibMovingAverage previously forced to False
        self.cfg = set_weightType(self.cfg, type_override='Int8')
        self.cfg = set_activType(self.cfg, type_override='Int16')
        if self.use_external_quantizer:
            self.qk_config = set_qk_config(cfg=self.cfg, AdaQuant=self.AdaQuant, Qmn=self.Qmn, 
                                           extra_options=self.extra_options, weight_type_override='Int8', activ_type_override='Int16', 
                                           model_path=getattr(self.model, "model_path", None), **self.adaquant_options)
        log_to_file(self.output_dir, f"\nQuantization in full w8a16 + parameters specified in config file:")
        log_for_debug(cfg=self.cfg, output_dir=self.output_dir)
        
        # at this step either the model was in ONNX in the cfg file or it was converted to ONNX
        self.q_method()

        # Evaluation of full w8a16 quantized model
        print("Evaluation of full w8a16 quantized model..........")
        evaluator = self.onnx_evaluator_cls(cfg=self.cfg,
                                       model=self.quantized_model,
                                       dataloaders=self.dataloaders)
        metric_base_quant = evaluator.evaluate()
        metric_base_quant = self._postproc_evaluation_metric(metric_base_quant)
        # For validation/debug, we save full w8a16 bits model
        shutil.copy(getattr(self.quantized_model, 'model_path'), self.w8a16_model_path)

        # In the unlikely case (but possible) where w8a16 would be better than float, we take float metric for reference else w8a16 metric
        metric_base_quant = min(metric_base_quant, metric_float)
        if metric_ref_quant >= metric_base_quant - self.tolerance:
            log_to_file(self.output_dir, f"\nModel quantized in full w8a8 already has an quality metric higher than the target value (including tolerance)." 
                        f" No need to search which activations should move to 16 bits. Execution completed.")
            return
        
        # Inspect tensors activation 16 bits
        log_to_file(self.output_dir, f"\n16-bits activations quantized model (config file parameters), SNR analysis (dB):")
        _, list_act_names_16bits, list_act_SNR_16bits, _ = tensors_inspection(self.cfg, float_model_path=onnx_flp_model_path, 
                                                                              quantized_model_path=str(self.w8a16_model_path),
                                                                              insp_set=inspect_ds, threshold_weights=None, 
                                                                              threshold_activation=None, data_reader_cls=self.data_reader_cls,
                                                                              output_dir=self.output_dir)
        
        if any(lst is None for lst in [list_act_names_8bits, list_act_SNR_8bits, list_act_names_16bits, list_act_SNR_16bits]): 
            print("[WARNING] : One of the activation inspection lists is None. No activation ranking will be performed.")
            print("[WARNING] : Check if the model has activations and if the inspection dataloader is correctly set up.")
            print("Execution stopped. No mixed precision quantization on activations will be performed.")
            log_to_file(self.output_dir, f"\nExecution stopped. No mixed precision quantization on activations will be performed "
                        f"due to missing inspection data.")
            return
        
        # Layer ranking
        activation_rank = activation_ranking(onnx_model_path_quant=str(self.w8a16_model_path),
                                            act_names_8bits=list_act_names_8bits, act_names_16bits=list_act_names_16bits,
                                            act_SNR_8bits=list_act_SNR_8bits, act_SNR_16bits=list_act_SNR_16bits)
        log_for_debug(cfg=self.cfg, q_mode=self.q_mode, output_dir=self.output_dir, layer_rank=activation_rank)
        ranked_act_names = [layer[0] for layer in activation_rank]

        # Reset to baseline activation bit-width: INT8
        self.cfg = set_weightType(self.cfg, type_override='Int8')
        self.cfg = set_activType(self.cfg, type_override='Int8')
        if self.use_external_quantizer:
            self.qk_config = set_qk_config(cfg=self.cfg, AdaQuant=self.AdaQuant, Qmn=self.Qmn, 
                                           extra_options=self.extra_options, weight_type_override='Int8', activ_type_override='Int8', 
                                           model_path=getattr(self.model, "model_path", None), **self.adaquant_options)

        # Need an InferenceSession object to enter search function
        onnx_flp_model = load_model_from_path(self.cfg, onnx_flp_model_path)
        self._search_activation_bit_width(onnx_flp_model=onnx_flp_model, a_tensor_names=ranked_act_names, ref_metric=metric_base_quant,
                                          out_model_name=self.root_model_name + self.common_suffix)
        self._select_and_save_mixed_precision_model()
        print('Full_auto_w8a8a16 execution on activations completed')


    def _inspection(self):
        """
        Generate inspection metrics for quantization.
            1. Quantize with parameters specified in yaml
            2. Generate weights and activation tensors inspection metrics

        Inputs:

        Returns:
            log quantization inspection results
        """
        tmp_models_dir = pathlib.Path(os.path.join(self.output_dir, 'auxiliary_models'))
        if not os.path.isdir(tmp_models_dir):
            os.makedirs(tmp_models_dir)

        # quantization with parameters specified in config yaml
        log_to_file(self.output_dir, f"\nBaseline quantization with parameters specified in config file:")
        log_for_debug(cfg=self.cfg, output_dir=self.output_dir)

        self.q_method()

        # For validation/debug, we save the quantized model
        quantized_model_path = os.path.join(tmp_models_dir, "baseline_quantized_model.onnx")
        shutil.copy(getattr(self.quantized_model, 'model_path'), quantized_model_path)
        
        # During quantization, the floating point model was automatically converted to ONNX and upgraded to target opset if needed and possibly 
        # optimized. The obtained model will be used for inspection of weights and activations. 
        # It is saved in the auxiliary_models directory with the 'optimized_model.onnx' name.
        onnx_flp_model_path = os.path.join(tmp_models_dir, "optimized_model.onnx")

        inspect_ds = inspect_dataloader(self.cfg, self.quantization_ds)

        # Inspect tensors
        log_to_file(self.output_dir, f"\nBaseline quantized model (config file parameters), SNR analysis (dB):")
        selected_w_tensors_names, selected_act_tensors_names, selected_act_SNR, axis_per_channel_list = (
            tensors_inspection(self.cfg, float_model_path=onnx_flp_model_path,
                               quantized_model_path=quantized_model_path,
                               insp_set=inspect_ds, threshold_weights=None, threshold_activation=None,
                               data_reader_cls=self.data_reader_cls,
                               output_dir=self.output_dir))


    def _select_and_save_mixed_precision_model(self):
        """
        Selects and saves a mixed precision model that meets the specified metrics conditions and maximize the number of weights in w4 in mode
        full_auto_w4w8a8 or minimize the number of activations in w16 in mode full_auto_w8a8a16.
            
        """
        selected_model_path, target_path = select_and_save_mixed_precision_model(cfg=self.cfg, q_mode=self.q_mode, output_dir=self.output_dir)
        log_to_file(self.output_dir, f"\nSelected mixed precision model: {selected_model_path} is saved as {target_path}")
        print(f"Selected mixed precision model {selected_model_path} is saved as: {target_path}")
        model_quant = onnx.load(target_path)
        self.quantized_model = onnxruntime.InferenceSession(model_quant.SerializeToString())
        setattr(self.quantized_model, 'model_path', target_path)


    def _run_quantization(self):
        """
        Executes the quantization process based on the selected operating mode.
        """
        if self.q_mode is None or self.q_mode == 'default':
            self.q_method()
        elif self.q_mode == 'inspection':
            self._inspection()
        elif self.q_mode == 'full_auto_w4w8a8':
            print("Full auto on weights on-going.....")
            self._full_auto_w4w8a8()
        elif self.q_mode == 'full_auto_w8a8a16':
            print("Full auto on activations on-going.....")
            self._full_auto_w8a8a16()
        else:
            raise ValueError(f"Invalid quantization operating mode: {self.q_mode}")

    def quantize(self):
        """
        Executes the full quantization process.

        Returns:
            object: The quantized model (ONNX or TensorFlow).
        """
        print("[INFO] : Quantizing the model ... This might take few minutes ...")
        self._prepare_quantization()    # Prepare the quantization process
        self._run_quantization()        # Run the quantization process
        print('[INFO] : Quantization complete.')
        return self.quantized_model     # Return the quantized model