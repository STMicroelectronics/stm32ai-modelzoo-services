# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from .quant_utils import (get_weights_activations_quant_type, define_extra_options, get_calibration_method,
                          update_bit_width, count_weights, weights_based_layer_ranking, composite_score_layer_ranking,
                          count_activations, activation_ranking, inspect_dataloader, save_mixed_precision_model,
                          step_values_list_generator, log_for_debug, get_quantized_model_path,
                          select_and_save_mixed_precision_model, quant_optimization)
from .quant_tools import tensors_inspection, onnx_tensor_names
from .onnx_quantizer import (quantize_onnx, update_opset, quantize_keras_model, quantize_onnx_model, 
                             convert_to_onnx_opset, fold_and_save)
from .external_quant_utilities import (XInt16Spec, set_qk_config, set_AdaQuant, set_Qmn, use_external_quantizer, 
                                       external_quantization, set_weightType, set_activType)
from .weights_optimization import zero_non_significant_weights
from .quantization_dataset_search import quantization_dataset_search
from .quark_patches import (
    _patch_fold_batch_norm_after_concat,
    _patch_fold_batch_norm,
    _patch_convert_reduce_mean_to_global_avg_pool,
    _patch_split_large_kernel_pool,
    _patch_convert_bn_to_conv,
    _patch_onnxslim_slice_shape_data, _patch_limit_weight_scale_for_int32_bias, _patch_align_slice,
)
from .onnx_quantizer_base import BaseOnnxPTQQuantizer
from .tf_quantizer_base import BaseTFLitePTQQuantizer
from .datareaders import DataReader
# ####### BEGIN ACCUMULATOR RANGE #######
from .accumulator_range import (
    fix_accumulator_range, limit_accumulator_range, optimize_accumulator_range, correct_quantized_model,
    clamp_bits,
)
# ####### END ACCUMULATOR RANGE #######
