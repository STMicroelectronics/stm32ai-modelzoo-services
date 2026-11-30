#  *---------------------------------------------------------------------------------------------*/
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import pathlib, os
from copy import deepcopy
import onnxruntime

# Import necessary libraries
from omegaconf import DictConfig
from munch import DefaultMunch

# Import utility functions and modules
from .quant_utils import define_extra_options, quant_optimization

from quark.onnx import AdaQuantConfig
from quark.onnx import Int8Spec, UInt8Spec, Int16Spec, UInt16Spec, XInt8Spec
from quark.onnx import CalibMethod, QConfig, QLayerConfig, QuantGranularity 
from quark.onnx import ScaleType
from quark.onnx.quantization.config.data_type import Int16
#from quark.shares.data_type import BaseDataType
from quark.common.data_type import BaseDataType
from quark.onnx import ModelQuantizer
from common.utils import get_full_model_path
import onnx


class XInt16Spec(Int16Spec):
    """
    Quantization specification for int16 tensors with power-of-2 scaling.
    """

    def __init__(
        self,
        symmetric: bool = True,
        scale_type: ScaleType = ScaleType.PowerOf2,
        calibration_method: CalibMethod = CalibMethod.MinMSE,
        quant_granularity: QuantGranularity = QuantGranularity.Tensor,
        data_type: type[BaseDataType] = Int16
    ):
        super().__init__(symmetric, scale_type, calibration_method, quant_granularity, data_type)

def quark_cuda_available() -> bool:
    try:
        providers = onnxruntime.get_available_providers()
        return "CUDAExecutionProvider" in providers
    except Exception:
        return False
    
def set_AdaQuant(cfg: DictConfig = None):
    """
        Sets the AdaQuant parameter on the provided configuration.
        Args: 
            cfg (DictConfig): Configuration object for quantization
    """
    AdaQuant = cfg.quantization.onnx_quant_parameters.AdaQuant if cfg.quantization.onnx_quant_parameters else False
    AdaQuant = AdaQuant if AdaQuant else False
    return AdaQuant

def set_Qmn(cfg: DictConfig = None):
    """
        Sets the Qmn parameter on the provided configuration.
        Args: 
            cfg (DictConfig): Configuration object for quantization
    """
    Qmn = cfg.quantization.onnx_quant_parameters.Qmn if cfg.quantization.onnx_quant_parameters else False
    Qmn = Qmn if Qmn else False
    return Qmn

def set_weightType(cfg: DictConfig = None, type_override='Int8'):
    """
        Sets the weightType parameter on the provided configuration.
        Args: 
            cfg (DictConfig): Configuration object for quantization
            type_override (str): Type to override the weightType
    """
    if cfg.quantization.onnx_quant_parameters is None:
        cfg.quantization.onnx_quant_parameters = DefaultMunch(None, {'weightType': type_override})
    elif cfg.quantization.onnx_quant_parameters.weightType:
        cfg.quantization.onnx_quant_parameters.weightType = type_override
    return cfg

def set_activType(cfg: DictConfig = None, type_override='Int8'):
    """
        Sets the activType parameter on the provided configuration.
        Args: 
            cfg (DictConfig): Configuration object for quantization
            type_override (str): Type to override the activType
    """
    if cfg.quantization.onnx_quant_parameters is None:
        cfg.quantization.onnx_quant_parameters = DefaultMunch(None, {'activType': type_override})
    elif cfg.quantization.onnx_quant_parameters.activType:
        cfg.quantization.onnx_quant_parameters.activType = type_override
    return cfg
        
def use_external_quantizer(cfg: DictConfig = None, AdaQuant=False, Qmn=False):
    """
        Determines whether to use an external quantizer (AMD-quark) based on the configuration.
        Args: 
            cfg (DictConfig): Configuration object for quantization
            AdaQuant (bool): Whether AdaQuant algorithm is selected
            Qmn (bool): Whether Qmn algorithm is selected
        Returns:
            bool: True if AMD-quark should be used, False otherwise.
    """
    # only use external quantizer under some conditions: 
    use_external = False
    use_external |= AdaQuant
    use_external |= Qmn
    use_external &= not (cfg.quantization.onnx_quant_parameters.weightType in ['Int4', 'UInt4'] if cfg.quantization.onnx_quant_parameters else False)
    use_external &= not (cfg.quantization.onnx_quant_parameters.activType in ['Int4', 'UInt4'] if cfg.quantization.onnx_quant_parameters else False)

    # don't use external quantizer for mixed precision on weights 4 bits / 8 bits quantization (not supported for now).
    use_external = False if cfg.quantization.operating_mode == 'full_auto_w4w8a8' else use_external

    return use_external

def set_qk_config(cfg: DictConfig = None, AdaQuant=False, Qmn=False, extra_options: dict = None, weight_type_override=None, activ_type_override=None, num_iterations: int = 500, batch_size: int = 1, update_bias: bool = False, fold_batch_norm_after_concat: bool | None = None, model_path=None, enable_quark_patches: bool = False):
    """
        Prepares the amd-quark quantization configuration from cfg.
        Args: 
            cfg (DictConfig): Configuration object for quantization
            AdaQuant (bool): Whether AdaQuant algorithm is selected
            Qmn (bool): Whether Qmn algorithm is selected
            extra_options (dict): Additional options for the configuration
            weight_type_override (str): Type to override the weightType for this configuration
            activ_type_override (str): Type to override the activType for this configuration
            num_iterations: AdaQuant iterations; defaults to 500.
            batch_size: AdaQuant batch size; defaults to 1.
            update_bias: Whether AdaQuant updates biases; defaults to False.
            fold_batch_norm_after_concat: Default for after-Concat BN folding (FoldBatchNormAfterConcat);
                None enables only asymmetric int8 activations. Direct folding is always attempted.
            model_path: Optional ONNX model to inspect for float16 initializers.
            enable_quark_patches: Default for the opt-in EnableQuarkPatches compatibility corrections.
        Returns:
            QConfig: Configuration object for AMD-quark quantization
    """
    extra_options = deepcopy(define_extra_options(cfg=cfg) if extra_options is None else extra_options)
    patches_enabled = extra_options.setdefault("EnableQuarkPatches", enable_quark_patches)
    # List of algos to be used 
    algo_config=[]       

    # Quantizer weights and activations algorithms: adaptive quantization, adapt the scales of weights and activations 
    # during quantization to better preserve the accuracy at low bit-widths. 
    if AdaQuant:
        use_gpu = quark_cuda_available()
        optim_device = "cuda" if use_gpu else "cpu"
        infer_device = "cuda:0" if use_gpu else "cpu"

        print(f"[INFO] : Quark AdaQuant device selection -> optim_device={optim_device}, infer_device={infer_device}")

        adaquant_algo = AdaQuantConfig(
            learning_rate=0.00001,
            num_iterations=num_iterations, # between 100 and 2000 iterations usually enough, can be adapted based on model size and accuracy target. 
            batch_size=batch_size,
            update_bias=update_bias,
            optim_device=optim_device,
            infer_device=infer_device,
        )
        algo_config.append(adaquant_algo)
    
    # Weight ans Activation spec selection and update
    weight_type = cfg.quantization.onnx_quant_parameters.weightType if cfg.quantization.onnx_quant_parameters else 'Int8'
    weight_type = weight_type if weight_type is not None else 'Int8'
    weight_type = weight_type_override if weight_type_override is not None else weight_type
    if weight_type in ['Int8', 'UInt8']:
        if Qmn:
            weight_spec = XInt8Spec()
        else:             
            weight_spec = Int8Spec() if weight_type == 'Int8' else UInt8Spec()
    elif weight_type in ['Int16', 'UInt16']:
        if Qmn:
            weight_spec = XInt16Spec()
        else:
            weight_spec = Int16Spec() if weight_type == 'Int16' else UInt16Spec()
    elif weight_type in ['Int4', 'UInt4']:
        raise ValueError(f"Unsupported weight type : {weight_type} with amd-quark. Review your config yaml file at section"
                                                    f"onnx_quant_parameters. Only 8/16 bits are supported so far.")
    else:
        raise ValueError(f"Unknown weight type : {weight_type} with amd-quark. Review your config yaml file at section"
                                                    f"onnx_quant_parameters. Only 8/16 bits are supported so far.")
    
    activ_type = cfg.quantization.onnx_quant_parameters.activType if cfg.quantization.onnx_quant_parameters else 'Int8'
    activ_type = activ_type if activ_type is not None else 'Int8'
    activ_type = activ_type_override if activ_type_override is not None else activ_type
    if activ_type in ['Int8', 'UInt8']:
        if Qmn:
            activation_spec = XInt8Spec()
        else:
            activation_spec = Int8Spec() if activ_type == 'Int8' else UInt8Spec()
    elif activ_type in ['Int16', 'UInt16']:
        if Qmn:
            activation_spec = XInt16Spec()
        else: 
            activation_spec = Int16Spec() if activ_type == 'Int16' else UInt16Spec()
    elif activ_type in ['Int4', 'UInt4']:
        raise ValueError(f"Unsupported activation type : {activ_type} with amd-quark. Review your config yaml file at section"
                                                    f"onnx_quant_parameters. Only 8/16 bits are supported so far.")
    else:
        raise ValueError(f"Unknown activation type : {activ_type} with amd-quark. Review your config yaml file at section"
                                                    f"onnx_quant_parameters. Only 8/16 bits are supported so far.")
    
    granularity = QuantGranularity.Channel if cfg.quantization.granularity=='per_channel' else QuantGranularity.Tensor
    weight_spec.set_quant_granularity(granularity)

    # Extra options settings
    if patches_enabled:
        extra_options.setdefault("CalibrateBiasClipping", True)
        extra_options.setdefault("ConvertBNToConv", True)
    if patches_enabled and model_path and str(model_path).lower().endswith(".onnx") and "ConvertFP16ToFP32" not in extra_options:
        model_proto = onnx.load(model_path)
        if any(i.data_type == onnx.TensorProto.FLOAT16 for i in model_proto.graph.initializer):
            extra_options["ConvertFP16ToFP32"] = True
            print(f"[INFO] : Detected float16 initializers in '{model_path}'. Enabling ConvertFP16ToFP32.")
    
    # AlignSlice defaults on only with repository patches enabled.
    # Keeps Slice quantization parameters consistent across its input and output.
    extra_params = {
        "AlignSlice": bool(extra_options.get("AlignSlice", patches_enabled)),
        "FoldRelu": True,
        "AlignConcat": bool(extra_options.get("AlignConcat", True)),
        "LogSeverityLevel": 3,
        "FoldBatchNorm": True,
    }
    
    if Qmn:
        # additional settings necessary for Qmn quantization with power-of-2 scaling
        extra_params["EnableNPUCnn"] = False # mandatory to have per-channel        
    else:
        # in Qmn symmetric is already managed in type definition but this is not true for pure scale, offset
        weight_spec.set_symmetric(extra_options.get("WeightSymmetric", True))
        activation_spec.set_symmetric(extra_options.get("ActivationSymmetric", False))

    if patches_enabled and "FoldBatchNormAfterConcat" not in extra_options:
        if fold_batch_norm_after_concat is None:
            fold_batch_norm_after_concat = activ_type in ("Int8", "UInt8") and not activation_spec.symmetric
            print(
                f"[INFO] : Automatic FoldBatchNormAfterConcat={fold_batch_norm_after_concat} "
                f"(activations={activ_type}, symmetric={bool(activation_spec.symmetric)}, Qmn={Qmn})."
            )
        extra_options["FoldBatchNormAfterConcat"] = fold_batch_norm_after_concat

    extra_options["ConvertClipToRelu"] = False # if True does not fuse clips but convert them to Relu that are not fused
    extra_options["RemoveQDQConvClip"] = False
    extra_options["RemoveQDQConvRelu"] = False
    extra_options['RemoveQDQConvLeakyRelu'] = False
    extra_options['RemoveQDQConvPRelu'] = False

    # set calibration method for weights and activations
    if cfg.quantization.onnx_quant_parameters:
        calibration_param = cfg.quantization.onnx_quant_parameters.calibrate_method
    else: 
        calibration_param = None

    if calibration_param is None:
        calibration_method = CalibMethod.MinMax
    elif calibration_param == "MinMax":
        calibration_method = CalibMethod.MinMax
    elif calibration_param == "Entropy":
        calibration_method = CalibMethod.Entropy
    elif calibration_param == "Percentile":
        calibration_method = CalibMethod.Percentile
    else:
        raise ValueError(f"Unsupported calibration method: {calibration_param} with amd-quark. Review your config yaml file at section"
                        f"quantization_parameters. Only MinMax or Entropy or Percentile are supported so far.")
    
    if not Qmn:
    # Qmn calibration method is already defined in Xint type definition. It is MinMSE and it works 
    # most of the time better than simple MinMax. So if Qmn we keep default MinMSE else we overwrite with user selection if any
        activation_spec.set_calibration_method(calibration_method=calibration_method)
        weight_spec.set_calibration_method(calibration_method=calibration_method)

    # set default values in case parameters are not defined in the config yaml file
    exclude_nodes_list = cfg.quantization.onnx_quant_parameters.nodes_to_exclude if cfg.quantization.onnx_quant_parameters else None
    op_types_to_quantize = cfg.quantization.onnx_quant_parameters.op_types_to_quantize if cfg.quantization.onnx_quant_parameters else None
    bias_quantization = extra_options.get("QuantizeBias", True)
    calibMvAvg = extra_options.get("CalibMovingAverage", False)
    
    # set amd-quark algo configuration based on previously set parameters and algo selection
    config = QConfig(
        global_config=QLayerConfig(activation=activation_spec, weight=weight_spec),
        exclude=exclude_nodes_list,
        algo_config=algo_config,
        extra_options=extra_options,
        OpTypesToQuantize=op_types_to_quantize,
        QuantizeAllOpTypes=True if not op_types_to_quantize else False,
        QuantizeBias=bias_quantization,
        CalibMovingAverage=calibMvAvg,
        **extra_params
    )

    return config

def external_quantization(cfg: DictConfig=None, qk_config=None, opset_model=None, data=None, output_dir: str=None):
    """ 
        Performs external quantization using the AMD-quark ModelQuantizer.
        Args:
            cfg: Configuration object for quantization.
            qk_config: Configuration for the AMD-quark quantizer.
            opset_model: Path to the ONNX model with the updated opset.
            data: Data to be used for quantization.
            output_dir: Directory where the quantized model will be saved.

        Returns:
            The quantized ONNX model as an onnxruntime.InferenceSession object.
    """
    tmp_models_dir = pathlib.Path(os.path.join(output_dir, 'auxiliary_models'))
    if not os.path.isdir(tmp_models_dir):
        os.makedirs(tmp_models_dir)

    qk_quantized_model_path = get_full_model_path(cfg=cfg, output_extension="onnx", action="quantization")
    from .quark_patches import quark_patches

    patch_options = qk_config.extra_options.get("extra_options", {})
    quark_config = deepcopy(qk_config)
    repo_options = ("EnableQuarkPatches", "FoldBatchNormAfterConcat", "CalibrateBiasClipping")
    # ####### BEGIN ACCUMULATOR RANGE #######
    repo_options += ("AccumulatorRange",)
    # ####### END ACCUMULATOR RANGE #######
    for name in repo_options:
        quark_config.extra_options.get("extra_options", {}).pop(name, None)
    with quark_patches(patch_options, data=data):
        # ####### BEGIN ACCUMULATOR RANGE #######
        if patch_options.get("AccumulatorRange", False):
            from .accumulator_range import fix_accumulator_range, optimize_accumulator_range

            def bit_width(name):
                parameters = getattr(cfg.quantization, "onnx_quant_parameters", None)
                return 16 if "16" in str(getattr(parameters, name, None)) else 8

            aligned_path = os.path.join(tmp_models_dir, pathlib.Path(opset_model).stem + "_aligned.onnx")
            aligned_count = fix_accumulator_range(
                str(opset_model), aligned_path, act_bits=bit_width("activType"), weight_bits=bit_width("weightType"),
            )
            if aligned_count:
                print(f"[INFO] : Accumulator range: aligned the weight signs of {aligned_count} layers.")
                opset_model = aligned_path
        # ####### END ACCUMULATOR RANGE #######
        optimised_model_path = quant_optimization(opset_model, tmp_models_dir)
        qk_quantizer = ModelQuantizer(quark_config)
        qk_quantizer.quantize_model(optimised_model_path, qk_quantized_model_path, data)
        # ####### BEGIN ACCUMULATOR RANGE #######
        if patch_options.get("AccumulatorRange", False):
            from .accumulator_range import accumulator_calibration_samples

            samples, input_name = accumulator_calibration_samples(data)
            correction = optimize_accumulator_range(qk_quantized_model_path, samples=samples, input_name=input_name)
            if correction.aligned_layers:
                print(f"[INFO] : Accumulator range: aligned the integer weight signs of {correction.aligned_layers} layers.")
            if correction.widened_layers:
                print(f"[INFO] : Accumulator range: widened the weight scale of {correction.widened_layers} operators.")
            if correction.widened_activations:
                print(f"[INFO] : Accumulator range: widened {correction.widened_activations} activation scales.")
        # ####### END ACCUMULATOR RANGE #######
     
    available_providers = onnxruntime.get_available_providers()
    print(f"[INFO] : ONNX Runtime available providers: {available_providers}")

    if "CUDAExecutionProvider" in available_providers:
        session_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        session_providers = ["CPUExecutionProvider"]

    try:
        qk_model = onnxruntime.InferenceSession(
            qk_quantized_model_path,
            providers=session_providers,
        )
    except Exception as e:
        print(f"[WARNING] : Failed to create CUDA session, falling back to CPU. Reason: {e}")
        qk_model = onnxruntime.InferenceSession(
            qk_quantized_model_path,
            providers=["CPUExecutionProvider"],
        )

    try:
        qk_model.get_inputs()
    except Exception as e:  
        print(f"[ERROR] : An error occurred while quantizing the model: {e}")
        return None
    
    print("Quantized model path:", qk_quantized_model_path)
    setattr(qk_model, 'model_path', qk_quantized_model_path)
    
    return qk_model
