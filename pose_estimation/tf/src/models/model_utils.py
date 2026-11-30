# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2024 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/


def prepare_kwargs_for_model(cfg):
    """
    Extract model-specific keyword arguments from the config for pose estimation models.
    Args:
        cfg: The configuration object (OmegaConf or dict).
    Returns:
        dict: Model-specific keyword arguments.
    """
    # Example extraction logic, adapt as needed for your config structure
    
    model_kwargs = {
        'alpha': getattr(cfg.model, 'alpha', 1.0),
        'nb_keypoints': getattr(cfg.dataset, 'keypoints', 17),
        'pretrained': getattr(cfg.model, 'pretrained', True),
        'model_type': getattr(cfg.model, 'model_type', None),
        'final_activation': getattr(cfg.model, 'final_activation', None),
        'input_shape': getattr(cfg.model, 'input_shape', None),
    }
    return model_kwargs


def transfer_compatible_weights(model, pretrained_model):
    """
    Copies the weights of a pretrained model into a model with the same architecture but another
    number of keypoints. All the weights are transferred except the ones of the output head
    (output convolution and its batch normalization), whose last dimension is the number of keypoints
    and which keep their initial values.

    Args:
        model: The model to initialize.
        pretrained_model: The pretrained model.

    Returns:
        (transferred, reinitialized): names of the layers whose weights were copied / kept.

    Raises:
        ValueError: if the two architectures differ in a way that is not explained by the number of keypoints.
    """
    layers, pretrained_layers = model.layers, pretrained_model.layers
    if len(layers) != len(pretrained_layers) or any(type(a) is not type(b) for a, b in zip(layers, pretrained_layers)):
        raise ValueError("the architectures of the model and of the pretrained model are different")

    nb_kpts, pretrained_nb_kpts = model.outputs[0].shape[-1], pretrained_model.outputs[0].shape[-1]

    plan = []   # (layer, pretrained weights) to copy
    reinitialized = []
    for layer, pretrained_layer in zip(layers, pretrained_layers):
        weights, pretrained_weights = layer.get_weights(), pretrained_layer.get_weights()
        if not weights:
            continue
        if len(weights) == len(pretrained_weights) and all(w.shape == p.shape for w, p in zip(weights, pretrained_weights)):
            plan.append((layer, pretrained_weights))
        elif len(weights) == len(pretrained_weights) and all(
                w.shape[:-1] == p.shape[:-1] and w.shape[-1] == nb_kpts and p.shape[-1] == pretrained_nb_kpts
                for w, p in zip(weights, pretrained_weights)):
            reinitialized.append(layer.name)
        else:
            raise ValueError(f"the weights of layer '{layer.name}' do not match the ones of the pretrained model")

    for layer, pretrained_weights in plan:
        layer.set_weights(pretrained_weights)

    return [layer.name for layer, _ in plan], reinitialized