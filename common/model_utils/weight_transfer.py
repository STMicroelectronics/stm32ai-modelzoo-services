# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/


def transfer_all_except_last_weighted_layer(target_model, source_model):
    """
    Transfer weights for all weighted layers except the final weighted layer.

    Layers are paired by weighted-layer order.

    No compatibility checks are performed before assignment: each paired layer
    is loaded directly with ``set_weights``.

    Returns:
        tuple[int, int, int, list[dict]]:
            (loaded_layers_count, mismatch_skipped_layers_count,
             excluded_last_layers_count, mismatch_details)
    """
    target_weighted_layers = [layer for layer in target_model.layers if layer.get_weights()]
    source_weighted_layers = [layer for layer in source_model.layers if layer.get_weights()]
    excluded_last_layers = 0

    if len(target_weighted_layers) <= 1 or len(source_weighted_layers) <= 1:
        return 0, 0, excluded_last_layers, []

    target_weighted_layers = target_weighted_layers[:-1]
    source_weighted_layers = source_weighted_layers[:-1]
    excluded_last_layers = 1

    loaded_layers = 0
    mismatch_skipped_layers = 0
    mismatch_details = []

    for idx, (target_layer, source_layer) in enumerate(zip(target_weighted_layers, source_weighted_layers)):

        target_weights = target_layer.get_weights()
        source_weights = source_layer.get_weights()

        # Accept optional bias differences (kernel-only <-> kernel+bias).
        if len(target_weights) == 1 and len(source_weights) == 2:
            if target_weights[0].shape == source_weights[0].shape:
                target_layer.set_weights([source_weights[0]])
                loaded_layers += 1
                continue
        if len(target_weights) == 2 and len(source_weights) == 1:
            if target_weights[0].shape == source_weights[0].shape:
                target_layer.set_weights([source_weights[0], target_weights[1]])
                loaded_layers += 1
                continue

        if len(target_weights) != len(source_weights):
            mismatch_skipped_layers += 1
            mismatch_details.append({
                'index': idx,
                'target_layer': target_layer.name,
                'source_layer': source_layer.name,
                'reason': 'weights_count_mismatch',
                'target_weights_count': len(target_weights),
                'source_weights_count': len(source_weights),
            })
            continue

        if any(tw.shape != sw.shape for tw, sw in zip(target_weights, source_weights)):
            mismatch_skipped_layers += 1
            mismatch_details.append({
                'index': idx,
                'target_layer': target_layer.name,
                'source_layer': source_layer.name,
                'reason': 'weights_shape_mismatch',
                'target_shapes': [tuple(tw.shape) for tw in target_weights],
                'source_shapes': [tuple(sw.shape) for sw in source_weights],
            })
            continue

        target_layer.set_weights(source_weights)
        loaded_layers += 1

    extra_count = abs(len(target_weighted_layers) - len(source_weighted_layers))
    mismatch_skipped_layers += extra_count
    if extra_count:
        mismatch_details.append({
            'index': -1,
            'target_layer': None,
            'source_layer': None,
            'reason': 'weighted_layers_count_mismatch',
            'target_weighted_layers_count': len(target_weighted_layers),
            'source_weighted_layers_count': len(source_weighted_layers),
            'count_difference': extra_count,
        })

    return loaded_layers, mismatch_skipped_layers, excluded_last_layers, mismatch_details