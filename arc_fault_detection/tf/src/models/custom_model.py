# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from tensorflow import keras
from tensorflow.keras import layers

# custom model example : replace the current layers with your own topology


def get_custom_model(input_shape: tuple[int] = (4, 256, 1),
                      num_classes: int = 2,
                      dense_units: int = 16,
                      dropout: float = None,
                      **kwargs):
    '''
    Builds and returns a custom Keras model for Arc Fault Detection.

    Args:
        input_shape (tuple[int]): shape of the input data (n_channels, seq_len, 1).
        num_classes (int): number of output classes.
        dense_units (int): number of units in the hidden Dense layer.
        dropout (float): dropout rate applied before the output layer.
        kwargs: additional keyword arguments for model building.

    Returns:
        model (keras.Model): the constructed Keras model.
    '''
    inputs = keras.Input(shape=input_shape)
    # reshape to (n_channels, seq_len)
    x = layers.Reshape((input_shape[0], input_shape[1]))(inputs)

    # you can start defining your own model layers here
    # ---------------------------------------------------------------------------------------
    x = layers.BatchNormalization()(x)
    x = layers.Dense(dense_units, kernel_initializer='random_uniform')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    # ---------------------------------------------------------------------------------------

    if dropout:
        x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="custom_model")
    return model
