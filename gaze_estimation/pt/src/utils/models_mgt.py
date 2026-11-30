#  /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

def ai_runner_invoke(image_processed, ai_runner_interpreter):
    """
    Docstring for ai_runner_invoke
    
    Args:
        image_processed (tf.Tensor): input images
        ai_runner_interpreter: ai_runner object to be invoked on input images
    Returns:
        prediction outputs
    """
    preds, _ = ai_runner_interpreter.invoke(image_processed)
    nb_class = preds[0].shape[-1]
    return preds[0].reshape([-1, nb_class])