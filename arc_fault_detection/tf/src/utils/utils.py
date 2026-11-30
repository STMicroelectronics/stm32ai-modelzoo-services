# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

def ai_runner_invoke(data, ai_runner_interpreter):
    """Runs one on-target/emulated inference and returns the raw model output for a single sample."""
    preds, _ = ai_runner_interpreter.invoke(data)
    return preds[0]
