###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
CLI entry point for STM AI runner
"""

import sys


from stm_ai_runner.ai_run import ai_run_main


if __name__ == "__main__":
    sys.exit(ai_run_main())
