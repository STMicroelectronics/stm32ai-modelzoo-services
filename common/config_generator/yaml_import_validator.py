# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Validate one YAML file with its use-case parser in an isolated process."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import traceback

from hydra.conf import HydraConf, RuntimeConf
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict


def initialize_hydra(output_dir: Path) -> None:
    """Initialize the minimal Hydra runtime state required by use-case parsers."""

    hydra_config = OmegaConf.create(
        {"hydra": OmegaConf.structured(HydraConf)}
    )
    with open_dict(hydra_config.hydra):
        hydra_config.hydra.runtime = OmegaConf.structured(
            RuntimeConf(
                cwd=str(Path.cwd()),
                output_dir=str(output_dir),
            )
        )
    HydraConfig.instance().set_config(hydra_config)


def main() -> None:
    """Load CLI arguments, import the selected parser, and validate the YAML.

    Arguments are the YAML path, parser module name, and services repository
    root, in that order.
    """

    yaml_path = Path(sys.argv[1]).resolve()
    parser_module_name = sys.argv[2]
    repo_root = Path(sys.argv[3]).resolve()
    sys.path.insert(0, str(repo_root))

    initialize_hydra(yaml_path.parent)

    utils_module = importlib.import_module(parser_module_name)
    get_config = getattr(utils_module, "get_config")
    user_config = OmegaConf.load(yaml_path)
    with open_dict(user_config):
        user_config.pop("hydra", None)
    get_config(user_config)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        message = str(error).strip() or error.__class__.__name__
        print(f"VALIDATION_ERROR: {message}", file=sys.stderr)
        raise SystemExit(1) from error
