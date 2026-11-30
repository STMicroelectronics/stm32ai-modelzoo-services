#!/usr/bin/env python3
# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Validate the packaged UI bundle and launch the production server."""

import os
import re
import subprocess
import sys
from pathlib import Path


APPLICATION_PATH = "/st-edge-ai-model-configurator/"


def main() -> int:
    """Check packaged assets, start the UI server, and return its exit code."""

    script_dir = Path(__file__).resolve().parent
    backend_entry = script_dir / "common" / "config_generator" / "yaml_generator.py"
    frontend_dist = (
        script_dir
        / "common"
        / "config_generator"
        / "yaml-generator-ui"
        / "dist"
    )
    index_file = frontend_dist / "index.html"

    if not backend_entry.is_file():
        print(
            f"Could not find the YAML generator backend at {backend_entry}.",
            file=sys.stderr,
        )
        return 1

    if not index_file.is_file():
        print(
            f"The prebuilt UI is missing at {index_file}.",
            file=sys.stderr,
        )
        print(
            "Build and package yaml-generator-ui/dist before distribution.",
            file=sys.stderr,
        )
        return 1

    html = index_file.read_text(encoding="utf-8")
    missing_assets = []
    for asset_url in re.findall(r'(?:src|href)="([^"]+)"', html):
        if not asset_url.startswith(APPLICATION_PATH):
            continue
        asset_path = frontend_dist / asset_url[len(APPLICATION_PATH) :]
        if not asset_path.is_file():
            missing_assets.append(asset_path.name)

    if missing_assets:
        print("The prebuilt UI is incomplete:", file=sys.stderr)
        for asset_name in missing_assets:
            print(f"  - missing {asset_name}", file=sys.stderr)
        return 1

    environment = os.environ.copy()
    environment["YAML_GENERATOR_HOST"] = (
        environment.get("YAML_GENERATOR_HOST") or "127.0.0.1"
    )
    environment["YAML_GENERATOR_PORT"] = (
        environment.get("YAML_GENERATOR_PORT") or "8050"
    )

    return subprocess.run(
        [sys.executable, "-m", "common.config_generator.production_server"],
        cwd=script_dir,
        env=environment,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
