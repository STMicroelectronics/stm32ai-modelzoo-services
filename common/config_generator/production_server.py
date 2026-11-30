# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Serve the packaged configurator through Waitress with access logging."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Iterable

from waitress import serve

from common.config_generator.app import app


APPLICATION_PATH = "/st-edge-ai-model-configurator/"
LOGGER = logging.getLogger("yaml_generator.access")


class ProductionMiddleware:
    """Redirect the root URL and log each WSGI response status."""

    def __init__(self, application: Callable[..., Iterable[bytes]]) -> None:
        """Wrap a WSGI application served under the configurator path."""

        self.application = application

    def __call__(
        self,
        environ: dict[str, Any],
        start_response: Callable[..., Any],
    ) -> Iterable[bytes]:
        """Dispatch one WSGI request, capture its status, and log access."""

        path = str(environ.get("PATH_INFO") or "/")
        method = str(environ.get("REQUEST_METHOD") or "GET")
        remote_address = str(environ.get("REMOTE_ADDR") or "-")
        status = "302 Found" if path == "/" else "500 Internal Server Error"

        def capture_status(response_status: str, headers: Any, exc_info: Any = None):
            nonlocal status
            status = response_status
            return start_response(response_status, headers, exc_info)

        if path == "/":
            response = start_response(
                status,
                [("Location", APPLICATION_PATH), ("Content-Length", "0")],
            )
            del response
            result: Iterable[bytes] = [b""]
        else:
            result = self.application(environ, capture_status)

        LOGGER.info('%s "%s %s" %s', remote_address, method, path, status)
        return result


def run() -> None:
    """Start Waitress using host and port values from the environment."""

    host = os.environ.get("YAML_GENERATOR_HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("YAML_GENERATOR_PORT", "8050"))
    except ValueError:
        port = 8050

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("waitress").setLevel(logging.WARNING)

    displayed_host = "127.0.0.1" if host == "0.0.0.0" else host
    print(
        f"Application URL: http://{displayed_host}:{port}{APPLICATION_PATH}",
        flush=True,
    )
    serve(ProductionMiddleware(app.server), host=host, port=port, threads=4)


if __name__ == "__main__":
    run()