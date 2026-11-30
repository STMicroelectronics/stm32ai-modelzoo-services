# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/


class AutoDNNCompressor:
    """
    Base compressor class that wraps the autodnn compress function.

    Subclasses set the use_case and any extra keyword arguments
    passed to ``autodnn.compress()``.
    """

    use_case: str = None          # must be overridden by subclasses
    extra_kwargs: dict = None     # additional kwargs forwarded to compress()

    def __init__(self, cfg, **kwargs):
        """
        Args:
            cfg: Hydra / OmegaConf configuration object.
            **kwargs: Any additional keyword arguments stored for compress().
        """
        self.cfg = cfg
        self.extra_kwargs = {**(self.__class__.extra_kwargs or {}), **kwargs}

    def compress(self):
        """
        Run the AutoDNN compression pipeline.

        Returns:
            The result of ``autodnn.compress()``.
        """
        from autodnn import compress
        result = compress(cfg=self.cfg, usecase=self.use_case, **self.extra_kwargs)
        print(f'[INFO] : Compression complete for {self.use_case}.')
        return result
