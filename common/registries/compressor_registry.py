# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
from collections import namedtuple
from common.registries.registry import Registry


class CompressorRegistry(Registry):
    """
    Registry for compressor classes.

    Each entry is uniquely identified by a tuple:
        (compressor_name, framework, use_case)

    Compressors should accept: cfg
    """

    def __init__(self):
        super().__init__()
        self._registry_key = namedtuple(
            'CompressorKey', ['compressor_name', 'framework', 'use_case']
        )

    def register(self, compressor_name, framework, use_case):
        """
        Decorator to register a compressor class.
        """
        def wrap(cls):
            key = self._registry_key(
                compressor_name=compressor_name or cls.__name__,
                framework=framework,
                use_case=use_case
            )
            if key in self._registry_dict:
                raise KeyError(f"Compressor {key} is already registered.")
            self._registry_dict[key] = cls
            return cls
        return wrap

    def get(self, compressor_name, framework, use_case):
        """
        Return the compressor class (not instantiated).
        """
        key = self._registry_key(
            compressor_name=compressor_name,
            framework=framework,
            use_case=use_case
        )
        if key not in self._registry_dict:
            raise KeyError(
                f"Compressor {compressor_name} for use_case {use_case} with framework {framework} not found."
            )
        return self._registry_dict[key]

# ---------------------------
# Global registry instance
COMPRESSOR_WRAPPER_REGISTRY = CompressorRegistry()
