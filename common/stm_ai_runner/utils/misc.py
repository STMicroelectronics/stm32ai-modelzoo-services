###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
Misc function

Version: 1.0

# Description

Set of utility functions.

# History

- 1.0: Initial version

"""


def truncate_middle(s: str, maxlen: int, marker: str = "...") -> str:
    """Truncate a string by keeping its beginning and end.

    Parameters
    ----------
    s : str
        String to truncate.
    maxlen : int
        Maximum length of the returned string. Non-positive values return an
        empty string.
    marker : str
        Text inserted between the retained beginning and end. If the marker
        is at least as long as ``maxlen``, it is truncated to ``maxlen``.

    Returns
    -------
    str
        The original string when its length does not exceed ``maxlen``;
        otherwise, a string no longer than ``maxlen`` containing the marker
        and parts of both ends of ``s``.

    Examples
    --------
    >>> truncate_middle("abcdefghijklmnopqrstuvwxyz", 10)
    'abc...xyz'
    """
    if maxlen <= 0:
        return ""
    if len(s) <= maxlen:
        return s

    if len(marker) >= maxlen:
        return marker[:maxlen]

    keep = maxlen - len(marker)
    left = keep // 2
    right = keep - left

    return s[:left] + marker + s[-right:]


truncate_name = truncate_middle
