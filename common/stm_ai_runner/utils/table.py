###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
Basic table facilities

Version: 1.1

# Description

The TableWriter class is a utility for pretty-printing tabular data in a formatted table form.
It allows you to set headers, titles, formats, and add rows or separators to create a visually
appealing representation of data.

# History

- 1.0: Initial version
- 1.1: Added print function to print the table directly

"""


from io import StringIO
from typing import List, Union, Any, Iterable, Optional, Callable


def _to_str(items: Iterable[Any]) -> List[str]:
    """Convert a list of object to list of str"""  # noqa: DAR101,DAR201,DAR401
    converted_list: List[str] = []
    for item in items:
        try:
            converted_list.append(str(item))
        except Exception:  # pylint: disable=broad-except
            raise ValueError('<TableWriter> item can be not converted to str')
    return converted_list


_SUPPORTED_FMT = '.><^'


def _valid_fmt(fmt: str) -> str:
    """Check the supported fmt"""  # noqa: DAR101,DAR201,DAR401
    for c in fmt:
        if c not in _SUPPORTED_FMT:
            raise ValueError(f'<TableWriter> fmt {c} is not valid: Supported fmt: {_SUPPORTED_FMT}')
    return fmt


class TableWriter(StringIO):
    """Pretty-print tabular data (table form)"""  # noqa: DAR101,DAR201

    N_SPACE = 2
    C_SEP = '-'

    def __init__(self, indent: int = 0, csep: str = ' '):
        """Create the Table instance"""  # noqa: DAR101,DAR201
        self._header = []  # type: List[str]
        self._notes = []  # type: List[str]
        self._datas = []  # type: List[Union[List[str], str]]
        self._title = ''  # type: str
        self._fmt = ''  # type: str
        self._sizes = []  # type: List[int]
        self._indent = int(max(indent, 0))
        self._csep = csep
        super(TableWriter, self).__init__()

    def set_header(self, items: Union[List[Any], str]):
        """Set the name of the columns"""  # noqa: DAR101,DAR201
        items = self._update_sizes(items)
        self._header = items

    def set_title(self, title: str):
        """Set the title (optional)"""  # noqa: DAR101,DAR201
        self._title = title

    def set_fmt(self, fmt: str):
        """Set format description (optional)"""  # noqa: DAR101,DAR201
        self._fmt = _valid_fmt(fmt)

    def add_note(self, note: str):
        """Add a note (footer position)"""  # noqa: DAR101,DAR201
        self._notes.append(note)

    def add_row(self, items: Union[List[Any], Any]):
        """Add a row (list of item)"""  # noqa: DAR101,DAR201
        items = self._update_sizes(items)
        self._datas.append(items)

    def add_separator(self, value: str = C_SEP):
        """Add a separtor (line)"""  # noqa: DAR101,DAR201
        self._datas.append(value)

    def _update_sizes(self, items: Union[Iterable[Any], Any]) -> List[str]:
        """Update the sizes of the columns"""  # noqa: DAR101,DAR201,DAR401
        items = [items] if not isinstance(items, Iterable) else items
        items = _to_str(items)
        if len(self._sizes) == 0:
            self._sizes = [len(item) + TableWriter.N_SPACE for item in items]
        else:
            if len(items) > len(self._sizes):
                raise ValueError('Size of the provided row is invalid')
            for idx, item in enumerate(items):
                n_size_ = len(item) + TableWriter.N_SPACE
                self._sizes[idx] = max(n_size_, self._sizes[idx])
        return items

    def _write_row(self, items: List[str], fmt: str):
        """Create a formated row"""  # noqa: DAR101,DAR201
        nfmt = ['.'] * len(self._sizes)
        for i, val in enumerate(fmt):
            if i < len(nfmt):
                nfmt[i] = val
        row = ''
        c_sp = ' '
        extra_sp = c_sp * len(self._csep)
        for i, item in enumerate(items):
            # sup = self._sizes[i] - len(str(item))
            cs_ = self._sizes[i]
            if nfmt[i] == '>':
                row += f'{str(item):{c_sp}>{cs_}}' + extra_sp
            elif nfmt[i] == '^':
                row += f'{str(item):{c_sp}^{cs_}}' + extra_sp
            else:
                row += f'{str(item):{c_sp}<{cs_}}' + extra_sp
        self.write(row)

    def _write_separator(self, val: str = ''):
        """Create a formatted separator"""  # noqa: DAR101,DAR201
        val = val if val else TableWriter.C_SEP
        row = ''
        for size in self._sizes:
            row += val * size + self._csep
        self.write(row)

    def write(self, msg: str, newline: str = '\n'):
        """Write fct"""  # noqa: DAR101,DAR201
        super(TableWriter, self).write(' ' * self._indent + msg + newline)

    def getvalue(self, fmt: str = '', endline: bool = False):
        """Buid and return the formatted table"""  # noqa: DAR101,DAR201

        fmt = _valid_fmt(fmt) if fmt else self._fmt

        if not isinstance(self._datas[-1], str) and (endline or self._notes):
            self.add_separator()

        self.write('')

        if self._title:
            self.write(self._title)
            self._write_separator()
        if self._header:
            self._write_row(self._header, fmt)
            self._write_separator()

        for data in self._datas:
            if isinstance(data, str):
                self._write_separator(data)
            else:
                self._write_row(data, fmt)

        for note in self._notes:
            self.write(note)

        buff = super(TableWriter, self).getvalue()
        return buff

    def dump(self, pfn: Optional[Callable] = None, finalsep: bool = True):
        """Print the table"""  # noqa: DAR101,DAR201

        print_drv = pfn if pfn else print  # noqa: T202

        res = self.getvalue(endline=finalsep)
        for line in res.splitlines():
            print_drv(line)

    def __str__(self):
        return self.getvalue()


def print_table(header, rows, pr_fn, colalign=None,
                title: str = None, sep: bool = False,
                tablefmt="simple_outline"):
    """Pretty print a table using ``tabulate``.

    Parameters
    ----------
    header : list
        Column names.
    rows : list
        Table rows.
    pr_fn : callable
        Print function.
    colalign : tuple or None
        Column alignment.
    title : str
        Title printed after the table.
    sep : bool
        If True, adds blank lines around the table.
    tablefmt : str
        ``tabulate`` output format.

    """

    from tabulate import tabulate  # pylint: disable=import-outside-toplevel

    res = tabulate(rows, headers=header, tablefmt=tablefmt,
                   colalign=colalign, disable_numparse=True)

    nline = ''
    if sep:
        pr_fn('')
    lines_ = res.splitlines()
    if tablefmt == 'simple':
        nline = lines_[1]
    if nline:
        pr_fn(nline)
    # for line in lines_:
    pr_fn(res)
    if nline:
        pr_fn(nline)
    if title:
        pr_fn(' Table: ' + title)
    if sep:
        pr_fn('')
