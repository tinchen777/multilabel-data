# src/cobra_dataset/__init__.py
"""
cobra-dataset
----


"""

from . import draw

from .color import (ctext, compile_template)
from .output import (smart_print, set_console_func, ConsoleFunc)
from .format import (fmt_dict, fmt_list)


__author__ = "Zhen Tian"
__version__ = "0.2.5"

__all__ = [
    "draw",  # module
    "ctext",
    "compile_template",
    "smart_print",
    "set_console_func",
    "ConsoleFunc",
    "fmt_dict",
    "fmt_list"
]
