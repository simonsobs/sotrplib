"""
Tests that sotrplib modules import in any sequence.
"""

import subprocess
import sys
from pathlib import Path

import pytest

import sotrplib

PACKAGE_DIR = Path(sotrplib.__file__).parent

# Python finds a directory named "sotrplib" before the installed package, for
# example if a notebook runs in the parent directory of the repository. Then
# sotrplib/__init__.py does not run, and the import sequence is only the
# sequence of the imports in the script. This script makes the same condition.
SCRIPT = """
import sys
import types

package = types.ModuleType("sotrplib")
package.__path__ = [{package_dir!r}]
sys.modules["sotrplib"] = package

import {module}
"""


@pytest.mark.parametrize(
    "module",
    [
        "sotrplib.maps.database",
        "sotrplib.sources.sources",
        "sotrplib.sources.stacking",
        "sotrplib.sources.forced_photometry",
    ],
)
def test_module_imports_without_package_init(module):
    script = SCRIPT.format(package_dir=str(PACKAGE_DIR), module=module)

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
