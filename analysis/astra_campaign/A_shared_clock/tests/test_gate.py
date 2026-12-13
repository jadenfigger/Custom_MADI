"""pytest wrappers around the verification gate (same functions the `verify` stage runs)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ashared import util, verify  # noqa: E402

CFG = util.load_config()


@pytest.mark.parametrize("fn", verify.ALL, ids=[f.__name__ for f in verify.ALL])
def test_verification(fn):
    r = fn(CFG)
    for x in (r if isinstance(r, list) else [r]):
        assert x["pass"], x
