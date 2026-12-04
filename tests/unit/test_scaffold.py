import warnings

import spire
from spire import Engine, _native
from spire.cli.main import main


def test_version():
    assert spire.__version__


def test_engines():
    assert {e.value for e in Engine} == {"exact", "continuous"}


def test_native_optional():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = _native.kernels()
    assert (k is None) == (not _native.have_kernels())
    if k is not None:
        assert k.kernels_version()


def test_cli_runs():
    assert main([]) == 0
