"""Single entry point: ``load_dataset(name, **kwargs) -> DatasetSplits``.

    >>> from data import load_dataset
    >>> ds = load_dataset("trec", n_per_class=10)
    >>> ds = load_dataset("cifar10", n_per_class=100)
    >>> ds = load_dataset("Strawberry", ucr_root="/path/UCRArchive_2018")

Keyword arguments a loader does not take (e.g. ``ucr_root`` for TREC) are
ignored, so one set of command-line options works for every dataset.
"""
import inspect
import os

# python.org Python on macOS ships without root certificates, so HTTPS dataset
# downloads fail with CERTIFICATE_VERIFY_FAILED. Point Python at certifi's
# bundle unless the user already configured one.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

from .common import DatasetSplits, make_splits  # noqa: E402
from .image import load_image  # noqa: E402
from .text import load_text  # noqa: E402
from .timeseries import SHORTLIST as UCR_SHORTLIST  # noqa: E402
from .timeseries import load_timeseries  # noqa: E402

TEXT = {"trec", "sst2"}
IMAGE = {"cifar10"}


def _call(fn, *args, **kwargs):
    accepted = inspect.signature(fn).parameters
    return fn(*args, **{k: v for k, v in kwargs.items() if k in accepted})


def load_dataset(name: str, **kwargs) -> DatasetSplits:
    key = name.lower()
    if key in TEXT:
        return _call(load_text, key, **kwargs)
    if key in IMAGE:
        return _call(load_image, key, **kwargs)
    return _call(load_timeseries, name, **kwargs)  # any UCR dataset name


__all__ = ["DatasetSplits", "make_splits", "load_dataset", "load_text",
           "load_image", "load_timeseries", "UCR_SHORTLIST"]
