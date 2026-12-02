from __future__ import annotations

import subprocess
import sys


def test_registry_listing_is_lazy_and_excludes_families() -> None:
    script = """
import sys
from kairots.registry import names
assert 'ETDataset' in names(category='data/sources')
assert 'ETDatasetHour' not in names(category='data/sources')
assert 'Traditional' not in names(category='strategies')
assert 'ETTh1' not in names(category='data/sources')
assert 'kairots.strategies.FedAvg' not in sys.modules
assert 'kairots.data.sources.ETDataset' not in sys.modules
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_combined_sources_and_datasets_resolve_by_name() -> None:
    from kairots.data.sources import get
    from kairots.data.sources.combined.RowConcat import RowConcat
    from kairots.data.sources.ETDataset import ETDataset

    assert get(name="RowConcat") is RowConcat
    assert get(name="ETDataset") is ETDataset


def test_category_import_returns_class() -> None:
    import kairots.registry
    from kairots.models import Linear

    assert isinstance(Linear, type)
    assert kairots.registry.names(category="models") == (
        "Autoformer",
        "CNN3DTransformer",
        "CSDI",
        "CfC",
        "ConvNeXtBiLSTM",
        "DLinear",
        "Denoiser",
        "FITS",
        "GRUD",
        "Informer",
        "LightweightTCN",
        "Linear",
        "NLinear",
        "Naive",
        "OLS",
        "OLSIN",
        "PatchTST",
        "PiXTime",
        "Policy",
        "STASNN",
        "SearchCast",
        "SplitNN",
        "TiDE",
        "TimeGrad",
        "TimeKAN",
        "TimeMixer",
        "TimesNet",
        "Transformer",
        "XGBoost",
        "iFlashformer",
        "iFlowformer",
        "iInformer",
        "iReformer",
        "iTransformer",
    )
    kairots.registry.get(category="models", name="Linear")
    from kairots.models import Linear as LinearAgain

    assert LinearAgain is Linear
