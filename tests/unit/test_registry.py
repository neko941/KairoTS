from __future__ import annotations

import subprocess
import sys


def test_partial_training_family_names() -> None:
    from kairots._catalog import families

    names = families(category="strategies")
    assert {"PartialTraining", "Sliced", "Masked"} <= set(names)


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


def test_combinations_are_not_datasets() -> None:
    from kairots.data import combined, sources
    from kairots.data.combined.RowConcat import RowConcat
    from kairots.data.sources.ETDataset import ETDataset

    assert combined.get(name="RowConcat") is RowConcat
    assert sources.get(name="ETDataset") is ETDataset
    assert not set(combined.names()) & set(sources.names())


def test_category_import_returns_class() -> None:
    import kairots.registry

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from kairots.models import Linear; assert isinstance(Linear, type)",
        ],
        check=True,
    )
    assert kairots.registry.names(category="models") == (
        "AutoFed",
        "Autoformer",
        "CCM",
        "CGMambaNet",
        "CLSPREQA",
        "CNN",
        "CNN3DTransformer",
        "CSDI",
        "CfC",
        "ConvNeXtBiLSTM",
        "DLinear",
        "DUET",
        "Denoiser",
        "EEGFuseFormer",
        "ESRNN",
        "ESRNNBatched",
        "ETS",
        "FFORMAStyle",
        "FFTS",
        "FITS",
        "FROCKS",
        "FeDPM",
        "FeDaL",
        "GRU",
        "GRUD",
        "Informer",
        "LSTM",
        "LatentTSF",
        "LightweightTCN",
        "Linear",
        "MDRS",
        "NLinear",
        "Naive",
        "Naive2",
        "OLS",
        "OLSIN",
        "PatchTST",
        "PeriodicLSTM",
        "PiXTime",
        "Policy",
        "PsLSTM",
        "RNN",
        "RWKVTS",
        "STASNN",
        "STNet",
        "SearchCast",
        "SegRNN",
        "SplitNN",
        "TSMixer",
        "TiDE",
        "TiRex",
        "TiRex2",
        "TimeFFM",
        "TimeGrad",
        "TimeKAN",
        "TimeMixer",
        "TimesNet",
        "Transformer",
        "VAR",
        "XGBoost",
        "XLinear",
        "XLinearES",
        "XLinearGT",
        "iFlashformer",
        "iFlowformer",
        "iInformer",
        "iReformer",
        "iTransformer",
        "xLSTM",
        "xLSTMMixer",
        "xLSTMTime",
    )
    linear = kairots.registry.get(category="models", name="Linear")
    from kairots.models import Linear as LinearAgain

    assert LinearAgain is linear
