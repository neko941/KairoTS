"""Shared knobs have a shared declaration, even when a profile overrides a default."""

import ast
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
from fixtures.config_fields import config_field_homes

_SHARED_HOMES = {
    "beta_start": {"kairots.models.base.Diffusion.Config"},
    "beta_end": {"kairots.models.base.Diffusion.Config"},
    "diffusion_steps": {"kairots.models.base.Diffusion.Config"},
    "samples": {"kairots.models.base.ConditionalDiffusion.Config"},
    "replay": {"kairots.replay.base.Replay.Config"},
    "replay_size": {"kairots.replay.base.Replay.Config"},
    "optimizer": {"kairots.learners.base.Learning.Config"},
    "learning_rate": {"kairots.learners.base.Learning.Config"},
    "epochs": {"kairots.learners.base.Learner.Config"},
    "weight_decay": {"kairots.optimizers.base.Optimizer.Config"},
    "device": {"kairots.runtime.executors.base.Executor.Config"},
    "num_workers": {"kairots.runtime.executors.base.Executor.Config"},
    "num_gpus": {"kairots.runtime.executors.base.Executor.Config"},
    "deterministic": {"kairots.runtime.executors.base.Executor.Config"},
    "runs_dir": {"kairots.runtime.executors.base.Executor.Config"},
    "save_checkpoints": {"kairots.runtime.executors.base.Executor.Config"},
    "resume": {"kairots.runtime.executors.base.Executor.Config"},
    "loss": {"kairots.evaluation.base.Scoring.Config"},
    "metrics": {"kairots.evaluation.base.Scoring.Config"},
    "iterations": {"kairots.strategies.base.Strategy.Config"},
    "mu": {"kairots.strategies.Proximal.Proximal.Config"},
    "steps": {"kairots.optimizers.base.UpdateBudget.Config"},
    "calendar": {"kairots.tasks.base.Timed.Config"},
    "num_clients": {"kairots.data.partitions._labeled.Labeled.Config"},
    "classes_per_client": {"kairots.data.partitions._labeled.Coverage.Config"},
    "offset_length": {"kairots.data.splits.base.Offset.Config"},
    "min_windows": {"kairots.data.splits.base.Minimum.Config"},
    "train_stride": {"kairots.data.splits.base.Strided.Config"},
    "width": {"kairots.models.base.FeatureWidth.Config"},
    "layers": {"kairots.models.base.ResidualStack.Config"},
    "hidden": {"kairots.models.base.HiddenWidth.Config"},
    "raw_path": {"kairots.data.kinds.base.Source.Config"},
    "inverse": {"kairots.evaluation.Frozen.Frozen.Config"},
}

# Only derived model fields have a category-wide exception. Other owners are exact.
_REVIEWED_HOMES = {
    "experts": {
        "kairots.models.FFTS.FFTS.Config": "timescales with an expert of their own",
        "kairots.models.DUET.DUET.Config": "number of temporal experts",
    },
    "top_k": {
        "kairots.models.FFTS.FFTS.Config": "experts that count for a token",
        "kairots.models.TimeMixer.TimeMixer.Config": "frequencies kept by the decomposition",
    },
    "kernel_size": {
        "kairots.models.FFTS.FFTS.Config": "moving-average window",
        "kairots.models.PatchTST.PatchTST.Config": "moving-average window",
    },
    "segment_length": {
        "kairots.models.SegRNN.SegRNN.Config": "steps in a recurrent segment",
        "kairots.tasks.Imputation.Imputation.Config": "mean steps in a hidden run",
    },
    "graph_layers": {
        "kairots.models.AutoFed.AutoFed.Config": "graph-recurrent layers",
        "kairots.models.STNet.STNet.Config": "graph convolutions of the road structure",
        "kairots.strategies.REFOL.REFOL.Config": "graph steps of the server's weights",
    },
    "validation_fraction": {
        "kairots.data.sources.CHBMIT.CHBMIT.Config": "share of training windows moved to validation",
        "kairots.models.VAR.VAR.Config": "last rows that choose the penalties",
        "kairots.strategies.FedVAR.FedVAR.Config": "last rows that choose the deviation penalty",
    },
    "max_iterations": {
        "kairots.models.ETS.ETS.Config": "optimizer iterations",
        "kairots.models.VAR.VAR.Config": "ADMM iterations",
    },
    "delta": {
        "kairots.models.MDRS.MDRS.Config": "ridge added to the covariance",
        "kairots.strategies.FedVAR.FedVAR.Config": "privacy failure probability",
    },
    "selection": {
        "kairots.models.VAR.VAR.Config": "rule that chooses the penalties",
        "kairots.strategies.FedVAR.FedVAR.Config": "rule that chooses the deviation penalty",
    },
    "step_size": {
        "kairots.strategies.FedDA.FedDA.Config": "attention step",
        "kairots.strategies.FedVAR.FedVAR.Config": "server gradient step",
    },
    "noise_scale": {
        "kairots.augmentations.EMixup.EMixup.Config": "noise on the mixed windows",
        "kairots.strategies.FeDaL.FeDaL.Config": "noise on the Fourier amplitudes",
    },
    "alignment_weight": {
        "kairots.strategies.FFTS.FFTS.Config": "weight of the distance to the shared trend modules",
        "kairots.metrics.PredictionAlignment.PredictionAlignment.Config": "weight of the prediction alignment",
        "kairots.strategies.FeDaL.FeDaL.Config": "weight of the distance to the global bias",
    },
    "momentum": {
        "kairots.strategies.FeDaL.FeDaL.Config": "moving average of the domain bias",
        "kairots.optimizers.RMSprop.RMSprop.Config": "momentum of the scaled steps",
        "kairots.optimizers.SGD.SGD.Config": "momentum of the gradient steps",
    },
    "error": {
        "kairots.metrics.CriticalEvents.CriticalEvents.Config": "error compared with the margin",
        "kairots.strategies.NeighborFL.NeighborFL.Config": "error compared between two models",
    },
    "weights": {
        "kairots.metrics.WMAE.WMAE.Config": "weight per channel or step",
        "kairots.metrics.NWRMSLE.NWRMSLE.Config": "weight per channel or step",
    },
    "weights_over": {
        "kairots.metrics.WMAE.WMAE.Config": "what a weight belongs to",
        "kairots.metrics.NWRMSLE.NWRMSLE.Config": "what a weight belongs to",
    },
    "epsilon": {
        "kairots.metrics.MSMAPE.MSMAPE.Config": "added to the denominator and its floor",
        "kairots.optimizers.Adam.Adam.Config": "added to the root of the second moment",
        "kairots.optimizers.RMSprop.RMSprop.Config": "added to the gradient magnitude",
        "kairots.strategies.FedVAR.FedVAR.Config": "privacy budget per round",
        "kairots.strategies.HASFL.HASFL.Config": "added to the variance ratio denominator",
    },
    "thresholds": {
        "kairots.metrics.VUSROC.VUSROC.Config": "points on each curve",
        "kairots.metrics.PATE.PATE.Config": "points on each curve",
    },
    "scale_files": {
        "kairots.data.sources.MSL.MSL.Config": "min-max scale each raw file by itself",
        "kairots.data.sources.PSM.PSM.Config": "min-max scale each raw file by itself",
        "kairots.data.sources.SMAP.SMAP.Config": "min-max scale each raw file by itself",
        "kairots.data.sources.SMD.SMD.Config": "min-max scale each raw file by itself",
    },
    "entities": {
        "kairots.data.sources.MSL.MSL.Config": "one client per entity",
        "kairots.data.sources.SMAP.SMAP.Config": "one client per entity",
        "kairots.data.sources.SMD.SMD.Config": "one client per machine",
    },
    "washout": {
        "kairots.models.MDRS.MDRS.Config": "training steps left out of the covariance",
        "kairots.evaluation.Ranked.Ranked.Config": "test steps left out of the metrics",
    },
    "pre_norm": {
        "kairots.models.PatchTST.PatchTST.Config": "normalize before or after each block",
        "kairots.models.TSMixer.TSMixer.Config": "normalize before or after each block",
    },
    "offset_seconds": {
        "kairots.data.sources.Scherer2015.Scherer2015.Config": "seconds from trial start to window",
        "kairots.data.sources.Wang2016.Wang2016.Config": "seconds from trial start to window",
    },
    "norm": {
        "kairots.models.FeDaL.FeDaL.Config": "normalization layer kind",
        "kairots.models.PatchTST.PatchTST.Config": "normalization layer kind",
        "kairots.models.TSMixer.TSMixer.Config": "normalization layer kind",
    },
    "mlp_layers": {
        "kairots.models.STASNN.STASNN.Config": "feedforward depth",
        "kairots.models.CCM.CCM.Config": "cluster embedding depth",
    },
    "form": {
        "kairots.models.DUET.DUET.Config": "paper or official-code computation",
        "kairots.models.FITS.FITS.Config": "complex or real frequency layer",
    },
    "assignment": {
        "kairots.strategies.PartialTraining.PartialTraining.WidthConfig": "how clients get their width",
        "kairots.models.CCM.CCM.Config": "clusters per window or per batch",
    },
    "encoder_heads": {
        "kairots.models.FeDPM.FeDPM.Config": "patch encoder attention heads",
        "kairots.models.Informer.Informer.Config": "encoder attention heads",
    },
    "decoder_heads": {
        "kairots.models.FeDPM.FeDPM.Config": "memory decoder attention heads",
        "kairots.models.Informer.Informer.Config": "decoder attention heads",
    },
    "head_dropout": {
        "kairots.models.DUET.DUET.Config": "dropout before the forecast head",
        "kairots.layers.GatedTokens.GatedTokens.Config": "dropout before the forecast head",
        "kairots.models.PatchTST.PatchTST.Config": "dropout before the forecast head",
        "kairots.models.TimeFFM.TimeFFM.Config": "dropout before the forecast head",
    },
    "embedding_dropout": {
        "kairots.layers.GatedTokens.GatedTokens.Config": "dropout on the patch embeddings",
        "kairots.models.TimeFFM.TimeFFM.Config": "dropout on the aligned patch tokens",
    },
    "attention_dropout": {
        "kairots.models.CCM.CCM.Config": "dropout on the prototype attention weights",
        "kairots.models.PatchTST.PatchTST.Config": "dropout on the patch attention weights",
        "kairots.models.TimeFFM.TimeFFM.Config": "dropout on the prompt attention weights",
    },
    "temporal_hidden": {
        "kairots.layers.GatedTokens.GatedTokens.Config": "time-wise gating hidden width",
        "kairots.models.TiDE.TiDE.Config": "temporal decoder hidden width",
    },
    "factor": {
        "kairots.schedulers.HoldCosine.HoldCosine.Config": "rate multiplier after the start phase",
        "kairots.schedulers.Exponential.Exponential.Config": "rate multiplier after every update",
        "kairots.schedulers.MultiStep.MultiStep.Config": "rate multiplier at each milestone",
        "kairots.schedulers.Plateau.Plateau.Config": "rate multiplier on a plateau",
    },
    "conv1d_kernel_size": {
        "kairots.models.PsLSTM.PsLSTM.Config": "causal convolution width in the xLSTM blocks",
        "kairots.models.xLSTM.xLSTM.Config": "causal convolution width in the xLSTM blocks",
        "kairots.models.xLSTMMixer.xLSTMMixer.Config": "causal convolution width in the xLSTM blocks",
        "kairots.models.xLSTMTime.xLSTMTime.Config": "causal convolution width in the xLSTM blocks",
    },
    "bias": {
        "kairots.models.RWKVTS.RWKVTS.Config": "bias of the RWKV linear layers and norms",
        "kairots.models.xLSTM.xLSTM.Config": "bias of the recurrent layers",
    },
    "decay_iterations": {
        "kairots.schedulers.Cosine.Cosine.Config": "updates until the minimum rate",
        "kairots.schedulers.HoldCosine.HoldCosine.Config": "cosine length after the held phase",
    },
    "patience": {
        "kairots.evaluation.base.Scoring.Config": "rounds without a better validation score before stopping",
        "kairots.schedulers.Plateau.Plateau.Config": "updates without a lower training loss before cutting the rate",
    },
    "variant": {
        "kairots.strategies.eFD.eFD.Config": "baseline: eFD or FjORD+eFD",
        "kairots.data.sources.ETDataset.ETDataset.Config": (
            "ETT frequency or hourly composite"
        ),
        "kairots.data.sources.DissolvedOxygen.DissolvedOxygen.Config": "river station",
        "kairots.data.sources.CIF2016.CIF2016.Config": "CIF 2016 horizon group",
        "kairots.data.sources.M1.M1.Config": "M1 frequency",
        "kairots.data.sources.M3.M3.Config": "M3 frequency",
        "kairots.data.sources.M4.M4.Config": "M4 frequency",
        "kairots.data.sources.NN5.NN5.Config": "NN5 frequency",
        "kairots.data.sources.PeMS.PeMS.Config": "traffic district",
        "kairots.data.sources.SMD.SMD.Config": "SMD group or all-series view",
        "kairots.data.sources.TelecomItalia.TelecomItalia.Config": "city or province",
        "kairots.data.sources.UEA.UEA.Config": "UEA archive problem",
        "kairots.data.sources.Wikipedia.Wikipedia.Config": "Wikipedia frequency",
    },
    "fold": {
        "kairots.data.sources.M5.M5.Config": "official M5 data fold",
        "kairots.data.splits.CSDIFiveFold.CSDIFiveFold.Config": (
            "imputation cross-validation fold"
        ),
    },
    "interval": {
        "kairots.evaluation.base.Scoring.Config": "rounds between evaluations",
        "kairots.schedulers.Halving.Halving.Config": (
            "epochs between learning rate reductions"
        ),
    },
    "activation": {
        "kairots.models.TSMixer.TSMixer.Config": "time and feature mixing activation",
        "kairots.models.DUET.DUET.Config": "fusion feedforward activation",
        "kairots.layers.GatedTokens.GatedTokens.Config": "gating-module weight activation",
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "encoder feedforward activation"
        ),
        "kairots.models.PiXTime.PiXTime.Config": (
            "encoder and decoder feedforward activation"
        ),
        "kairots.models.PatchTST.PatchTST.Config": "encoder feedforward activation",
        "kairots.models.Transformer.Transformer.Config": "encoder and decoder feedforward activation",
        "kairots.models.Autoformer.Autoformer.Config": "encoder and decoder feedforward activation",
    },
    "attention_heads": {
        "kairots.models.FFTS.FFTS.Config": "patch attention heads",
        "kairots.models.FeDaL.FeDaL.Config": "patch attention heads",
        "kairots.models.STNet.STNet.Config": "heads over sensors",
        "kairots.models.DUET.DUET.Config": "channel fusion attention heads",
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "variate attention heads"
        ),
        "kairots.models.PiXTime.PiXTime.Config": "encoder and decoder attention heads",
        "kairots.models.PatchTST.PatchTST.Config": "patch attention heads",
        "kairots.models.Transformer.Transformer.Config": "encoder and decoder attention heads",
        "kairots.models.Autoformer.Autoformer.Config": "Auto-Correlation heads",
        "kairots.models.TimeFFM.TimeFFM.Config": "prompt attention heads",
    },
    "decoder_layers": {
        "kairots.models.FeDPM.FeDPM.Config": "memory decoder layers",
        "kairots.models.LatentTSF.LatentTSF.Config": "latent backbone decoder layers",
        "kairots.models.PiXTime.PiXTime.Config": "Target Decoder layers",
        "kairots.models.TiDE.TiDE.Config": "dense decoder layers",
        "kairots.models.Transformer.Transformer.Config": "decoder layers",
        "kairots.models.Autoformer.Autoformer.Config": "decomposition decoder layers",
    },
    "use_normalization": {
        "kairots.layers.GatedTokens.GatedTokens.Config": "per-window input normalization",
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "per-window input normalization"
        ),
        "kairots.models.PiXTime.PiXTime.Config": "per-window input normalization",
        "kairots.models.TimeMixer.TimeMixer.Config": "per-scale input normalization",
        "kairots.models.TimeFFM.TimeFFM.Config": "per-window input normalization",
    },
    "gamma": {
        "kairots.strategies.FeDPM.FeDPM.Config": "largest share of memory slots filled by clusters",
        "kairots.evaluation.ACI.ACI.Config": "step size for adaptive miscoverage",
        "kairots.strategies.FedRidge.FedRidge.Config": "ridge penalty",
        "kairots.strategies.HASFL.HASFL.Config": "allocation step above the base rate",
    },
    "clusters": {
        "kairots.models.CCM.CCM.Config": "channel clusters",
        "kairots.strategies.FedDA.FedDA.Config": "client clusters",
    },
    "aggregation": {
        "kairots.strategies.FeDPM.FeDPM.Config": "prototype merging rule",
        "kairots.strategies.REFOL.REFOL.Config": "server weighting of the models",
    },
    "reference": {
        "kairots.models.FFTS.FFTS.Config": "paper or official-code behavior",
        "kairots.strategies.FFTS.FFTS.Config": "paper or official-code behavior",
        "kairots.models.AutoFed.AutoFed.Config": "paper or official-code behavior",
        "kairots.strategies.AutoFed.AutoFed.Config": "paper or official-code behavior",
        "kairots.strategies.FeDaL.FeDaL.Config": "paper or official-code behavior",
        "kairots.strategies.NeighborFL.NeighborFL.Config": "paper or official-code behavior",
        "kairots.models.STNet.STNet.Config": "paper or official-code behavior",
        "kairots.strategies.REFOL.REFOL.Config": "paper or official-code behavior",
        "kairots.strategies.FedDA.FedDA.Config": "paper or official-code behavior",
        "kairots.models.FeDPM.FeDPM.Config": "paper or official training loss",
        "kairots.strategies.FeDPM.FeDPM.Config": "paper or official server rules",
        "kairots.models.XLinearGT.XLinearGT.Config": "paper or official-code behavior",
        "kairots.strategies.HASFL.HASFL.Config": "paper or official-code behavior",
        "kairots.models.TimeKAN.TimeKAN.Config": ("paper or official-code behavior"),
        "kairots.models.SearchCast.SearchCast.Config": "paper or official-code behavior",
        "kairots.strategies.MoEFL.MoEFL.Config": ("paper or official-code behavior"),
        "kairots.strategies.FedTREND.FedTREND.Config": (
            "paper or official-code behavior"
        ),
        "kairots.models.RWKVTS.RWKVTS.Config": "code or paper RWKV-5 behavior",
    },
    "imputation": {
        "kairots.scalers.Identity.Identity.Config": "accepted; values pass through",
        "kairots.scalers.Standard.Standard.Config": "masked statistics",
    },
    "folds": {
        "kairots.data.splits.KFold.KFold.Config": "cross-validation fold count",
        "kairots.models.SearchCast.SearchCast.Config": "expanding-window search folds",
    },
    "seed": {
        "kairots.data.partitions._labeled.Labeled.Config": "partition assignment RNG",
        "kairots.data.splits.Predefined.Predefined.Config": "stratified fold RNG",
        "kairots.models.CSDI.CSDI.Config": "imputation target-pattern RNG",
        "kairots.models.ESRNN.ESRNN.Config": "ensemble run and input-noise RNG",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "ensemble run and input-noise RNG",
        "kairots.models.SearchCast.SearchCast.Config": "TPE sampler and augmentation RNG",
        "kairots.models.TimeGrad.TimeGrad.Config": "forecast sampling RNG",
        "kairots.models.XGBoost.XGBoost.Config": "native booster RNG",
        "kairots.replay.Reservoir.Reservoir.Config": "buffer admission/draw RNG",
        "kairots.runtime.executors.base.Executor.Config": "job/model seed stream",
        "kairots.tasks.Generation.Generation.Config": "synthesis evaluation RNG",
        "kairots.tasks.Imputation.Imputation.Config": "artificial missingness RNG",
        "kairots.tasks.MaskedPatches.MaskedPatches.Config": "scoring patch-mask RNG",
    },
    "alpha": {
        "kairots.strategies.FjORD.FjORD.Config": "distillation weight of the KL term",
        "kairots.strategies.DepthFL.DepthFL.Config": "FedDyn regularization strength",
        "kairots.data.partitions._labeled.Concentrated.Config": (
            "Dirichlet concentration"
        ),
        "kairots.augmentations.Mixup.Mixup.Config": "mixup interpolation shape",
        "kairots.strategies.APFL.APFL.Config": "personal model mixing coefficient",
        "kairots.strategies.FLwF2.FLwF2.Config": "supervised loss coefficient",
        "kairots.strategies.FML.FML.Config": "private mutual-learning weight",
        "kairots.models.STASNN.STASNN.Config": "spike surrogate gradient slope",
    },
    "beta": {
        "kairots.strategies.ScaleFL.ScaleFL.Config": "exit self-distillation weight",
        "kairots.metrics.SmoothL1.SmoothL1.Config": "error at which the loss turns linear",
        "kairots.models.FeDPM.FeDPM.Config": "Smooth L1 threshold of the training loss",
        "kairots.strategies.FLwF2.FLwF2.Config": "previous-client teacher weight",
        "kairots.strategies.FML.FML.Config": "shared mutual-learning weight",
        "kairots.strategies.HASFL.HASFL.Config": "heterogeneity moving-average decay",
    },
    "capacity": {
        "kairots.replay.base.Buffer.Config": "buffer window slots",
        "kairots.environments.Battery.Battery.Config": "physical battery energy",
    },
    "input_channels": {
        "kairots.data.combined.ColumnConcat.ColumnConcat.Config": (
            "joined names, unknown before reading"
        ),
        "kairots.layers.GatedTokens.GatedTokens.Config": "shared model backbone settings",
        "kairots.data.kinds.base.Source.Config": "source channel names/order",
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.LeastSquares.LeastSquares.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.Recurrent.Recurrent.Config": ("shared model backbone settings"),
        "kairots.tasks.Forecasting.Forecasting.Config": "channel-role selection",
        "kairots.tasks.ProbabilisticImputation.ProbabilisticImputation.Config": (
            "value/mask channel split"
        ),
        "kairots.tasks.MaskedImputation.MaskedImputation.Config": (
            "value/mask channel split"
        ),
        "kairots.models.*": "model width filled and checked from data/task",
    },
    "input_length": {
        "kairots.layers.NextPatchForecaster.NextPatchForecaster.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.GatedTokens.GatedTokens.Config": "shared model backbone settings",
        "kairots.layers.LeastSquares.LeastSquares.Config": (
            "shared model backbone settings"
        ),
        "kairots.data.kinds.Panel.Panel.Config": "official panel sequence length",
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.Recurrent.Recurrent.Config": ("shared model backbone settings"),
        "kairots.data.splits.base.Window.Config": "forecast history window",
        "kairots.data.splits.CSDIFiveFold.CSDIFiveFold.Config": (
            "PhysioNet CSDI imputation sequence length"
        ),
        "kairots.models.*": "model history dimension derived from data/task",
    },
    "output_length": {
        "kairots.layers.NextPatchForecaster.NextPatchForecaster.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.GatedTokens.GatedTokens.Config": "shared model backbone settings",
        "kairots.layers.LeastSquares.LeastSquares.Config": (
            "shared model backbone settings"
        ),
        "kairots.data.splits.base.Window.Config": "forecast target window",
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.Recurrent.Recurrent.Config": ("shared model backbone settings"),
        "kairots.data.splits.CSDIFiveFold.CSDIFiveFold.Config": (
            "PhysioNet CSDI imputation target length"
        ),
        "kairots.models.*": "model target dimension derived from data/task",
    },
    "num_classes": {
        "kairots.data.kinds.Panel.Panel.Config": "source label cardinality",
        "kairots.layers.Recurrent.Recurrent.Config": ("shared model backbone settings"),
        "kairots.models.*": "classifier size derived from source labels",
    },
    "num_quantiles": {
        "kairots.layers.NextPatchForecaster.NextPatchForecaster.Config": (
            "output axis derived from task"
        ),
        "kairots.tasks.ProbabilisticForecasting.ProbabilisticForecasting.Config": (
            "quantile axis"
        ),
        "kairots.models.*": "output axis derived from task",
    },
    "target_pattern": {
        "kairots.tasks.ProbabilisticImputation.ProbabilisticImputation.Config": (
            "task conditioning pattern"
        ),
        "kairots.models.*": "conditioning pattern derived and checked from task",
    },
    "head": {
        "kairots.layers.NextPatchForecaster.NextPatchForecaster.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.GatedTokens.GatedTokens.Config": "shared model backbone settings",
        "kairots.layers.LeastSquares.LeastSquares.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "shared model head dispatch"
        ),
        "kairots.layers.Recurrent.Recurrent.Config": ("shared model backbone settings"),
        "kairots.models.*": "head derived and checked from task HEAD",
    },
    "reconstruct": {"kairots.models.*": "derived from task RECONSTRUCTS"},
    "network": {
        "kairots.models.*": "the source whose road graph the model reads",
    },
    "seasonality": {
        "kairots.data.kinds.base.Source.Config": "seasonal period of the dataset",
        "kairots.models.*": "seasonal period filled and checked from the source",
    },
    "output_channels": {
        "kairots.layers.GatedTokens.GatedTokens.Config": "shared model backbone settings",
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "shared model backbone settings"
        ),
        "kairots.layers.Recurrent.Recurrent.Config": ("shared model backbone settings"),
        "kairots.models.*": "derived from target channel selection",
    },
    "calendar_channels": {
        "kairots.layers.InvertedTransformer.InvertedTransformer.Config": (
            "shared model backbone settings"
        ),
        "kairots.models.*": "derived from calendar selection",
    },
    "channel_names": {"kairots.models.*": "derived from source and target channels"},
    "moving_average_kernel": {
        "kairots.models.DLinear.DLinear.Config": "public decomposition setting",
    },
    "individual": {
        "kairots.models.DLinear.DLinear.Config": "public channel-sharing choice",
        "kairots.models.Linear.Linear.Config": "public channel-sharing choice",
        "kairots.models.NLinear.NLinear.Config": "public channel-sharing choice",
        "kairots.models.FITS.FITS.Config": "public channel-sharing choice",
        "kairots.layers.LeastSquares.LeastSquares.Config": "public channel-sharing choice",
        "kairots.models.PatchTST.PatchTST.Config": "public channel-sharing choice",
    },
    "normalization": {
        "kairots.data.sources.PhysioNet2012.PhysioNet2012.Config": (
            "released feature normalization"
        ),
        "kairots.models.OLSIN.OLSIN.Config": "per-window input normalization",
    },
    "patch_length": {
        "kairots.models.FFTS.FFTS.Config": "time-series patch length",
        "kairots.models.FeDaL.FeDaL.Config": "time-series patch length",
        "kairots.layers.NextPatchForecaster.NextPatchForecaster.Config": (
            "time-series patch length"
        ),
        "kairots.models.PsLSTM.PsLSTM.Config": "time-series patch length",
        "kairots.models.PiXTime.PiXTime.Config": "time-series patch length",
        "kairots.models.PatchTST.PatchTST.Config": "time-series patch length",
        "kairots.models.RWKVTS.RWKVTS.Config": "time-series patch length",
        "kairots.models.TimeFFM.TimeFFM.Config": "time-series patch length",
        "kairots.tasks.MaskedPatches.MaskedPatches.Config": "masked patch length",
    },
    "stride": {
        "kairots.models.FFTS.FFTS.Config": "steps between patch starts",
        "kairots.models.FeDaL.FeDaL.Config": "steps between patch starts",
        "kairots.models.PsLSTM.PsLSTM.Config": "steps between patch starts",
        "kairots.data.splits.CompleteWindowRatio.CompleteWindowRatio.Config": (
            "steps between window starts"
        ),
        "kairots.models.PatchTST.PatchTST.Config": "steps between patch starts",
        "kairots.models.RWKVTS.RWKVTS.Config": "steps between patch starts",
        "kairots.models.TimeFFM.TimeFFM.Config": "steps between patch starts",
        "kairots.tasks.MaskedPatches.MaskedPatches.Config": "steps between masked patch starts",
    },
    "frozen": {
        "kairots.strategies.Centralized.Centralized.Config": "parameter patterns kept fixed (linear probing)",
        "kairots.strategies.Transfer.Transfer.Config": "parameter patterns kept fixed on the target",
    },
    "communicate": {
        "kairots.strategies.PiXTime.PiXTime.Config": "share the model across nodes",
        "kairots.strategies.TimeFFM.TimeFFM.Config": "share the encoder across nodes",
    },
    "personalized_head": {
        "kairots.strategies.TimeFFM.TimeFFM.Config": "keep the forecast head local",
    },
    "weighted": {
        "kairots.strategies.PiXTime.PiXTime.Config": "average by training windows",
        "kairots.strategies.TimeFFM.TimeFFM.Config": "average by training windows",
    },
    "mask_ratio": {
        "kairots.tasks.Imputation.Imputation.Config": "share of observed values hidden",
        "kairots.tasks.MaskedPatches.MaskedPatches.Config": "share of patches hidden",
    },
    "revin": {
        "kairots.models.CCM.CCM.Config": "instance normalization undone on the forecast",
        "kairots.models.TSMixer.TSMixer.Config": "instance normalization undone on the forecast",
        "kairots.models.PatchTST.PatchTST.Config": "instance normalization undone on the forecast",
        "kairots.models.SegRNN.SegRNN.Config": "instance normalization undone on the forecast",
        "kairots.tasks.MaskedPatches.MaskedPatches.Config": "instance normalization of the pre-training window",
    },
    "d_model": {
        "kairots.layers.GatedTokens.GatedTokens.Config": "variate embedding width, no d_ff",
        "kairots.models.base.EmbeddingDimensions.Config": "public embedding dimension",
        "kairots.models.TimeKAN.TimeKAN.Config": (
            "TimeKAN embedding dimension D, no d_ff"
        ),
        "kairots.models.LatentTSF.LatentTSF.Config": "latent width",
        "kairots.models.SegRNN.SegRNN.Config": "segment embedding and recurrent hidden width",
        "kairots.models.RWKVTS.RWKVTS.Config": "RWKV block embedding width",
        "kairots.models.TimeFFM.TimeFFM.Config": "aligned patch and backbone width",
    },
    "d_ff": {
        "kairots.models.LatentTSF.LatentTSF.Config": "AutoEncoder hidden width",
        "kairots.models.base.EmbeddingDimensions.Config": (
            "public intermediate dimension"
        ),
    },
    "backbone": {
        "kairots.models.CCM.CCM.Config": "forecasting backbone the clusters extend",
        "kairots.models.LatentTSF.LatentTSF.Config": "registered forecasting backbone",
        "kairots.models.TimeFFM.TimeFFM.Config": "pretrained language-model checkpoint",
    },
    "encoder_layers": {
        "kairots.models.FeDPM.FeDPM.Config": "patch encoder layers",
        "kairots.models.LatentTSF.LatentTSF.Config": "latent backbone encoder layers",
        "kairots.models.base.EncoderDepth.Config": "public encoder block count",
        "kairots.models.TimeFFM.TimeFFM.Config": "frozen GPT-2 prefix depth",
    },
    "k": {
        "kairots.models.TimesNet.TimesNet.Config": "public frequency count",
    },
    "num_inception_kernels": {
        "kairots.models.TimesNet.TimesNet.Config": "public inception branch count",
    },
    "heads": {
        "kairots.layers.NextPatchForecaster.NextPatchForecaster.Config": (
            "sLSTM and mLSTM heads"
        ),
        "kairots.models.PsLSTM.PsLSTM.Config": "sLSTM heads",
        "kairots.models.xLSTM.xLSTM.Config": "mLSTM and sLSTM heads",
        "kairots.models.xLSTMMixer.xLSTMMixer.Config": "sLSTM or mLSTM heads",
        "kairots.models.xLSTMTime.xLSTMTime.Config": "sLSTM or mLSTM heads",
        "kairots.models.LatentTSF.LatentTSF.Config": "latent backbone attention heads",
        "kairots.models.CSDI.CSDI.Config": "attention heads",
        "kairots.models.CNN3DTransformer.CNN3DTransformer.Config": "attention heads",
        "kairots.models.STASNN.STASNN.Config": "spiking attention heads",
        "kairots.models.RWKVTS.RWKVTS.Config": "WKV attention heads",
    },
    "kernel": {
        "kairots.models.LightweightTCN.LightweightTCN.Config": "convolution width",
        "kairots.models.STASNN.STASNN.Config": "backbone convolution width",
    },
    "filters": {
        "kairots.models.LightweightTCN.LightweightTCN.Config": "channels per block",
        "kairots.models.CNN3DTransformer.CNN3DTransformer.Config": (
            "channels per 3-D convolution"
        ),
    },
    "se_reduction": {
        "kairots.models.ConvNeXtBiLSTM.ConvNeXtBiLSTM.Config": "SE squeeze ratio",
        "kairots.models.LightweightTCN.LightweightTCN.Config": "SE squeeze ratio",
    },
    "threshold": {
        "kairots.strategies.REFOL.REFOL.Config": "window divergence that triggers training",
        "kairots.schedulers.Plateau.Plateau.Config": "minimum improvement",
        "kairots.models.STASNN.STASNN.Config": "spike firing potential",
    },
    "dropout": {
        "kairots.models.LatentTSF.LatentTSF.Config": "latent backbone dropout",
        "kairots.models.base.Dropout.Config": "public dropout probability",
    },
    "sampling_factor": {
        "kairots.models.Informer.Informer.Config": "Informer ProbSparse sample count",
        "kairots.models.iInformer.iInformer.Config": (
            "iInformer ProbSparse sample count"
        ),
    },
    "sigma": {
        "kairots.models.CCM.CCM.Config": "channel similarity kernel width",
        "kairots.augmentations.Jitter.Jitter.Config": "Gaussian noise scale",
        "kairots.augmentations.Scaling.Scaling.Config": "scaling range",
        "kairots.augmentations.MagnitudeWarp.MagnitudeWarp.Config": (
            "magnitude warp range"
        ),
        "kairots.augmentations.TimeWarp.TimeWarp.Config": "time warp range",
    },
    "knots": {
        "kairots.augmentations.MagnitudeWarp.MagnitudeWarp.Config": (
            "magnitude interpolation control points"
        ),
        "kairots.augmentations.TimeWarp.TimeWarp.Config": (
            "time interpolation control points"
        ),
    },
    "calendar_embedding": {
        "kairots.models.Transformer.Transformer.Config": "calendar mark embedding",
        "kairots.models.Autoformer.Autoformer.Config": "calendar mark embedding",
        "kairots.models.TimeMixer.TimeMixer.Config": "calendar mark embedding",
    },
    "down_sampling_layers": {
        "kairots.models.TimeKAN.TimeKAN.Config": "coarser input scales",
        "kairots.models.TimeMixer.TimeMixer.Config": "coarser input scales",
    },
    "down_sampling_window": {
        "kairots.models.TimeKAN.TimeKAN.Config": "pooling window between scales",
        "kairots.models.TimeMixer.TimeMixer.Config": "pooling window between scales",
    },
    "label_length": {
        "kairots.models.Informer.Informer.Config": "known history steps fed to the decoder",
        "kairots.models.Transformer.Transformer.Config": "known history steps fed to the decoder",
        "kairots.models.Autoformer.Autoformer.Config": "known history steps fed to the decoder",
    },
    "window_seconds": {
        "kairots.data.sources.DortmundVital.DortmundVital.Config": "seconds per window",
        "kairots.data.sources.Miltiadous2023.Miltiadous2023.Config": "seconds per window",
        "kairots.data.sources.EEGMAT.EEGMAT.Config": "seconds per window",
        "kairots.data.sources.Scherer2015.Scherer2015.Config": "seconds per window",
        "kairots.data.sources.Wang2016.Wang2016.Config": "seconds per window",
        "kairots.data.sources.CHBMIT.CHBMIT.Config": "seconds per window",
        "kairots.data.sources.HARTH.HARTH.Config": "seconds per window",
        "kairots.data.sources.HAR70Plus.HAR70Plus.Config": "seconds per window",
    },
    "subjects": {
        "kairots.data.sources.DortmundVital.DortmundVital.Config": "subjects to load",
        "kairots.data.sources.Miltiadous2023.Miltiadous2023.Config": "subjects to load",
        "kairots.data.sources.Kappenman2021.Kappenman2021.Config": "subjects to load",
        "kairots.data.sources.EEGMAT.EEGMAT.Config": "subjects to load",
        "kairots.data.sources.Scherer2015.Scherer2015.Config": "subjects to load",
        "kairots.data.sources.Wang2016.Wang2016.Config": "subjects to load",
        "kairots.data.sources.HARTH.HARTH.Config": "subjects to load",
        "kairots.data.sources.HAR70Plus.HAR70Plus.Config": "subjects to load",
    },
    "test_subjects": {
        "kairots.data.sources.DortmundVital.DortmundVital.Config": "subjects held out for testing",
        "kairots.data.sources.Miltiadous2023.Miltiadous2023.Config": "subjects held out for testing",
        "kairots.data.sources.Kappenman2021.Kappenman2021.Config": "subjects held out for testing",
        "kairots.data.sources.EEGMAT.EEGMAT.Config": "subjects held out for testing",
        "kairots.data.sources.Scherer2015.Scherer2015.Config": "subjects held out for testing",
        "kairots.data.sources.Wang2016.Wang2016.Config": "subjects held out for testing",
        "kairots.data.sources.SleepEDF.SleepEDF.Config": "subjects held out for testing",
        "kairots.data.sources.HARTH.HARTH.Config": "subjects held out for testing",
        "kairots.data.sources.HAR70Plus.HAR70Plus.Config": "subjects held out for testing",
    },
    "validation_subjects": {
        "kairots.data.sources.DortmundVital.DortmundVital.Config": "subjects held out for validation",
        "kairots.data.sources.Miltiadous2023.Miltiadous2023.Config": "subjects held out for validation",
        "kairots.data.sources.Kappenman2021.Kappenman2021.Config": "subjects held out for validation",
        "kairots.data.sources.EEGMAT.EEGMAT.Config": "subjects held out for validation",
        "kairots.data.sources.Scherer2015.Scherer2015.Config": "subjects held out for validation",
        "kairots.data.sources.Wang2016.Wang2016.Config": "subjects held out for validation",
        "kairots.data.sources.SleepEDF.SleepEDF.Config": "subjects held out for validation",
        "kairots.data.sources.HARTH.HARTH.Config": "subjects held out for validation",
        "kairots.data.sources.HAR70Plus.HAR70Plus.Config": "subjects held out for validation",
    },
    "validation_ratio": {
        "kairots.data.splits.ClassTimeRatio.ClassTimeRatio.Config": "share of each activity's windows for validation",
        "kairots.data.splits.Predefined.Predefined.Config": "share of the train fold for validation",
    },
    "stride_seconds": {
        "kairots.data.sources.DortmundVital.DortmundVital.Config": "seconds between window starts",
        "kairots.data.sources.Miltiadous2023.Miltiadous2023.Config": "seconds between window starts",
        "kairots.data.sources.EEGMAT.EEGMAT.Config": "seconds between window starts",
        "kairots.data.sources.CHBMIT.CHBMIT.Config": "seconds between window starts",
        "kairots.data.sources.HARTH.HARTH.Config": "seconds between window starts",
        "kairots.data.sources.HAR70Plus.HAR70Plus.Config": "seconds between window starts",
        "kairots.metrics.FalseAlarmRate.FalseAlarmRate.Config": "clock time one scored sample represents",
    },
    "moving_average": {
        "kairots.models.DUET.DUET.Config": "series decomposition kernel",
        "kairots.models.Autoformer.Autoformer.Config": "series decomposition kernel",
        "kairots.models.TimeMixer.TimeMixer.Config": "series decomposition kernel",
    },
    "feedforward": {
        "kairots.models.EEGFuseFormer.EEGFuseFormer.Config": "fusion encoder feed-forward width",
        "kairots.models.CNN3DTransformer.CNN3DTransformer.Config": "Transformer feed-forward width",
    },
    "transformer_layers": {
        "kairots.models.EEGFuseFormer.EEGFuseFormer.Config": "fusion encoder layers",
        "kairots.models.CNN3DTransformer.CNN3DTransformer.Config": "Transformer encoder layers",
    },
    "window": {
        "kairots.metrics.VUSROC.VUSROC.Config": "largest widening of a labelled range in steps",
        "kairots.models.EEGFuseFormer.EEGFuseFormer.Config": "STFT window function",
        "kairots.models.CNN3DTransformer.CNN3DTransformer.Config": "STFT window length in samples",
        "kairots.models.ESRNN.ESRNN.Config": "input window length in steps",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "input window length in steps",
    },
    "embedding": {
        "kairots.models.CGMambaNet.CGMambaNet.Config": "patch embedding width d",
        "kairots.models.CLSPREQA.CLSPREQA.Config": "patch embedding width d",
        "kairots.models.CNN3DTransformer.CNN3DTransformer.Config": "token embedding width",
    },
    "recurrent_layers": {
        "kairots.layers.Recurrent.Recurrent.Config": "stacked recurrent layers",
        "kairots.models.PeriodicLSTM.PeriodicLSTM.Config": "stacked recurrent layers",
        "kairots.models.TimeGrad.TimeGrad.Config": "stacked recurrent layers",
    },
    "categories": {
        "kairots.data.sources.M4.M4.Config": "adds M4 domain one-hot channels",
        "kairots.models.ESRNN.ESRNN.Config": "count of domain one-hot input channels",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "count of domain one-hot input channels",
        "kairots.models.PiXTime.PiXTime.Config": "variable category of each VE Table row",
    },
    "workers": {
        "kairots.models.ESRNN.ESRNN.Config": "processes for the ensemble's repeated runs",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "processes for the ensemble's repeated runs",
        "kairots.models.ETS.ETS.Config": "processes for the series groups",
    },
    "dilations": {
        "kairots.models.ESRNN.ESRNN.Config": "dilations of each dilated LSTM block",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "dilations of each dilated LSTM block",
        "kairots.models.LightweightTCN.LightweightTCN.Config": "dilations of the TCN layers",
    },
    "depth": {
        "kairots.models.Denoiser.Denoiser.Config": "noise predictor hidden layers",
        "kairots.models.CNN.CNN.Config": "blocks built, for depth-cut submodels",
    },
    "distill": {
        "kairots.strategies.DepthFL.DepthFL.Config": "mutual classifier distillation switch",
        "kairots.strategies.FjORD.FjORD.Config": "optional p_max self-distillation switch",
    },
    "depths": {
        "kairots.strategies.DepthFL.DepthFL.Config": "block counts of the depth levels",
        "kairots.strategies.FedPMT.FedPMT.Config": "trained group counts by client index",
        "kairots.strategies.ScaleFL.ScaleFL.Config": "exits kept per level",
    },
    "temperature": {
        "kairots.strategies.FjORD.FjORD.Config": "distillation softmax temperature",
        "kairots.strategies.ScaleFL.ScaleFL.Config": "exit distillation temperature tau",
        "kairots.strategies.FLwF2.FLwF2.Config": "distillation softmax temperature",
    },
    "cell": {
        "kairots.models.xLSTMMixer.xLSTMMixer.Config": "recurrent cell of the blocks",
        "kairots.models.xLSTMTime.xLSTMTime.Config": "recurrent cell of the blocks",
        "kairots.models.CfC.CfC.Config": "continuous-time cell architecture",
        "kairots.models.SegRNN.SegRNN.Config": "recurrent cell type",
        "kairots.models.ESRNN.ESRNN.Config": "dilated LSTM cell type",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "dilated LSTM cell type",
    },
    "rate_schedule": {
        "kairots.models.ESRNN.ESRNN.Config": "Adam rate changes by epoch",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "Adam rate changes by epoch",
    },
    "state_penalty": {
        "kairots.models.ESRNN.ESRNN.Config": "cell-state penalty weight",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "cell-state penalty weight",
    },
    "noise": {
        "kairots.models.ESRNN.ESRNN.Config": "input noise standard deviation",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "input noise standard deviation",
    },
    "quantile": {
        "kairots.models.ESRNN.ESRNN.Config": "pinball training quantile",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "pinball training quantile",
    },
    "series_rate_multiplier": {
        "kairots.models.ESRNN.ESRNN.Config": "per-series rate over the network rate",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "per-series rate over the network rate",
    },
    "training_epochs": {
        "kairots.models.ESRNN.ESRNN.Config": "training epochs per run",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "training epochs per run",
    },
    "nets": {
        "kairots.models.ESRNN.ESRNN.Config": "networks in the ensemble of specialists",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "networks in the ensemble of specialists",
    },
    "max_length": {
        "kairots.models.ESRNN.ESRNN.Config": "last points of a series kept",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "last points of a series kept",
    },
    "level_penalty": {
        "kairots.models.ESRNN.ESRNN.Config": "level variability penalty",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "level variability penalty",
    },
    "averaged_epochs": {
        "kairots.models.ESRNN.ESRNN.Config": "last epochs averaged into the forecast",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "last epochs averaged into the forecast",
    },
    "top": {
        "kairots.models.ESRNN.ESRNN.Config": "best networks kept per series",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "best networks kept per series",
    },
    "runs": {
        "kairots.models.ESRNN.ESRNN.Config": "independent runs averaged",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "independent runs averaged",
    },
    "gradient_clip": {
        "kairots.models.ESRNN.ESRNN.Config": "global gradient-norm clip",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "global gradient-norm clip",
    },
    "chunks": {
        "kairots.models.ESRNN.ESRNN.Config": "series chunks of the simple ensemble",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "series chunks of the simple ensemble",
    },
    "nonlinear": {
        "kairots.models.ESRNN.ESRNN.Config": "tanh layer before the adapter",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "tanh layer before the adapter",
    },
    "initial_rate": {
        "kairots.models.ESRNN.ESRNN.Config": "initial Adam rate",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "initial Adam rate",
    },
    "season_lengths": {
        "kairots.models.ESRNN.ESRNN.Config": "seasonal periods smoothed",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "seasonal periods smoothed",
    },
    "series_batch": {
        "kairots.models.ESRNN.ESRNN.Config": "series per update",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "series per update",
    },
    "ensemble": {
        "kairots.models.ESRNN.ESRNN.Config": "simple or specialists ensemble",
        "kairots.models.ESRNNBatched.ESRNNBatched.Config": "simple or specialists ensemble",
    },
    "patches": {
        "kairots.models.CGMambaNet.CGMambaNet.Config": "one-second patches per window",
        "kairots.models.CLSPREQA.CLSPREQA.Config": "one-second patches per window",
    },
    "mamba_layers": {
        "kairots.models.CGMambaNet.CGMambaNet.Config": "EEGMamba encoder depth",
        "kairots.models.CLSPREQA.CLSPREQA.Config": "EEGMamba encoder depth",
    },
    "state_size": {
        "kairots.models.CGMambaNet.CGMambaNet.Config": "Mamba-2 state size",
        "kairots.models.CLSPREQA.CLSPREQA.Config": "Mamba-2 state size",
    },
    "head_dimension": {
        "kairots.models.CGMambaNet.CGMambaNet.Config": "Mamba-2 head width",
        "kairots.models.CLSPREQA.CLSPREQA.Config": "Mamba-2 head width",
    },
    "lstm_hidden": {
        "kairots.models.CGMambaNet.CGMambaNet.Config": "BiLSTM width per direction",
        "kairots.models.CLSPREQA.CLSPREQA.Config": "BiLSTM width per direction",
    },
    "components": {
        "kairots.models.CGMambaNet.CGMambaNet.Config": "ablation variant of the network",
        "kairots.models.CLSPREQA.CLSPREQA.Config": "ablation variant of the network",
    },
    "max_depth": {
        "kairots.models.XGBoost.XGBoost.Config": "boosted tree depth",
        "kairots.models.FFORMAStyle.FFORMAStyle.Config": "boosted tree depth of the member weights",
    },
    "shrinkage": {
        "kairots.models.XGBoost.XGBoost.Config": "boosting learning rate",
        "kairots.models.FFORMAStyle.FFORMAStyle.Config": "boosting learning rate of the member weights",
    },
    "num_trees": {
        "kairots.models.XGBoost.XGBoost.Config": "boosting rounds",
        "kairots.models.FFORMAStyle.FFORMAStyle.Config": "boosting rounds of the member weights",
    },
}


def _check_home(*, field: str, homes: set[str]) -> None:
    assert homes == _SHARED_HOMES[field], (field, sorted(homes))


def _check_collision(*, field: str, homes: set[str]) -> None:
    assert field in _REVIEWED_HOMES, (field, sorted(homes))
    for owner in homes:
        assert any(fnmatchcase(owner, pattern) for pattern in _REVIEWED_HOMES[field]), (
            field,
            owner,
        )


def test_shared_config_fields_have_one_home() -> None:
    root = Path(__file__).parents[2] / "src" / "kairots"
    homes = config_field_homes(root=root)
    for field in _SHARED_HOMES:
        _check_home(field=field, homes=homes[field])
    for field, owners in homes.items():
        if len(owners) > 1:
            _check_collision(field=field, homes=owners)
    tree = ast.parse((root / "config" / "schema.py").read_text())
    derived = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "derived"
            for target in node.targets
        )
    ]
    assert len(derived) == 1 and isinstance(derived[0], ast.Dict)
    derived_fields = {
        key.value for key in derived[0].keys if isinstance(key, ast.Constant)
    }
    wildcard_fields = set()
    for field, reviewed in _REVIEWED_HOMES.items():
        assert field in homes, field
        for pattern, reason in reviewed.items():
            assert reason.strip(), (field, pattern)
            assert any(fnmatchcase(owner, pattern) for owner in homes[field]), (
                field,
                pattern,
            )
            if "*" in pattern:
                assert pattern == "kairots.models.*" and field in derived_fields, (
                    field,
                    pattern,
                )
                wildcard_fields.add(field)
    assert wildcard_fields == derived_fields


def test_new_strategy_cannot_duplicate_an_existing_shared_knob(tmp_path: Path) -> None:
    source = Path(__file__).parents[2] / "src" / "kairots"
    root = tmp_path / "kairots"
    (root / "learners").mkdir(parents=True)
    shutil.copy2(source / "learners" / "base.py", root / "learners" / "base.py")
    (root / "strategies").mkdir()
    (root / "strategies" / "Example.py").write_text(
        "class Example:\n    class Config:\n        learning_rate: float = 0.5\n"
    )
    with pytest.raises(AssertionError, match="learning_rate"):
        _check_home(
            field="learning_rate", homes=config_field_homes(root=root)["learning_rate"]
        )


@pytest.mark.parametrize(
    ("field", "owner"),
    [
        ("alpha", "kairots.strategies.Example.Example.Config"),
        ("input_length", "kairots.strategies.Example.Example.Config"),
        ("unreviewed", "kairots.models.Example.Example.Config"),
    ],
)
def test_collision_exceptions_reject_unreviewed_owners(field: str, owner: str) -> None:
    with pytest.raises(AssertionError, match=field):
        _check_collision(field=field, homes={owner})


def test_derived_shape_exception_accepts_a_new_model() -> None:
    _check_collision(
        field="input_length", homes={"kairots.models.Example.Example.Config"}
    )


def test_inherited_config_lookup_follows_python_class_order(tmp_path: Path) -> None:
    root = tmp_path / "kairots"
    root.mkdir()
    (root / "example.py").write_text(
        "class Root:\n    class Config:\n        root_value: float = 1.0\n"
        "class Left(Root): pass\n"
        "class Right(Root):\n    class Config:\n        right_value: float = 2.0\n"
        "class Child(Left, Right): pass\n"
        "class Recipe:\n    class Config(Child.Config):\n"
        "        right_value: float = 3.0\n"
    )
    assert config_field_homes(root=root)["right_value"] == {
        "kairots.example.Right.Config"
    }
