"""Australian river dissolved-oxygen stations as redistributed by XLinear: 7 channels every 15 minutes.

`variant` picks the station.
`409215` is the Murray River at Tocumwal (103,827 rows, 2022-06 to 2025-05).
`425012` is the Darling River upstream of Weir 32 (77,335 rows, 2023-03 to 2025-05).
Six water-quality and flow channels and the dissolved oxygen `OT`, the endogenous target of XLinear's exogenous forecasting.
The files come from the official XLinear repository (MIT license) at a pinned commit.
Their upstream is the Victorian water monitoring portal (409215) and WaterNSW real-time data (425012).
"""

from dataclasses import dataclass
from pathlib import Path

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate
from kairots.data.sources.CropYield import XLINEAR_DATA, read_xlinear_csv


@dataclass(kw_only=True)
class DissolvedOxygen(Multivariate):
    GROUP = "Weather and air"
    TASKS = ("Forecasting",)
    CHANNELS = {
        "409215": (
            "Salinity as Electrical Conductivity (EC)",
            "Stream Water Level",
            "Streamflow",
            "Turbidity",
            "Water Temperature",
            "pH",
            "OT",
        ),
        "425012": (
            "DissolvedOxygensaturation",
            "ElectricalConductivity25degC",
            "MeanWaterLevel",
            "MeanDischargeRate",
            "ElectricalConductivityuncorrected",
            "WaterTemperature",
            "OT",
        ),
    }
    SHA256 = {
        "409215": "b2129a5ae98bd2994aa3488bdbd845e948904cdb1391bcd85dbf59ae3a0f32c8",
        "425012": "8f29fc51c1966adb6e9b47769d41912893cdb2477cc441e18d9c5006ae5fbfb3",
    }

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "DissolvedOxygen"
        variant: str = "409215"
        raw_path: str = "datasets/DissolvedOxygen/raw"
        # Empty takes the station's channels.
        input_channels: tuple[str, ...] = ()

        def __post_init__(self) -> None:
            if self.variant not in DissolvedOxygen.CHANNELS:
                raise ValueError(
                    f"DissolvedOxygen variant is one of {list(DissolvedOxygen.CHANNELS)}"
                )
            if not self.input_channels:
                self.input_channels = DissolvedOxygen.CHANNELS[self.variant]

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        """Raw files this source reads, known without reading them."""
        return [Path(config.raw_path) / f"do_{config.variant}.csv"]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        """The station's CSV in the official XLinear repository."""
        name = f"do_{config.variant}.csv"
        return (
            RemoteFile(
                path=name,
                urls=(f"{XLINEAR_DATA}/environment/{name}",),
                sha256=cls.SHA256[config.variant],
            ),
        )

    @classmethod
    def load(cls, *, config: Config) -> DissolvedOxygen:
        (path,) = cls.raw_files(config=config)
        return cls(**read_xlinear_csv(path=path, config=config, frequency="15min"))
