"""Load train and labeled test telemetry for each server.

Title: Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network
Authors: Su et al.
Venue: ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2019
DOI: 10.1145/3292500.3330672
Preprint: none
Code: none
ID: 5250
Family: Data > Source
Tasks: Anomaly detection
Variates: 38
Clients: 8 machines (group1) · 1 joined series or 28 machines (all)
Download: Auto

Each machine has a train file (unlabeled, mostly normal), a test file and per-step test labels, 38 channels each.
Rows get an integer `date` (train then test) and a `fold` (`train`/`test`).
They also get a `label`.
The label is 0 on train.
Anomaly detection here trains on normal-only data and never reads train labels.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate
from kairots.data.sources import _anomaly

URL_ROOT = (
    "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/"
    "ServerMachineDataset"
)
PARTS = ("train", "test", "test_label")


@dataclass(kw_only=True)
class SMD(Multivariate):
    GROUP = "Anomaly benchmarks"
    TASKS = ("AnomalyDetection",)
    VARIANTS: ClassVar[dict[str, dict[str, tuple[str, str, str]]]] = {
        "group1": {
            "machine-1-1": (
                "ecebd2933ccdc1126e2abbfb538762db" + "de16410cebc77257a7b96e1e1fbcf753",
                "bdb801d8d52ce6b0c4a20c310edf31b5" + "cee9bc82eb84fb38e7d4a19309b16ddb",
                "cddf33441ae480c6074e173c897d4715" + "eb893f24a7078d3d3e1b79b200c7cd19",
            ),
            "machine-1-2": (
                "7f6f63ec34ce616c87b4c30d66fd52ad" + "1b21149634ae3ff7bb1827a76d6ef79a",
                "f409991af7c049d3f286a8cf89dc2fa9" + "9114bea8753f6c3aea4bd24cb03eb015",
                "c2dbb3e4f89c9eb48f30fd1ddae48b80" + "e7ae7ad7ca9abf2ffd71b6557ef2bb20",
            ),
            "machine-1-3": (
                "a4ef16a49d921e0ba9497ce2690d3833" + "eb4a85f9a8a88392de4c3fde42e413ac",
                "f3c134d45ffa7aed66587dba89311139" + "6c8c7ea3b6fa7f76895955b26b1a75ef",
                "755d57179625682172ae85f9483749cf" + "f576ff3282d0af294271a40ab6ea7b28",
            ),
            "machine-1-4": (
                "2ec56c43f91684aa4751a6b72d359669" + "266712dd69bdc7efda3dc60c0ade1156",
                "98ade00e57eac63e8f81a506a8e84880" + "3b58590835ab2b3cf53d1f0459900bd3",
                "a470a3f7b66ec3d080fc5ee3d9565e0f" + "3bfcfa16a1650259f771736327fa9a8b",
            ),
            "machine-1-5": (
                "69061055f43413863434cb9c0424c14b" + "13a7a0817056a8fd9439e53dc365fc0b",
                "98b8979f21b4b68c7308f38dd093b9bf" + "f4275814578365103c692f28f60f61c5",
                "e7e2e611e12b5e9e2558ed955ad271f1" + "f408fbdd7fbbfdfc72eb745ade567815",
            ),
            "machine-1-6": (
                "27e1765c04c2a5d08f39d98e7979e776" + "4886fc733c36382fe081157a5ac0b9d8",
                "0797fe4bfd25ef13c830955cb9f2a36b" + "4c9d5da265b8e91702408b6b048267f4",
                "8359ffa67b5421b0b9967ccf396a58c7" + "b3bf52fa24c3f95e6b9df6486f1d6365",
            ),
            "machine-1-7": (
                "dddb9f770bdb8b1b952263e0cc4f000b" + "6f8ec612941dd3eb7a303994f257edf8",
                "785a3f542ef6ac171a3af55c534f9ca5" + "98d53fa0371010172c72e33af4588d16",
                "24b3ce00bf2c56b571775a2b28d4e50e" + "d27d050d77a031fa16c11ef3e51809b8",
            ),
            "machine-1-8": (
                "3b46e9754ec06bebd0bf3fe68dbe28b2" + "a4b67298e795c9501d97f42083e337fc",
                "b8784c3b4169f8a0a2ed9f47b00070d7" + "2ed214dae0307553b8cfdb80c712d779",
                "8019476032c4c5b4b80127cfb9e74ee7" + "d57fbbd558aa15097518713e16463a47",
            ),
        },
        "all": {
            "machine-1-1": (
                "ecebd2933ccdc1126e2abbfb538762db" + "de16410cebc77257a7b96e1e1fbcf753",
                "bdb801d8d52ce6b0c4a20c310edf31b5" + "cee9bc82eb84fb38e7d4a19309b16ddb",
                "cddf33441ae480c6074e173c897d4715" + "eb893f24a7078d3d3e1b79b200c7cd19",
            ),
            "machine-1-2": (
                "7f6f63ec34ce616c87b4c30d66fd52ad" + "1b21149634ae3ff7bb1827a76d6ef79a",
                "f409991af7c049d3f286a8cf89dc2fa9" + "9114bea8753f6c3aea4bd24cb03eb015",
                "c2dbb3e4f89c9eb48f30fd1ddae48b80" + "e7ae7ad7ca9abf2ffd71b6557ef2bb20",
            ),
            "machine-1-3": (
                "a4ef16a49d921e0ba9497ce2690d3833" + "eb4a85f9a8a88392de4c3fde42e413ac",
                "f3c134d45ffa7aed66587dba89311139" + "6c8c7ea3b6fa7f76895955b26b1a75ef",
                "755d57179625682172ae85f9483749cf" + "f576ff3282d0af294271a40ab6ea7b28",
            ),
            "machine-1-4": (
                "2ec56c43f91684aa4751a6b72d359669" + "266712dd69bdc7efda3dc60c0ade1156",
                "98ade00e57eac63e8f81a506a8e84880" + "3b58590835ab2b3cf53d1f0459900bd3",
                "a470a3f7b66ec3d080fc5ee3d9565e0f" + "3bfcfa16a1650259f771736327fa9a8b",
            ),
            "machine-1-5": (
                "69061055f43413863434cb9c0424c14b" + "13a7a0817056a8fd9439e53dc365fc0b",
                "98b8979f21b4b68c7308f38dd093b9bf" + "f4275814578365103c692f28f60f61c5",
                "e7e2e611e12b5e9e2558ed955ad271f1" + "f408fbdd7fbbfdfc72eb745ade567815",
            ),
            "machine-1-6": (
                "27e1765c04c2a5d08f39d98e7979e776" + "4886fc733c36382fe081157a5ac0b9d8",
                "0797fe4bfd25ef13c830955cb9f2a36b" + "4c9d5da265b8e91702408b6b048267f4",
                "8359ffa67b5421b0b9967ccf396a58c7" + "b3bf52fa24c3f95e6b9df6486f1d6365",
            ),
            "machine-1-7": (
                "dddb9f770bdb8b1b952263e0cc4f000b" + "6f8ec612941dd3eb7a303994f257edf8",
                "785a3f542ef6ac171a3af55c534f9ca5" + "98d53fa0371010172c72e33af4588d16",
                "24b3ce00bf2c56b571775a2b28d4e50e" + "d27d050d77a031fa16c11ef3e51809b8",
            ),
            "machine-1-8": (
                "3b46e9754ec06bebd0bf3fe68dbe28b2" + "a4b67298e795c9501d97f42083e337fc",
                "b8784c3b4169f8a0a2ed9f47b00070d7" + "2ed214dae0307553b8cfdb80c712d779",
                "8019476032c4c5b4b80127cfb9e74ee7" + "d57fbbd558aa15097518713e16463a47",
            ),
            "machine-2-1": (
                "d6eb13ff74a537cf33686319fffdd4cd" + "cb394862570a3acd519b4c37af97cd2e",
                "2d103661799271be958227907950a1c7" + "6803356442d60a4070671cc0abbefb20",
                "416dd20a447f38b8d9394382293ed44f" + "509c1c3f99c4aa2fbff179498626dbdc",
            ),
            "machine-2-2": (
                "e2e0f52994c8c884f9552c6289e42268" + "d9d988ba7c7abadcc0d8dcd8ba993c30",
                "1cb0dd0a4b8738b184c62bb07700e680" + "0e029f7a76a715fe0ee147c603b2f2c8",
                "b09e71b3aafe71d9ee73a4058b30efcf" + "67dc80df98d3b7b7a8ec019ea3b769c4",
            ),
            "machine-2-3": (
                "d2b0fc37d08cb727438598a1b09ced94" + "f71f7792a9b4d057242e2ce8f2580e13",
                "eaa24c78ff438eec2f847c09eb4de6ab" + "8dbe8a0bb8d77b52ac4ecdee5bd21a7d",
                "5768ce5280cb5ce4bee6d8bb3c710581" + "9574d5e82f7d517d61495efa9d4f566e",
            ),
            "machine-2-4": (
                "077a5c18649b9d260d8dcbd4cfbf10b1" + "6cb83719a52013410cf3b5dc6a802fa6",
                "85ba3101b9ab6a7684cd897b2d4c78e8" + "5caa6f5ef1c4f0e153479f4fca01cf38",
                "c26a6dabfd2ab4aec34c40919100e13e" + "52e17ad0e6b702dd038f582b2c633b01",
            ),
            "machine-2-5": (
                "940cdf20a8345fdeeb8043efd7ce9f75" + "06fe0e7f5f89f8b50edf19b61b304136",
                "842588acfb9299735a785757fcadd98c" + "c7f69b6a511d28e54e1af05c5e95137b",
                "9966e4092bece4e0ef60ef54d85396c4" + "9c22da64334aad82a9fc2f3842d2ef15",
            ),
            "machine-2-6": (
                "dc30adaef939060aebea3836c691e3d1" + "bb47da593fa43553acbc52c6825dc8ae",
                "c895144b7c7fb1ff960f506132d5aeef" + "ebce4325efad908d071fb7df5b3b1cf1",
                "6fe3dd209542dc6a20879618c40ef6f5" + "d55ce60f2da2902c311d9f0fff3c1ee0",
            ),
            "machine-2-7": (
                "32e9d88b18bf1b377a2bd0a6d5de2a76" + "6f36c58781e76dbe2491b0347557dec2",
                "58c3dfd109437ccbedab9d36608d3287" + "4c2ae5473484c5941f85349baf32cef8",
                "d9d7aceca750277dd28883f7b5b34da3" + "653652ea9c96de78baa84daeebc4a9b7",
            ),
            "machine-2-8": (
                "01ae9289566e3518cf738518a25edb08" + "12f889e8ed1dada057f4693ac5dda23c",
                "846207955c546f0c3ea57aa7032b8e3c" + "207ad67632a0605c8273f182059d1a72",
                "22fbe94e06e56b6035fcc10383bac90d" + "84ff4604f9063009a3940747f92d8105",
            ),
            "machine-2-9": (
                "465db893338b6f14985dd30ac2ff20a3" + "19246bb8584cd0a9a4aaacf52cbc2f1f",
                "8d93ccd1a6606de3f665cb2e905d206b" + "60ad2b2a58f47e9561b9bb67a2cd4f28",
                "eab9425847aa5c7c63485047a49b1bfc" + "9cf44ed88a0d1be84e2fd0a16d0ba895",
            ),
            "machine-3-1": (
                "c1186ac085809c0590467dd42f4f1218" + "0012ebd994c1e615250dbed2a3588111",
                "b110b204ba4919250351eba7aa253d73" + "ab54af0cf18e272b9b284de5fa7df88d",
                "549348a9c63ed922e85157885bcb2128" + "9a8c9f5af94b50147a21cb7b928220ec",
            ),
            "machine-3-2": (
                "7cabed178422f7772425c6cabc3c20a1" + "f7dedc3ab2a950f90a9edfcef3b5b3e3",
                "5f83ded5fbfb9b682030bdd7dd82eb53" + "a77f9caa3773ddcc7e38db73c25db46e",
                "1bbf4223cc6083f718f1d6022e2a48d4" + "8af44b08cdfa80048aa51af34d5111c3",
            ),
            "machine-3-3": (
                "6bbad775c6ef6319abba08aaa6faa2be" + "fb2cd570f9db85b80413ae6fdf1047a4",
                "ecc3140ce24869a44ebac9b03ca372fb" + "1a6eb7e5bde96946f1a350283d4b152a",
                "4e2c657f613759f11f167c5540d04772" + "3d41d8a3c76467fa4daafcc8a7112035",
            ),
            "machine-3-4": (
                "a27a88c5d96c3384e07776dd2ced9956" + "f7ea78b1070b87786352bc6024129d72",
                "07e1b43e20b7d8300fcd4b4f45ea47ea" + "8c851f3dbd7d1fe971139c32f039357e",
                "5c1f09b85c53d1936eff1e044c5f7413" + "b07f10fd641934b4aba9b2669485b7be",
            ),
            "machine-3-5": (
                "7eb4f157d5aace0f5758c8035a4cc904" + "45fc0d3ae59c57b1bf00d7e62c363bba",
                "85dbb13b3076981ad917f42081b71a14" + "40d8b2aafd9bee626f0d1cacff43fcd6",
                "8a17a0dff8cc0062124997d665a2055c" + "c1c08daffffb9a63ccfd21f7d10bea8f",
            ),
            "machine-3-6": (
                "88b8164dccfe67704e83c0919aa40bf1" + "d4b8d682aff0b947d4cdd1ec4f900b84",
                "04f746a4dde41adbfe5727c6ff77839d" + "1b0b21d6d65bdb0253557e0391c5d44c",
                "2bef9db1d998172c61008f593a753737" + "7179ef4f24963001203c1e48345e9b61",
            ),
            "machine-3-7": (
                "5eb1f16e62c30eb498e968b2c6da3e8f" + "60c8367e264f771245a970362d7d8574",
                "a4588c1f39905d03bd24fce65052e7b1" + "75fba336d081843325ef780c9ed8cdad",
                "80b3a19dfd0af2d800c2388474543bdc" + "b723ba582b0f4a986d68f920b757c73c",
            ),
            "machine-3-8": (
                "414ba622ae70118948a3940009ce4e90" + "580b494ea07f9e03893c26e102edd855",
                "fa79d5dad3a703fbc13faf0eab26d946" + "6b74789f2bb0d22776f2adaa4236f085",
                "dc834a5b5e9a194f5367423c29410afc" + "b622e0e47d7d3362979dd280de713220",
            ),
            "machine-3-9": (
                "7896b57b65da1d48ee992ba128fb914a" + "e7e6d2bef8ea4ed8df039657fc017468",
                "5a8968c269a8a3562e54235aa05344b2" + "62f44829c2bae04cf9f5d364f388310d",
                "bdaf308affb4653e3e5826177e7e27c8" + "83294d2fa8cf48364850ef5a4dac2282",
            ),
            "machine-3-10": (
                "8f8258b3a85fe8aa5badb05e66b0cdd3" + "405be5f180f0d418bc24c30503207fd2",
                "febaf197d4a8864f3a70a5e5c0926d6d" + "ab8f1b515cf0d90d31ee81a22d80392f",
                "d2b87c9c1d1950f0b29eaca0edf4706b" + "917984799f6d9b5c1472435832fe3abd",
            ),
            "machine-3-11": (
                "a2e531cf2bf9b8d833a0b6e7c42a596b" + "1d3a64578a1c140537add46156bde4e9",
                "c62f52e65d1b892ef8c556b38aa5c1d3" + "504cf0cdd97a94e7df08985b922d7af0",
                "ce306777bd66e9ea81de726018e440d4" + "9afcc98415cb0db7d99367dddf398f1b",
            ),
        },
    }

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "SMD"
        variant: str = "group1"
        raw_path: str = "datasets/SMD/raw"
        input_channels: tuple[str, ...] = tuple(
            f"channel_{index:02d}" for index in range(38)
        )
        # Variant `all`: one client per machine instead of one joined series.
        entities: bool = False
        # Min-max scale the train and the test part each by its own range (the IncFed
        # MD-RS code). The test range is then read from test data; use with Identity.
        scale_files: bool = False

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown SMD group {config.variant!r}")
        machines = cls.VARIANTS[config.variant]
        return [
            Path(config.raw_path) / part / f"{machine}.txt"
            for machine in machines
            for part in PARTS
        ]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown SMD group {config.variant!r}")
        machines = cls.VARIANTS[config.variant]
        return tuple(
            RemoteFile(
                path=f"{part}/{machine}.txt",
                urls=(f"{URL_ROOT}/{part}/{machine}.txt",),
                sha256=digest,
            )
            for machine, digests in machines.items()
            for part, digest in zip(PARTS, digests, strict=True)
        )

    @classmethod
    def load(cls, *, config: Config) -> SMD:
        if config.variant not in cls.VARIANTS:
            raise ValueError(f"unknown SMD group {config.variant!r}")
        machines = cls.VARIANTS[config.variant]
        root = Path(config.raw_path)
        clients: list[tuple[str, pl.DataFrame]] = []
        for machine in machines:
            train, test, labels = (
                np.loadtxt(root / part / f"{machine}.txt", delimiter=",", ndmin=2)
                for part in PARTS
            )
            if train.shape[1] != len(config.input_channels) or len(labels) != len(test):
                raise ValueError(f"{machine}: unexpected SMD file shapes")
            if config.scale_files:
                train, test = (_anomaly.scaled(values=part) for part in (train, test))
            values = np.concatenate([train, test]).astype(np.float32)
            clients.append(
                (
                    machine,
                    pl.DataFrame(
                        {
                            "date": np.arange(len(values)),
                            "fold": ["train"] * len(train) + ["test"] * len(test),
                            "label": np.concatenate(
                                [np.zeros(len(train)), labels[:, 0]]
                            ).astype(np.int32),
                            **dict(zip(config.input_channels, values.T, strict=True)),
                        }
                    ),
                )
            )
        joined = config.variant == "all" and not config.entities
        if joined:
            train_rows: list[np.ndarray] = []
            test_rows: list[np.ndarray] = []
            test_labels: list[np.ndarray] = []
            for _, frame in clients:
                train = frame.filter(pl.col("fold") == "train")
                test = frame.filter(pl.col("fold") == "test")
                train_rows.append(train.select(config.input_channels).to_numpy())
                test_rows.append(test.select(config.input_channels).to_numpy())
                test_labels.append(test.get_column("label").to_numpy())
            train_values = np.concatenate(train_rows)
            test_values = np.concatenate(test_rows)
            values = np.concatenate((train_values, test_values))
            labels = np.concatenate(
                (np.zeros(len(train_values), dtype=np.int32), *test_labels)
            )
            frame = pl.DataFrame(
                {
                    "date": np.arange(len(values)),
                    "fold": ["train"] * len(train_values) + ["test"] * len(test_values),
                    "label": labels,
                    **dict(zip(config.input_channels, values.T, strict=True)),
                }
            )
            clients = [("SMD", frame)]
        return cls(
            name="SMDAll"
            if joined
            else "SMDMachines"
            if config.variant == "all"
            else "SMDGroup1",
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "machines": list(machines),
            },
        )
