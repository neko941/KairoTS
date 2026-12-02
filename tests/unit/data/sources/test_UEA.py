from kairots.data.sources.UEA import UEA, ZENODO_RECORDS


def test_uea_emixup_problems_keep_their_schema_and_raw_cache_paths() -> None:
    expected = {
        "Handwriting": (3, 152, 26),
        "Heartbeat": (61, 405, 2),
        "SelfRegulationSCP1": (6, 896, 2),
        "SelfRegulationSCP2": (7, 1152, 2),
    }
    for problem, (channels, length, classes) in expected.items():
        config = UEA.Config(variant=problem)
        files = UEA.raw_files(config=config)
        remotes = UEA.remote_files(config=config)
        schema = UEA.VARIANTS[problem]

        assert len(schema[2]) == channels
        assert schema[3:] == (length, classes)
        assert [path.as_posix() for path in files] == [
            f"datasets/UEA/raw/{problem}/{problem}_{fold}.ts"
            for fold in ("TRAIN", "TEST")
        ]
        assert all(
            f"/records/{ZENODO_RECORDS[problem]}/files/" in remote.urls[0]
            for remote in remotes
        )
