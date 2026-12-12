# Examples

Each example adds a model and a strategy from outside KairoTS, and runs with KairoTS installed (`pip install git+https://github.com/neko941/KairoTS`).

- **`single_file.py`:** classes and the command line in one file: `python single_file.py --config single_file.json`.
- **`two_files/`:** classes and an offline dataset in `components.py`, run from `run.py`: `cd two_files && python run.py`.
- **`package/`:** a package that declares its classes as entry points: `pip install ./package`, then `python -m kairots --config package/config.json`.

See [Outside KairoTS](../docs/customization/outside.md) for how each one works.
