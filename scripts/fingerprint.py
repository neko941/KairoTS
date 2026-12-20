"""Record every model's seeded weights, outputs and gradients, or compare two records.

Usage: python scripts/fingerprint.py write OUT.json [--source SRC]; python scripts/fingerprint.py compare BEFORE.json AFTER.json.
A refactor that keeps every model's behaviour gives two equal records.
Run `write` on a checkout of the old commit (`--source` its src directory) and on the new one, then `compare`.
Each model is built from its default Config for every head it implements, seeded, and run on one seeded batch in eval and train mode.
Train mode also records the gradients of the summed output, except for sampling heads.
Every tensor is stored as a SHA-256 digest of its shape, dtype and bytes, so equal records mean bit-identical tensors (NaN included).
Setups that cannot be built or run here (a missing optional package, a download) are recorded as their error, so both sides must fail the same way."""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1]
# A few setups need non-default settings to run on a plain batch, or cover options that switch shared code.
VARIANTS: dict[str, list[dict[str, Any]]] = {
    "ConvNeXtBiLSTM": [{"pretrained": False}],
    "PatchTST": [
        {},
        {"decomposition": True},
        {"padding_patch": "none"},
        {"positional": "sincos"},
    ],
    "PatchTST/Imputation": [
        {"padding_patch": "trim_start", "stride": 16, "patch_length": 16}
    ],
    "DLinear": [{}, {"individual": True}],
    "TimeKAN": [{}, {"reference": "code"}],
    "Autoformer/Forecasting": [
        {},
        {"activation": "relu"},
        {"calendar_embedding": "fixed"},
    ],
    "Transformer": [{}, {"activation": "relu"}],
}


SAMPLING = {"Samples", "Generation"}


def _digest(*, value: Any) -> Any:
    """Tensors, nested in dicts, lists and tuples, as digests; anything else as text."""
    import torch

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        content = f"{tuple(tensor.shape)}|{tensor.dtype}|".encode()
        content += (
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            if tensor.numel()
            else b""
        )
        return hashlib.sha256(content).hexdigest()
    if isinstance(value, dict):
        return {str(key): _digest(value=item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_digest(value=item) for item in value]
    return str(value)


def _batch(*, name: str, config: Any, channels: int) -> Any:
    import torch

    torch.manual_seed(1)
    length = getattr(config, "input_length", 16) or 16
    if name == "Informer":
        length = config.input_length + config.output_length
    batch_x = torch.randn(2, length, channels)
    calendar = getattr(config, "calendar_channels", 0) or 0
    if name == "Informer" and calendar:
        # Scaled calendar marks, as the Informer tests use.
        batch_x[..., -calendar:] = -0.5
    return batch_x


def _record(*, name: str, head: str, model: Any, config: Any) -> dict[str, Any]:
    import torch

    width = getattr(config, "input_channels", 1) or 1
    calendar = getattr(config, "calendar_channels", 0) or 0
    results: dict[str, Any] = {}
    batch_x = None
    ran = False
    for mode in ("eval", "train"):
        getattr(model, mode)()
        # Imputation heads read values and a mask, so try the doubled width too.
        for channels in (width + calendar, 2 * width + calendar):
            batch_x = _batch(name=name, config=config, channels=channels)
            try:
                torch.manual_seed(2)
                with torch.no_grad():
                    results[mode] = _digest(value=model(batch_x=batch_x))
                ran = True
                break
            except Exception as error:  # noqa: BLE001 - recorded, compared as text.
                results[mode] = f"forward {type(error).__name__}: {str(error)[:80]}"
    # Sampling heads draw many diffusion samples; their gradients need more memory than a laptop has.
    if ran and head not in SAMPLING:
        try:
            model.train()
            model.zero_grad()
            torch.manual_seed(2)
            output = model(batch_x=batch_x)
            outputs = output.values() if isinstance(output, dict) else [output]
            tensors = [
                tensor
                for tensor in outputs
                if isinstance(tensor, torch.Tensor) and tensor.requires_grad
            ]
            if tensors:
                torch.stack(
                    [tensor.float().sum() for tensor in tensors]
                ).sum().backward()
                results["gradients"] = {
                    key: _digest(value=parameter.grad)
                    for key, parameter in model.named_parameters()
                    if parameter.grad is not None
                }
            del output, tensors
        except Exception as error:  # noqa: BLE001 - recorded, compared as text.
            results["gradients"] = f"backward {type(error).__name__}"
    return results


def write(*, out: Path, source: Path) -> None:
    sys.path.insert(0, str(source))
    import torch

    from kairots.registry import get, names

    record: dict[str, Any] = {}
    for name in names(category="models"):
        try:
            model_type = get(category="models", name=name)
        except Exception as error:  # noqa: BLE001 - recorded, compared as text.
            record[name] = f"import {type(error).__name__}"
            continue
        for head in sorted(model_type.heads()):
            options = VARIANTS.get(f"{name}/{head}", VARIANTS.get(name, [{}]))
            for index, variant in enumerate(options):
                key = f"{name}/{head}/{index}"
                try:
                    config = model_type.Config(head=head, **variant)
                    torch.manual_seed(0)
                    model = model_type(config=config)
                except Exception as error:  # noqa: BLE001 - recorded, compared as text.
                    record[key] = f"build {type(error).__name__}: {str(error)[:80]}"
                    continue
                record[key] = {
                    "state": _digest(value=dict(model.state_dict())),
                    "results": _record(
                        name=name, head=head, model=model, config=config
                    ),
                }
                del model
                gc.collect()
    out.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
    built = sum(isinstance(entry, dict) for entry in record.values())
    print(f"{out}: {len(record)} setups, {built} built")


def compare(*, before: Path, after: Path) -> int:
    old = json.loads(before.read_text(encoding="utf-8"))
    new = json.loads(after.read_text(encoding="utf-8"))
    changed = sorted(
        key for key in old.keys() | new.keys() if old.get(key) != new.get(key)
    )
    print(f"{len(old)} setups before, {len(new)} after, {len(changed)} differ")
    for key in changed:
        print(f"  {key}")
    return 1 if changed else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record or compare model fingerprints."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    writer = commands.add_parser("write")
    writer.add_argument("out", type=Path)
    writer.add_argument("--source", type=Path, default=ROOT / "src")
    comparer = commands.add_parser("compare")
    comparer.add_argument("before", type=Path)
    comparer.add_argument("after", type=Path)
    parsed = parser.parse_args()
    if parsed.command == "write":
        write(out=parsed.out, source=parsed.source)
    else:
        raise SystemExit(compare(before=parsed.before, after=parsed.after))


if __name__ == "__main__":
    main()
