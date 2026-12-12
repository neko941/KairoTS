"""Format KairoTS code, then check the style rules that cannot be autofixed.

Fix mode: ruff autofix (unused imports, import order), then the ruff formatter.
Both modes then check ruff lint: type hints ANN, names N, and unused variables F841.
They also check scripts/check_style.py for keyword-only defs, annotations, and glossary names.
They then rewrite (or, in check mode, compare) the README coverage table.
Check mode also checks repository docs and reports AI-SLOP Detector and Semgrep findings in src.
It reports dependency updates and known vulnerabilities from requirements-check.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from sysconfig import get_path

ROOT = Path(__file__).parents[1]
TARGETS = ["src", "tests", "scripts"]


def run(*, args: list[str], executable: str = sys.executable) -> int:
    print("$ " + " ".join([Path(executable).name, *args]), flush=True)
    try:
        return subprocess.call([executable, *args], cwd=ROOT)
    except FileNotFoundError:
        print(
            f"Missing {Path(executable).name}. Install the dev extra and the tools group.",
            file=sys.stderr,
        )
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="report only; write nothing"
    )
    check = parser.parse_args().check
    codes = []
    if check:
        codes.append(run(args=["-m", "ruff", "format", "--check", *TARGETS]))
    else:
        codes.append(run(args=["-m", "ruff", "check", "--fix", "-q", *TARGETS]))
        codes.append(run(args=["-m", "ruff", "format", *TARGETS]))
    codes.append(run(args=["-m", "ruff", "check", *TARGETS]))
    if check:
        codes.append(
            run(
                args=[
                    "-m",
                    "slop_detector.cli",
                    "--project",
                    "src",
                    "--no-history",
                    "--ci-mode",
                    "soft",
                ]
            )
        )
        scripts = Path(get_path("scripts"))
        suffix = ".exe" if sys.platform == "win32" else ""
        codes.append(
            run(
                args=[
                    "scan",
                    "--config",
                    "p/python",
                    "--metrics=off",
                    "--disable-version-check",
                    "src",
                ],
                executable=str(scripts / f"semgrep{suffix}"),
            )
        )
        codes.append(
            run(
                args=["pyproject.toml", "--extra", "dev"],
                executable=str(scripts / f"requirements-check{suffix}"),
            )
        )
    codes.append(run(args=["scripts/check_style.py"]))
    codes.append(
        run(args=["-m", "kairots", "catalog", *(["--check"] if check else [])])
    )
    if check:
        codes.append(run(args=["-m", "kairots", "check", "docs"]))
    return max(codes)


if __name__ == "__main__":
    sys.exit(main())
