"""Build the browser demo into build/web: the page plus a zip with the package."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "web")
    output = parser.parse_args().output

    output.mkdir(parents=True, exist_ok=True)
    for path in sorted((ROOT / "web").iterdir()):
        if path.suffix in {".html", ".css", ".js"}:
            shutil.copy(path, output / path.name)

    package = ROOT / "src" / "opt_solver"
    with zipfile.ZipFile(output / "opt_solver.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "web" / "solve.py", "solve.py")
        for path in sorted(package.glob("*.py")):
            archive.write(path, f"opt_solver/{path.name}")
    print(f"demo ready in {output}")


if __name__ == "__main__":
    main()
