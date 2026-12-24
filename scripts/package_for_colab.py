"""Package the clean-room StructVOI repository (code + tests + docs, zero data/cache) for Colab A100."""

from __future__ import annotations

import zipfile
from pathlib import Path

INCLUDE_DIRS = ("src", "tests", "docs", "scripts")
INCLUDE_FILES = ("README.md", "pyproject.toml")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_zip = root / "dist" / "structvoi_cleanroom.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in INCLUDE_FILES:
            p = root / fname
            if p.exists():
                zf.write(p, arcname=f"structvoi_cleanroom/{fname}")
        for dname in INCLUDE_DIRS:
            d = root / dname
            if not d.exists():
                continue
            for p in sorted(d.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    rel = p.relative_to(root).as_posix()
                    zf.write(p, arcname=f"structvoi_cleanroom/{rel}")

    print(f"Created clean-room bundle: {out_zip} ({out_zip.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
