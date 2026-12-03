"""Download MIT-BIH Arrhythmia (mitdb) and Noise Stress Test (nstdb) databases via wfdb."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import wfdb


MITDB_EXPECTED_COUNT = 48
NSTDB_REQUIRED_RECORDS = ["bw", "em", "ma"]


def _has_mitdb_records(mitdb_dir: Path) -> bool:
    hea_stems = sorted(p.stem for p in mitdb_dir.glob("*.hea"))
    if len(hea_stems) < MITDB_EXPECTED_COUNT:
        return False
    return all(
        (mitdb_dir / f"{r}.dat").exists() and (mitdb_dir / f"{r}.atr").exists()
        for r in hea_stems
    )


def _has_nstdb_records(nstdb_dir: Path) -> bool:
    return all(
        (nstdb_dir / f"{r}.hea").exists() and (nstdb_dir / f"{r}.dat").exists()
        for r in NSTDB_REQUIRED_RECORDS
    )


def download_datasets(data_dir: Path, force: bool = False) -> None:
    mitdb_dir = data_dir / "mitdb"
    nstdb_dir = data_dir / "nstdb"
    mitdb_dir.mkdir(parents=True, exist_ok=True)
    nstdb_dir.mkdir(parents=True, exist_ok=True)

    if not force and _has_mitdb_records(mitdb_dir):
        print(f"[mitdb] Already present and complete at {mitdb_dir}; skipping.")
    else:
        print(f"[mitdb] Downloading all records to {mitdb_dir} ...")
        wfdb.dl_database("mitdb", dl_dir=str(mitdb_dir), overwrite=force)
        if not _has_mitdb_records(mitdb_dir):
            raise RuntimeError(f"mitdb download incomplete in {mitdb_dir}")
        print("[mitdb] Download verified.")

    if not force and _has_nstdb_records(nstdb_dir):
        print(f"[nstdb] Already present (bw, em, ma) at {nstdb_dir}; skipping.")
    else:
        print(f"[nstdb] Downloading {NSTDB_REQUIRED_RECORDS} to {nstdb_dir} ...")
        wfdb.dl_database(
            "nstdb",
            dl_dir=str(nstdb_dir),
            records=NSTDB_REQUIRED_RECORDS,
            annotators=None,
            overwrite=force,
        )
        if not _has_nstdb_records(nstdb_dir):
            raise RuntimeError(f"nstdb download incomplete in {nstdb_dir}")
        print("[nstdb] Download verified.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Root directory where mitdb/ and nstdb/ will be stored.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist locally.",
    )
    args = parser.parse_args()
    download_datasets(args.data_dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
