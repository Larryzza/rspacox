#!/usr/bin/env python3
"""Download the public NHANES files used in the data analysis.

    python nhanes/download.py [--raw-dir DIR]

For the 1999-2000 to 2017-2018 cycles: the examination, laboratory and questionnaire modules
that give the covariates, and the 2019 public-use Linked Mortality Files. For 2017-March 2020
(pre-pandemic) and August 2021-August 2023: the modules that give the target covariates, used
only to count the participants without linked outcomes. Existing files are skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import urllib.error
import urllib.request

RAW = Path(__file__).resolve().parents[1] / "data" / "nhanes" / "raw"
XPT_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
LMF_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/{name}"
XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"

QUESTIONNAIRES = ("DEMO", "BMX", "BPX", "BPQ", "DIQ", "ALQ", "SMQ", "HUQ", "MCQ")
LABS_2005 = ("GHB", "TCHOL", "HDL", "BIOPRO", "CBC")
# cycle -> (URL year folder, modules); the 1999-2004 laboratory files have their own names
MODULES = {
    "1999-2000": (1999, (*QUESTIONNAIRES, "LAB10", "LAB13", "LAB18", "LAB25")),
    "2001-2002": (2001, tuple(f"{m}_B" for m in (*QUESTIONNAIRES, "L10", "L13", "L40", "L25"))),
    "2003-2004": (2003, tuple(f"{m}_C" for m in (*QUESTIONNAIRES, "L10", "L13", "L40", "L25"))),
    **{f"{year}-{year + 1}": (year, tuple(f"{m}_{letter}" for m in (*QUESTIONNAIRES, *LABS_2005)))
       for year, letter in zip(range(2005, 2018, 2), "DEFGHIJ")},
}
LATER = {
    "2017-2020": (2017, ("P_DEMO", "P_BMX", "P_BPXO", "P_TCHOL", "P_HDL", "P_GHB")),
    "2021-2023": (2021, ("DEMO_L", "BMX_L", "BPXO_L", "TCHOL_L", "HDL_L", "GHB_L")),
}


def lmf_name(cycle: str) -> str:
    a, b = cycle.split("-")
    return f"NHANES_{a}_{b}_MORT_2019_PUBLIC.dat"


def fetch(url: str, destination: Path, xpt: bool, attempts: int = 3) -> bool:
    if destination.is_file() and destination.stat().st_size > 0:
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                payload = response.read()
        except (urllib.error.URLError, TimeoutError) as error:
            print(f"retry {attempt}/{attempts} {url}: {error}")
            time.sleep(2 * attempt)
            continue
        valid = payload.startswith(XPT_MAGIC) if xpt else payload and b"<html" not in payload[:2000].lower()
        if not valid:
            print(f"unexpected content from {url}")
            return False
        partial = destination.with_suffix(destination.suffix + ".part")
        partial.write_bytes(payload)
        partial.replace(destination)
        print(f"downloaded {destination.parent.name}/{destination.name}")
        return True
    return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    args = parser.parse_args(argv)
    failed = []
    for cycle, (year, modules) in {**MODULES, **LATER}.items():
        for name in modules:
            url = XPT_URL.format(year=year, name=name)
            if not fetch(url, args.raw_dir / cycle / f"{name}.xpt", xpt=True):
                failed.append(url)
    for cycle in MODULES:
        url = LMF_URL.format(name=lmf_name(cycle))
        if not fetch(url, args.raw_dir / "mortality" / lmf_name(cycle), xpt=False):
            failed.append(url)
    if failed:
        print("failed:", *failed, sep="\n  ")
        return 1
    print(f"all files in {args.raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
