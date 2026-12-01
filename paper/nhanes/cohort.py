#!/usr/bin/env python3
"""Build the analysis pool of the data analysis.

    python nhanes/cohort.py [--raw-dir DIR]

Writes ``data/nhanes/cohort.csv``: the participants of the 1999-2000 to 2017-2018 cycles aged
40-79 at the examination, examined in the mobile examination centre, eligible for linkage to the
2019 public-use Linked Mortality File, and with all five risk factors (systolic blood pressure,
total and HDL cholesterol, HbA1c and body mass index). Columns: identifiers, the covariates given
to the language models, and the outcome (death and follow-up in years from the examination).

Harmonization across cycles:

- systolic blood pressure is the mean of the available auscultatory readings;
- serum creatinine is calibrated to the standardized method in 1999-2000 and 2005-2006, and the
  2017-2018 biochemistry profile (Roche Cobas 6000) is converted back to the Beckman DxC scale of
  2008-2016 by the backward equations of the BIOPRO_J documentation (albumin, creatinine and
  alkaline phosphatase);
- alcohol is drinks per drinking day in the past year, 0 for those who did not drink in the past
  year; medication questions not asked after a negative screening question count as "no";
- refused and don't-know answers are missing.

Also prints the number of participants aged 40-79 with all five risk factors in 2019-March 2020
and August 2021-August 2023, who have no linked outcomes yet.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from download import LATER, MODULES, RAW, lmf_name

OUTPUT = RAW.parent / "cohort.csv"
RISK_FACTORS = ("sbp", "tc", "hdl", "hba1c", "bmi")

# name -> raw variable (alternatives in order); each is read from the first module that has it,
# DEMO first and the others in alphabetical order
VARIABLES = {
    "RIDSTATR": ("RIDSTATR",), "age": ("RIDAGEYR",), "sex": ("RIAGENDR",), "race": ("RIDRETH1",),
    "educ": ("DMDEDUC2",), "pir": ("INDFMPIR",), "marital": ("DMDMARTL",),
    "bmi": ("BMXBMI",), "sbp1": ("BPXSY1",), "sbp2": ("BPXSY2",), "sbp3": ("BPXSY3",),
    "osbp1": ("BPXOSY1",), "osbp2": ("BPXOSY2",), "osbp3": ("BPXOSY3",),
    "tc": ("LBXTC",), "hdl": ("LBDHDL", "LBXHDD", "LBDHDD"), "hba1c": ("LBXGH",),
    "creatinine": ("LBXSCR", "LBDSCR"), "albumin": ("LBXSAL",), "wbc": ("LBXWBCSI",),
    "glucose": ("LBXSGL",), "lymphocyte_pct": ("LBXLYPCT",), "mcv": ("LBXMCVSI",),
    "alp": ("LBXSAPSI", "LBDSAPSI"),
    "SMQ020": ("SMQ020",), "SMQ040": ("SMQ040",), "ALQ130": ("ALQ130",), "ALQ110": ("ALQ110",),
    "ALQ120Q": ("ALQ120Q",), "ALQ111": ("ALQ111",), "ALQ121": ("ALQ121",),
    "BPQ050A": ("BPQ050A",), "BPQ100D": ("BPQ100D",), "DIQ010": ("DIQ010",), "DIQ050": ("DIQ050",),
    "DIQ070": ("DIQ070", "DID070"), "MCQ160B": ("MCQ160B",), "MCQ160C": ("MCQ160C",),
    "MCQ160E": ("MCQ160E",), "MCQ160F": ("MCQ160F",), "MCQ220": ("MCQ220",), "HUQ010": ("HUQ010",),
}
HISTORY = {"MCQ160B": "hist_chf", "MCQ160C": "hist_chd", "MCQ160E": "hist_mi", "MCQ160F": "hist_stroke",
           "MCQ220": "hist_cancer"}
# (slope, intercept) to the standardized creatinine (LAB18, BIOPRO_D) and from Cobas 6000 to DxC (BIOPRO_J)
CREATININE = {"1999-2000": (1.013, 0.147), "2005-2006": (0.978, -0.016), "2017-2018": (1.051, -0.06945)}
ALBUMIN_COBAS = (1.044, 0.01128)
ALP_COBAS_LOG10 = (1.001, -0.04294)
LMF_COLUMNS = {"SEQN": (1, 6), "eligstat": (15, 15), "mortstat": (16, 16), "permth_exm": (46, 48)}


def read_modules(directory: Path, modules: tuple[str, ...]) -> pd.DataFrame:
    """The raw variables of one cycle, merged on SEQN starting from DEMO."""

    demo = next(m for m in modules if m.removeprefix("P_").startswith("DEMO"))
    frame, taken = None, set()
    for module in (demo, *sorted(m for m in modules if m != demo)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = pd.read_sas(directory / f"{module}.xpt", format="xport")
        data["SEQN"] = data["SEQN"].astype(int)
        keep = {}
        for name, options in VARIABLES.items():
            found = next((o for o in options if o in data.columns), None)
            if name not in taken and found is not None:
                keep[found] = name
                taken.add(name)
        part = data[["SEQN", *keep]].rename(columns=keep)
        frame = part if frame is None else frame.merge(part, on="SEQN", how="left", validate="one_to_one")
    for name in VARIABLES:
        if name not in frame:
            frame[name] = np.nan
    return frame


def read_lmf(path: Path) -> pd.DataFrame:
    lmf = pd.read_fwf(path, colspecs=[(a - 1, b) for a, b in LMF_COLUMNS.values()],
                      names=list(LMF_COLUMNS), na_values=["."])
    lmf["SEQN"] = lmf["SEQN"].astype(int)
    return lmf


def _missing(series: pd.Series, codes) -> pd.Series:
    return series.where(~series.isin(codes))


def derive(raw: pd.DataFrame, cycle: str) -> pd.DataFrame:
    out = raw[["SEQN", "age"]].copy()
    out.insert(0, "cycle", cycle)
    out["female"] = (raw["sex"] == 2).astype(float)
    out["race"] = raw["race"]
    out["educ"] = _missing(raw["educ"], (7, 9))
    out["pir"] = raw["pir"]
    out["marital"] = _missing(raw["marital"], (77, 99))
    out["bmi"] = raw["bmi"]
    readings = raw[["sbp1", "sbp2", "sbp3"]]
    out["sbp"] = readings.where(readings > 0).mean(axis=1)
    out["tc"], out["hdl"], out["hba1c"] = raw["tc"], raw["hdl"], raw["hba1c"]
    slope, intercept = CREATININE.get(cycle, (1.0, 0.0))
    out["creatinine"] = slope * raw["creatinine"] + intercept
    alp = raw["alp"].where(raw["alp"] > 0)
    if cycle == "2017-2018":
        out["albumin"] = ALBUMIN_COBAS[0] * raw["albumin"] + ALBUMIN_COBAS[1]
        out["alp"] = 10.0 ** (ALP_COBAS_LOG10[0] * np.log10(alp) + ALP_COBAS_LOG10[1])
    else:
        out["albumin"], out["alp"] = raw["albumin"], alp
    for name in ("wbc", "glucose", "lymphocyte_pct", "mcv"):
        out[name] = raw[name]
    smq020, smq040 = _missing(raw["SMQ020"], (7, 9)), _missing(raw["SMQ040"], (7, 9))
    out["smoking"] = np.select(
        [smq020 == 2, (smq020 == 1) & (smq040 == 3), (smq020 == 1) & smq040.isin((1, 2))],
        ["never", "former", "current"], default=None)
    # ALQ130 is asked of past-year drinkers only; the screening questions identify the others
    # (pandas reads a SAS zero as about 5e-79, hence the rounding)
    non_drinker = ((raw["ALQ110"] == 2) | (raw["ALQ120Q"].round(6) == 0)
                   | (raw["ALQ111"] == 2) | (raw["ALQ121"].round(6) == 0))
    out["alcohol_drinks_per_day"] = _missing(raw["ALQ130"], (777, 999)).mask(non_drinker, 0.0)
    out["bp_medication"] = (raw["BPQ050A"] == 1).astype(float)
    out["cholesterol_medication"] = (raw["BPQ100D"] == 1).astype(float)
    out["insulin"] = (raw["DIQ050"] == 1).astype(float)
    out["diabetes_pills"] = (raw["DIQ070"] == 1).astype(float)
    diq010 = _missing(raw["DIQ010"], (7, 9))
    out["diabetes"] = np.select([diq010 == 1, diq010 == 3, diq010 == 2], ["yes", "borderline", "no"],
                                default=None)
    for code, name in HISTORY.items():
        value = _missing(raw[code], (7, 9))
        out[name] = np.where(value == 1, 1.0, np.where(value == 2, 0.0, np.nan))
    out["self_rated_health"] = _missing(raw["HUQ010"], (7, 9))
    return out


def build(raw_dir: Path = RAW) -> pd.DataFrame:
    parts = []
    for cycle, (_, modules) in MODULES.items():
        raw = read_modules(raw_dir / cycle, modules)
        raw = raw.merge(read_lmf(raw_dir / "mortality" / lmf_name(cycle)), on="SEQN", how="left")
        keep = ((raw["RIDSTATR"] == 2) & raw["age"].between(40, 79) & (raw["eligstat"] == 1)
                & raw["permth_exm"].notna())
        raw = raw[keep]
        cohort = derive(raw, cycle)
        cohort["death"] = raw["mortstat"].astype(int).to_numpy()
        cohort["followup_years"] = (raw["permth_exm"] / 12.0).to_numpy()
        parts.append(cohort.dropna(subset=list(RISK_FACTORS)))
    return pd.concat(parts, ignore_index=True)


def count_later(raw_dir: Path = RAW) -> dict[str, int]:
    """Participants aged 40-79 with all five risk factors, examined after the linked cycles."""

    counts = {}
    first_new = int(read_modules(raw_dir / "2017-2018", ("DEMO_J",))["SEQN"].max()) + 1
    for cycle, (_, modules) in LATER.items():
        raw = read_modules(raw_dir / cycle, modules)
        readings = raw[["osbp1", "osbp2", "osbp3"]]
        sbp = readings.where(readings > 0).mean(axis=1)
        complete = raw[["bmi", "tc", "hdl", "hba1c"]].notna().all(axis=1) & sbp.notna()
        # the pre-pandemic file also holds the 2017-2018 participants
        keep = (raw["RIDSTATR"] == 2) & raw["age"].between(40, 79) & complete & (raw["SEQN"] >= first_new)
        counts[cycle] = int(keep.sum())
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    cohort = build(args.raw_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(args.output, index=False)
    deaths = int(((cohort.death == 1) & (cohort.followup_years <= 10)).sum())
    print(f"wrote {args.output}: {len(cohort)} participants, {deaths} deaths within 10 years")
    later = count_later(args.raw_dir)
    print("without linked outcomes:", ", ".join(f"{c} {k}" for c, k in later.items()),
          f"(total {sum(later.values())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
