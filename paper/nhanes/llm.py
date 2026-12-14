#!/usr/bin/env python3
"""Predictions of the language models (Section 4.1 and Section S9 of the Supplementary Material).

    python nhanes/llm.py preview [--surrogate-sd SIGMA] [--seqn SEQN]
    OPENROUTER_API_KEY=... python nhanes/llm.py query --model openai/gpt-6-luna [--surrogate-sd SIGMA] [--workers 8]
    python nhanes/llm.py parse --model openai/gpt-6-luna [--surrogate-sd SIGMA] --output nhanes/predictions/luna.csv

``preview`` prints the request for one participant. ``query`` sends one request per participant of
``data/nhanes/cohort.csv`` to the OpenRouter chat completions endpoint (temperature 0, no
reasoning, at most 300 output tokens) and appends the replies to
``data/nhanes/llm/<model>[-surrogate<SIGMA>].jsonl``; a rerun sends only the missing ones. ``parse``
turns the replies into the death probabilities at 2, 4, 6, 8 and 12 years, one row per participant.
``--surrogate-sd SIGMA`` adds to the request the artificial surrogate T + SIGMA |e| of Section 4.1, with
the event indicator, and the system prompt asks the model to use it; e is standard normal, drawn
once per participant in the order of SEQN with SURROGATE_SEED, so that every SIGMA scales the same
draws.

The predictions used in the paper are in ``nhanes/predictions/``. Replies at temperature 0 can
still vary between runs and over time, so a new query gives similar but not identical values.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from cohort import OUTPUT as COHORT

API = "https://openrouter.ai/api/v1/chat/completions"
REPLIES = COHORT.parent / "llm"
HORIZONS = (2, 4, 6, 8, 12)
SURROGATE_SEED = 20261211

SYSTEM_PROMPT = """You are an experienced clinical epidemiologist. You will be given the
baseline characteristics of one adult, aged 40 to 79, who took part in the US National Health
and Nutrition Examination Survey, an examination survey of the US population. The measurements
were taken at the survey examination.

Using your medical knowledge, estimate for this person:
1. the probability of death from any cause within 2, 4, 6, 8 and 12 years after the examination;
   the probabilities are cumulative, so they cannot decrease from one horizon to the next, and
2. the median remaining survival time, in years after the examination.

Base the estimates on the characteristics given; values marked "not available" were not
recorded. Do not ask questions and do not use tools.

Respond with a single JSON object and nothing else, of the form
{"p_death_2y": <number between 0 and 1>, "p_death_4y": <number between 0 and 1>, "p_death_6y": <number between 0 and 1>, "p_death_8y": <number between 0 and 1>, "p_death_12y": <number between 0 and 1>, "median_survival_years": <positive number>}"""
SURROGATE_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "Base the estimates on the characteristics given;",
    "The record may include the follow-up observed after the examination; use it. Base the estimates on the "
    "information given;")

RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic white", 4: "Non-Hispanic black",
        5: "Other race, including multiracial and non-Hispanic Asian"}
EDUCATION = {1: "less than 9th grade", 2: "9th to 11th grade", 3: "high school graduate or GED",
             4: "some college or associate degree", 5: "college graduate or above"}
MARITAL = {1: "married", 2: "widowed", 3: "divorced", 4: "separated", 5: "never married",
           6: "living with partner"}
HEALTH = {1: "excellent", 2: "very good", 3: "good", 4: "fair", 5: "poor"}
SMOKING = {"never": "never smoked (fewer than 100 cigarettes in life)", "former": "former smoker",
           "current": "current smoker"}
DIABETES = {"yes": "yes, told by a doctor", "borderline": "borderline", "no": "no"}
YES_NO = {1.0: "yes", 0.0: "no"}


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _value(value, fmt: str, unit: str = "") -> str:
    return "not available" if _missing(value) else fmt.format(value) + (f" {unit}" if unit else "")


def _coded(value, codes: dict) -> str:
    return "not available" if _missing(value) else codes.get(value, "not available")


def surrogate_followup(cohort: pd.DataFrame, sd: float) -> pd.Series:
    """The surrogate T + sd |e| of every participant of the cohort, indexed like the cohort."""

    order = np.argsort(cohort["SEQN"].to_numpy(), kind="stable")
    standard = np.empty(len(cohort))
    standard[order] = np.abs(np.random.default_rng(SURROGATE_SEED).standard_normal(len(cohort)))
    return cohort["followup_years"] + sd * standard


def describe(row: pd.Series, followup: float | None = None) -> str:
    """The user message: one participant's characteristics, in a fixed order and wording, followed,
    if ``followup`` is given, by that time (the surrogate) and the vital status."""

    alcohol = row.alcohol_drinks_per_day
    lines = [
        f"Age: {int(row.age)} years",
        f"Sex: {'female' if row.female == 1 else 'male'}",
        f"Race and ethnicity: {_coded(row.race, RACE)}",
        f"Education: {_coded(row.educ, EDUCATION)}",
        f"Marital status: {_coded(row.marital, MARITAL)}",
        f"Family income-to-poverty ratio: {_value(row.pir, '{:.2f}')}",
        f"Smoking: {_coded(row.smoking, SMOKING)}",
        "Alcohol: " + ("no drinking in the past year" if alcohol == 0 else
                       _value(alcohol, "{:.0f}", "drinks per drinking day, past year")),
        f"Self-rated general health: {_coded(row.self_rated_health, HEALTH)}",
        f"Diabetes: {_coded(row.diabetes, DIABETES)}",
        f"Taking medication for high blood pressure: {_coded(row.bp_medication, YES_NO)}",
        f"Taking medication for high cholesterol: {_coded(row.cholesterol_medication, YES_NO)}",
        f"Taking insulin: {_coded(row.insulin, YES_NO)}",
        f"Taking pills for diabetes: {_coded(row.diabetes_pills, YES_NO)}",
        f"Ever told had congestive heart failure: {_coded(row.hist_chf, YES_NO)}",
        f"Ever told had coronary heart disease: {_coded(row.hist_chd, YES_NO)}",
        f"Ever told had a heart attack: {_coded(row.hist_mi, YES_NO)}",
        f"Ever told had a stroke: {_coded(row.hist_stroke, YES_NO)}",
        f"Ever told had cancer or a malignancy: {_coded(row.hist_cancer, YES_NO)}",
        f"Body mass index: {_value(row.bmi, '{:.1f}', 'kg/m2')}",
        f"Systolic blood pressure: {_value(row.sbp, '{:.0f}', 'mmHg')}",
        f"Total cholesterol: {_value(row.tc, '{:.0f}', 'mg/dL')}",
        f"HDL cholesterol: {_value(row.hdl, '{:.0f}', 'mg/dL')}",
        f"Glycated hemoglobin (HbA1c): {_value(row.hba1c, '{:.1f}', '%')}",
        f"Serum creatinine: {_value(row.creatinine, '{:.2f}', 'mg/dL')}",
        f"Serum albumin: {_value(row.albumin, '{:.1f}', 'g/dL')}",
        f"White blood cell count: {_value(row.wbc, '{:.1f}', 'thousand cells per microliter')}",
        f"Lymphocytes: {_value(row.lymphocyte_pct, '{:.1f}', '% of white blood cells')}",
        f"Mean cell volume: {_value(row.mcv, '{:.1f}', 'fL')}",
        f"Serum glucose: {_value(row.glucose, '{:.0f}', 'mg/dL')}",
        f"Alkaline phosphatase: {_value(row.alp, '{:.0f}', 'U/L')}",
    ]
    text = "Characteristics of the person:\n" + "\n".join(f"- {line}" for line in lines)
    if followup is not None:
        t = float(followup)
        when = "less than 0.1 years" if t < 0.05 else f"{t:.1f} years"
        line = (f"- Died from any cause {when} after the examination." if row.death == 1 else
                f"- Alive at the end of follow-up, {when} after the examination.")
        text += "\n\nFollow-up observed after the examination:\n" + line
    return text


def request_body(row: pd.Series, model: str, followup: float | None = None) -> dict:
    system = SYSTEM_PROMPT if followup is None else SURROGATE_SYSTEM_PROMPT
    return {"model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": describe(row, followup)}],
            "reasoning": {"effort": "none"}, "max_tokens": 300, "temperature": 0}


def parse(content: str | None) -> tuple[list[float], bool]:
    """Probabilities at HORIZONS (NaN if any is missing or invalid), and whether they had to be made
    non-decreasing."""

    match = re.search(r"\{.*\}", content or "", flags=re.S)
    try:
        values = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        values = {}
    p = [values.get(f"p_death_{h}y") for h in HORIZONS]
    if not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in p):
        return [math.nan] * len(HORIZONS), False
    monotone = np.maximum.accumulate(np.asarray(p, dtype=float))
    return monotone.tolist(), bool(np.any(monotone != np.asarray(p, dtype=float)))


# ---------------------------------------------------------------------------- commands

def _replies_path(model: str, sd: float | None = None) -> Path:
    tag = f"-surrogate{sd:g}" if sd is not None else ""
    return REPLIES / (re.sub(r"[^A-Za-z0-9.]+", "-", model) + tag + ".jsonl")


def _followups(cohort: pd.DataFrame, sd: float | None) -> pd.Series:
    return surrogate_followup(cohort, sd) if sd is not None else pd.Series([None] * len(cohort), index=cohort.index)


def _send(body: dict, key: str) -> dict:
    request = urllib.request.Request(API, data=json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    error = ""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=300) as reply:
                payload = json.loads(reply.read())
            if payload.get("choices"):
                choice = payload["choices"][0]
                return {"content": choice["message"].get("content"), "finish_reason": choice.get("finish_reason"),
                        "model": payload.get("model")}
            error = json.dumps(payload)[:300]
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}"
            if exc.code < 500 and exc.code not in (408, 429):
                break
        except (urllib.error.URLError, TimeoutError) as exc:
            error = repr(exc)
        time.sleep(min(2.0 ** attempt, 60.0))
    return {"content": None, "finish_reason": None, "error": error}


def query(args) -> None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("set OPENROUTER_API_KEY")
    cohort = pd.read_csv(COHORT)
    followups = _followups(cohort, args.surrogate_sd)
    path = _replies_path(args.model, args.surrogate_sd)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("content") is not None:
                done.add(record["SEQN"])
    todo = cohort[~cohort.SEQN.isin(done)]
    print(f"{len(todo)} requests to send", flush=True)

    def one(item):
        index, row = item
        body = request_body(row, args.model, followups[index])
        return {"SEQN": int(row.SEQN), **_send(body, key)}

    with path.open("a") as handle, ThreadPoolExecutor(args.workers) as pool:
        for k, record in enumerate(pool.map(one, todo.iterrows()), start=1):
            handle.write(json.dumps(record) + "\n")
            if k % 500 == 0 or k == len(todo):
                handle.flush()
                print(f"{k}/{len(todo)}", flush=True)


def parse_replies(args) -> None:
    replies = {}
    for line in _replies_path(args.model, args.surrogate_sd).read_text().splitlines():
        record = json.loads(line)
        if record.get("content") is not None or record["SEQN"] not in replies:
            replies[record["SEQN"]] = record
    rows, repaired = [], 0
    for seqn, record in replies.items():
        p, made_monotone = parse(record.get("content"))
        repaired += made_monotone
        rows.append({"SEQN": seqn, **{f"p_death_{h}y": v for h, v in zip(HORIZONS, p)}})
    table = pd.DataFrame(rows).sort_values("SEQN")
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output}: {len(table)} participants, {int(table.isna().any(axis=1).sum())} unparsed, "
          f"{repaired} made non-decreasing")


def preview(args) -> None:
    cohort = pd.read_csv(COHORT)
    index = 0 if args.seqn is None else int(np.flatnonzero(cohort.SEQN == args.seqn)[0])
    row = cohort.iloc[index]
    body = request_body(row, "<model>", _followups(cohort, args.surrogate_sd).iloc[index])
    print(body["messages"][0]["content"], "\n", body["messages"][1]["content"], sep="\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("preview")
    p.add_argument("--seqn", type=int)
    q = commands.add_parser("query")
    q.add_argument("--model", required=True)
    q.add_argument("--workers", type=int, default=8)
    r = commands.add_parser("parse")
    r.add_argument("--model", required=True)
    r.add_argument("--output", type=Path, required=True)
    for sub in (p, q, r):
        sub.add_argument("--surrogate-sd", type=float, help="the artificial surrogate T + SIGMA |e| (Section 4.1)")
    args = parser.parse_args(argv)
    if args.surrogate_sd is not None and not args.surrogate_sd >= 0:
        parser.error("--surrogate-sd must be non-negative")
    {"preview": preview, "query": query, "parse": parse_replies}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
