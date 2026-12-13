"""Rebuild the two CSV datasets from the source PDFs.

    python prepare_data.py <raw_psa.pdf> <structured_mapping.pdf>

raw_births_cleaned.csv : parsed from the PSA table (wide, 'as published'),
                         including the national total and Foreign Country rows.
ml_dataset.csv         : parsed from the structured 'Mapping Birth Patterns' PDF,
                         regions only (national total / foreign / empty rows removed).
"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber

BASE = Path(__file__).parent
YEARS = [2020, 2021, 2022, 2023, 2024]
REGIONS = {
    1: "PHILIPPINES (national total)", 2: "National Capital Region (NCR)",
    3: "Cordillera Administrative Region (CAR)", 4: "Region I (Ilocos Region)",
    5: "Region II (Cagayan Valley)", 6: "Region III (Central Luzon)",
    7: "Region IV-A (CALABARZON)", 8: "MIMAROPA Region", 9: "Region V (Bicol Region)",
    10: "Region VI (Western Visayas)", 11: "Negros Island Region (NIR)",
    12: "Region VII (Central Visayas)", 13: "Region VIII (Eastern Visayas)",
    14: "Region IX (Zamboanga Peninsula)", 15: "Region X (Northern Mindanao)",
    16: "Region XI (Davao Region)", 17: "Region XII (SOCCSKSARGEN)",
    18: "Region XIII (Caraga)", 19: "Bangsamoro Autonomous Region in Muslim Mindanao (BARMM)",
    20: "Foreign Country",
}
COLS = ["Total Both Sexes", "Total Male", "Total Female",
        "Marital Both Sexes", "Marital Male", "Marital Female",
        "Non-marital Both Sexes", "Non-marital Male", "Non-marital Female"]


def _num(token):
    token = token.replace(",", "")
    return np.nan if token.strip(".") == "" else int(token)


def _valid(v):
    """Accounting identities that every published row must satisfy."""
    T, M, F, MB, MM, MF, NB, NM = v[:8]
    return T == M + F and MB == MM + MF and T == MB + NB and NB >= NM


def _fix_page1_row(line):
    """Page 1 of the PSA PDF has header text overprinted on the first columns,
    so some digits are scrambled into the region name. Recover them by
    enumerating digit splits and keeping the one that satisfies the identities."""
    tokens = line.split()
    last_text = max((i for i, t in enumerate(tokens) if re.search(r"[A-Za-z]", t)), default=-1)
    digits = "".join(re.sub(r"\D", "", t) for t in tokens[: last_text + 1])
    clean = [t for t in tokens[last_text + 1:]]
    clean = [t for t in clean if re.fullmatch(r"[\d,]+|\.\.", t)]
    nums = [_num(t) for t in clean]
    hidden = 8 - len(nums)
    if hidden <= 0:
        return nums[:8]
    if all(np.isnan(nums)) or not digits:
        return [np.nan] * 8
    for cuts in itertools.combinations(range(1, len(digits)), hidden - 1):
        parts = [digits[a:b] for a, b in zip((0, *cuts), (*cuts, len(digits)))]
        if any(p.startswith("0") for p in parts):
            continue
        cand = [int(p) for p in parts] + nums
        if _valid(cand):
            return cand
    raise ValueError(f"Could not recover digits for row: {line!r}")


def parse_raw(pdf_path):
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            pages.append([ln.strip() for ln in (page.extract_text() or "").split("\n")])
    n = len(REGIONS)
    first = [ln for ln in pages[0] if re.match(r"^(PHILIPPINES|\.\.)", ln)][:n]
    p1 = [_fix_page1_row(ln) for ln in first]
    body = []
    for lines in pages[1:]:
        rows = [ln for ln in lines if re.fullmatch(r"[\d,\.\s]+", ln) and re.search(r"[\d\.]", ln)]
        body.append([[_num(t) for t in r.split()] for r in rows[:n]])
    records = []
    for i, rid in enumerate(REGIONS):
        stream = list(p1[i]) + [v for page in body for v in page[i]]
        # Page 1 holds 8 values (2020), later pages carry 1 trailing + 8 leading values.
        for k, year in enumerate(YEARS):
            vals = stream[k * 9: k * 9 + 9]
            records.append({"Region_ID": rid, "Region": REGIONS[rid], "Year": year,
                            **dict(zip(COLS, vals))})
    return pd.DataFrame(records)


def parse_structured(pdf_path):
    A, B, C = [], [], []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            for line in (page.extract_text() or "").split("\n"):
                t = line.split()
                if not t:
                    continue
                if i < 3 and re.fullmatch(r"\d{1,2}", t[0]) and len(t) >= 2 and re.fullmatch(r"20\d\d", t[1]):
                    A.append((int(t[0]), int(t[1]), [_num(x) for x in t[2:]]))
                elif all(re.fullmatch(r"[\d,]+", x) for x in t):
                    (B if 3 <= i < 6 else C if i >= 6 else []).append([_num(x) for x in t])
    A = [a for a in A if len(a[2]) == 3]          # drop blank rows (Negros Island 2020-2023)
    if not (len(A) == len(B) == len(C)):
        raise ValueError(f"Row count mismatch: {len(A)}, {len(B)}, {len(C)}")
    rows = [{"Region_ID": rid, "Region": REGIONS[rid], "Year": yr, **dict(zip(COLS, a + b + c))}
            for (rid, yr, a), b, c in zip(A, B, C)]
    return pd.DataFrame(rows)


def check_identities(df, label):
    d = df.dropna()
    bad = d[(d["Total Both Sexes"] != d["Total Male"] + d["Total Female"]) |
            (d["Total Both Sexes"] != d["Marital Both Sexes"] + d["Non-marital Both Sexes"]) |
            (d["Non-marital Both Sexes"] != d["Non-marital Male"] + d["Non-marital Female"]) |
            (d["Marital Both Sexes"] != d["Marital Male"] + d["Marital Female"])]
    print(f"{label}: {len(d)} complete rows, {len(bad)} failing sum checks")
    return bad


def main(raw_pdf, structured_pdf):
    raw = parse_raw(raw_pdf)
    struct = parse_structured(structured_pdf)
    check_identities(raw, "raw")
    check_identities(struct, "structured")
    merged = raw.dropna().merge(struct, on=["Region_ID", "Year"], suffixes=("", "_s"))
    mismatch = sum((merged[c] != merged[c + "_s"]).sum() for c in COLS)
    print(f"cross-check raw vs structured: {len(merged)} rows compared, {mismatch} differing cells")
    raw[COLS] = raw[COLS].astype("Int64")      # keep whole numbers (blank for unpublished cells)
    raw.to_csv(BASE / "raw_births_cleaned.csv", index=False)
    ml = struct[~struct["Region_ID"].isin([1, 20])].reset_index(drop=True)
    ml.to_csv(BASE / "ml_dataset.csv", index=False)
    print(f"wrote raw_births_cleaned.csv ({len(raw)} rows) and ml_dataset.csv ({len(ml)} rows)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
