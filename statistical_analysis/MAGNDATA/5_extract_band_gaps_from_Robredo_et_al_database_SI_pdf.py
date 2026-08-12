"""
For estimation of how well insulator-assumption holds in our dataset, compare
to computational database of Robredo et al.

Parse Supplemental Text S4 of Robredo et al., Sci. Adv. 11, eadv8780 (2025)
("New magnetic topological materials from high-throughput search").
For running this scipt, please paste the SI in the data folder.

Text S4 tabulates, per MAGNDATA entry (BCSID) and per Hubbard U value, the
topological diagnosis and the electronic gaps in eV.

Three tables are covered:
  Table S5  compounds with only d electrons   -> U = 0, 1, 2, 3, 4
  Table S6  compounds with only f electrons   -> U = 0, 2, 4, 6
  Table S7  compounds with both d and f       -> U_d = 2 fixed, U_f = 0, 2, 4, 6

Output
------
1. The parsed table, one row per (BCSID, U): CSV.
2. A per-material wide table with added classification columns:

   gap_class      one of
                    "always_gap"  - indirect gap > 0 at every available U
                    "never_gap"   - indirect gap <= 0 at every available U
                    "changes"     - both occur across the U range
   has_gap_bestU  for "changes" materials, whether there is a gap at the
                  best-fit U (from Table S8, averaged best U per element,
                  matched on the magnetic elements in the formula).
                  For "always_gap" / "never_gap" this simply repeats their
                  (constant) value, since it does not change with U.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import pypdf

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
SI_PDF = "data/sciadv_adv8780_sm.pdf"
OUT_LONG = "data/robredo_S4_gaps_long.csv"
OUT_WIDE = "data/robredo_S4_gaps_by_material.csv"

# Text S4 starts here (page with the "TOPOLOGICAL CLASSIFICATION AND GAP"
# heading); Text S5 starts at the page holding Table S8.
S4_HEADING = "TOPOLOGICAL CLASSIFICATION AND GAP"
S5_HEADING = "PHYSICAL INTERPRETATION OF SYSTEMS WITH NON-TRIVIAL"

# Table S8: averaged best-fit U value per element (SI p. 86).
# Transcribed from the SI table "Averaged best U values for each element".
BEST_U_PER_ELEMENT = {
    "Mn": 1.04, "Co": 2.11, "Pr": 4.00, "Er": 4.83, "Ru": 2.06,
    "Fe": 1.41, "Os": 1.00, "Ce": 3.54, "Ni": 3.08, "Cr": 0.48,
    "U": 0.89, "Yb": 5.00, "Nd": 3.60, "Tb": 5.14, "Cu": 2.29,
    "Dy": 5.43, "V": 0.33, "Ho": 4.86, "Mo": 1.50, "Eu": 1.71,
}

# Topology labels that can appear in a U cell.
TOPO_LABELS = {
    "AI", "AF", "ES", "ESFD", "OAI", "NLC", "SEBR", "SISM",
    "AXI", "MTCI", "3DQAH", "LCEBR", "TI",
}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def get_s4_pages(reader):
    """Return the page indices spanning Supplemental Text S4."""
    start = end = None
    for i, page in enumerate(reader.pages):
        t = page.extract_text() or ""
        if start is None and S4_HEADING in t:
            start = i
        elif start is not None and S5_HEADING in t:
            end = i
            break
    if start is None:
        raise RuntimeError("Could not locate Text S4 heading in the PDF.")
    if end is None:
        end = len(reader.pages)
    return start, end


def u_values_from_header(header_line):
    """Extract the U values from a table header line, e.g. 'U=0 U=1 U=2 ...'."""
    return [float(u) for u in re.findall(r"U=\s*(\d+(?:\.\d+)?)", header_line)]


def parse_s4(pdf_path):
    """Parse Text S4 into a long dataframe: one row per (BCSID, U)."""
    reader = pypdf.PdfReader(pdf_path)
    start, end = get_s4_pages(reader)
    print(f"Text S4 spans PDF pages {start + 1}..{end} (1-indexed).")

    # Row header: "0.229 Ba2 Mn1 Si2 O7 MSG 113.267 (P-421m)"
    row_re = re.compile(r"^(\d+\.\d+)\s+(.+?)\s+MSG\s+([\d.]+)\s*(\(.*)?$")
    num_re = re.compile(r"^-?\d+(?:\.\d+)?$")

    records = []
    current_u_values = None
    current = None          # dict for the material row being filled
    pending = []            # tokens collected for the current material

    def flush(current, pending, u_values):
        """Turn collected tokens into per-U (topology, indirect, direct).

        Each U cell is an optional topology label followed by two numbers
        (indirect, direct), or a pair of "-" for a missing cell. Labels may also
        appear mid-stream in some label-less rows; the walker skips a label
        whenever it is the current token, then reads the next two numeric/dash
        tokens as the (indirect, direct) pair.
        """
        if current is None or not u_values:
            return
        cells = []
        i = 0
        while i < len(pending) and len(cells) < len(u_values):
            # Skip any label token at the current position.
            if pending[i] in TOPO_LABELS:
                label = pending[i]
                i += 1
            else:
                label = None
            if i + 1 < len(pending):
                a, b = pending[i], pending[i + 1]
                if a == "-" and b == "-":
                    cells.append((label, np.nan, np.nan))
                    i += 2
                    continue
                if (num_re.match(a) or a == "-") and (num_re.match(b) or b == "-"):
                    ai = float(a) if num_re.match(a) else np.nan
                    bi = float(b) if num_re.match(b) else np.nan
                    cells.append((label, ai, bi))
                    i += 2
                    continue
            i += 1

        for u, (label, indirect, direct) in zip(u_values, cells):
            records.append({
                "bcsid": current["bcsid"],
                "formula": current["formula"],
                "msg": current["msg"],
                "U_eV": u,
                "topology": label,
                "indirect_gap_eV": indirect,
                "direct_gap_eV": direct,
            })

    for pi in range(start, end):
        text = reader.pages[pi].extract_text() or ""
        for raw in text.split("\n"):
            line = raw.strip()
            if not line:
                continue

            if line.startswith("BCS ID") and "U=" in line:
                # New table header; may change the U grid (S5 vs S6/S7).
                flush(current, pending, current_u_values)
                current, pending = None, []
                current_u_values = u_values_from_header(line)
                continue

            m = row_re.match(line)
            if m:
                # Starting a new material: finish the previous one.
                flush(current, pending, current_u_values)
                pending = []
                current = {
                    "bcsid": m.group(1),
                    "formula": m.group(2).strip(),
                    "msg": m.group(3),
                }
                # Some rows (notably the label-less rare-earth f-electron rows)
                # place the first cell's numbers on the SAME line as the MSG
                # header, e.g. "... MSG 189.225 (P-62'm') -0.289". Capture any
                # value tokens trailing after the MSG number so they are not lost.
                tail = m.group(4) or ""
                # Drop the parenthesised space-group symbol, keep the rest.
                tail = re.sub(r"\([^)]*\)", " ", tail)
                for tok in tail.split():
                    if tok in TOPO_LABELS or tok == "-" or num_re.match(tok):
                        pending.append(tok)
                continue

            if current is not None:
                # Collect value tokens belonging to the current material.
                for tok in line.split():
                    if tok in TOPO_LABELS or tok == "-" or num_re.match(tok):
                        pending.append(tok)

    flush(current, pending, current_u_values)

    df = pd.DataFrame.from_records(records)
    return df


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def elements_in_formula(formula):
    """Element symbols in a formula like 'Ba2 Mn1 Si2 O7'."""
    return re.findall(r"([A-Z][a-z]?)\d*", formula)


def best_u_for_material(formula):
    """Averaged best-fit U (Table S8) for the magnetic element in the formula.

    If several tabulated elements are present, the maximum is used, since the
    U grids are shared and the more strongly correlated species sets the scale.
    Returns None if no element of the formula appears in Table S8.
    """
    us = [BEST_U_PER_ELEMENT[el] for el in elements_in_formula(formula)
          if el in BEST_U_PER_ELEMENT]
    return max(us) if us else None


def nearest_available_u(best_u, available_us):
    """The tabulated U closest to the best-fit U."""
    if best_u is None or not len(available_us):
        return None
    arr = np.asarray(sorted(available_us), dtype=float)
    return float(arr[np.argmin(np.abs(arr - best_u))])


def classify(df_long):
    """Build the per-material wide table with gap_class and has_gap_bestU."""
    rows = []
    for bcsid, grp in df_long.groupby("bcsid", sort=False):
        grp = grp.sort_values("U_eV")
        valid = grp.dropna(subset=["indirect_gap_eV"])

        formula = grp["formula"].iloc[0]
        msg = grp["msg"].iloc[0]

        if valid.empty:
            gap_class = "no_data"
            has_gap_bestU = np.nan
            best_u = best_u_for_material(formula)
            used_u = np.nan
        else:
            gapped = valid["indirect_gap_eV"] > 0
            if gapped.all():
                gap_class = "always_gap"
            elif (~gapped).all():
                gap_class = "never_gap"
            else:
                gap_class = "changes"

            best_u = best_u_for_material(formula)
            if gap_class == "always_gap":
                has_gap_bestU = True
                used_u = np.nan
            elif gap_class == "never_gap":
                has_gap_bestU = False
                used_u = np.nan
            else:
                used_u = nearest_available_u(best_u, valid["U_eV"].tolist())
                if used_u is None:
                    has_gap_bestU = np.nan
                else:
                    sel = valid.loc[valid["U_eV"] == used_u, "indirect_gap_eV"]
                    has_gap_bestU = bool(sel.iloc[0] > 0) if len(sel) else np.nan

        row = {
            "bcsid": bcsid,
            "formula": formula,
            "msg": msg,
            "gap_class": gap_class,
            "has_gap_bestU": has_gap_bestU,
            "best_U_from_S8_eV": best_u,
            "U_used_for_bestU_eV": used_u,
            "n_U_values": int(len(valid)),
        }
        # Keep the per-U values as columns too, for convenience.
        for _, r in grp.iterrows():
            u = r["U_eV"]
            row[f"topology_U{u:g}"] = r["topology"]
            row[f"indirect_gap_U{u:g}"] = r["indirect_gap_eV"]
            row[f"direct_gap_U{u:g}"] = r["direct_gap_eV"]
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else SI_PDF
    if not os.path.exists(pdf_path):
        raise SystemExit(f"SI PDF not found: {pdf_path}")

    df_long = parse_s4(pdf_path)
    df_long.to_csv(OUT_LONG, index=False)
    print(f"Wrote {OUT_LONG}: {len(df_long)} (material, U) rows, "
          f"{df_long['bcsid'].nunique()} unique BCSIDs.")

    df_wide = classify(df_long)
    df_wide.to_csv(OUT_WIDE, index=False)
    print(f"Wrote {OUT_WIDE}: {len(df_wide)} materials.")

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(df_wide["gap_class"].value_counts().to_string())
    print("")
    changing = df_wide[df_wide["gap_class"] == "changes"]
    if len(changing):
        n_gap = int((changing["has_gap_bestU"] == True).sum())
        n_nogap = int((changing["has_gap_bestU"] == False).sum())
        n_unknown = int(changing["has_gap_bestU"].isna().sum())
        print(f"Of the {len(changing)} 'changes' materials, at the best-fit U:")
        print(f"  gapped:            {n_gap}")
        print(f"  metallic:          {n_nogap}")
        print(f"  undetermined:      {n_unknown}")
    print("")
    n_bestu_missing = int(df_wide["best_U_from_S8_eV"].isna().sum())
    print(f"Materials with no Table S8 element match: {n_bestu_missing}")
    print("=" * 60)
