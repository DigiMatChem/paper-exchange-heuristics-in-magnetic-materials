"""
Cross-reference the same-ion connected TM-octahedra subset of MAGNDATA 
against the Robredo et al. band-gap values.
"""
import json

import pandas as pd
from pymatgen.core import Element


EDGE_INFO_PATH = "data/dfs_of_magnetic_edge_information.json"
ROBREDO_CSV = "data/robredo_S4_gaps_by_material.csv"


def summarise_overlap(id_set, label):
    """Print overlap + metallicity breakdown for a set of MAGNDATA ids."""
    n = len(id_set)
    covered = id_set & robredo_ids
    not_covered = id_set - robredo_ids
    n_metallic = len(id_set & metallic_ids)
    n_gapped = len(id_set & gapped_ids)
    n_undet = len(id_set & undetermined_ids)

    print("")
    print("-" * 60)
    print(f"{label}")
    print("-" * 60)
    print(f"  covered by Robredo:            {len(covered)}")
    print(f"  NOT covered by Robredo:        {len(not_covered)}")
    print(f"  estimated metallic (bestU):    {n_metallic}")
    print(f"  estimated gapped (bestU):      {n_gapped}")
    print(f"  undetermined at best-fit U:    {n_undet}")
    if len(covered):
        frac = n_metallic / len(covered)
        print(f"  metallic fraction of covered:  {frac:.3f}")
    return {
        "n": n, "covered": len(covered), "not_covered": len(not_covered),
        "metallic": n_metallic, "gapped": n_gapped, "undetermined": n_undet,
    }

# Load and process band gaps by Robredo et al.
robredo = pd.read_csv(ROBREDO_CSV, dtype={"bcsid": str})

# metallic := has_gap_bestU == False (best-fit-U estimate).
# has_gap_bestU is stored as True/False/NaN.
metallic_ids = set(
    robredo.loc[robredo["has_gap_bestU"] == False, "bcsid"]
)
gapped_ids = set(
    robredo.loc[robredo["has_gap_bestU"] == True, "bcsid"]
)
undetermined_ids = set(
    robredo.loc[robredo["has_gap_bestU"].isna(), "bcsid"]
)
robredo_ids = set(robredo["bcsid"])

print(f"Robredo table: {len(robredo_ids)} materials "
      f"({len(metallic_ids)} metallic, {len(gapped_ids)} gapped, "
      f"{len(undetermined_ids)} undetermined at best-fit U).")

# Load magnetic edge df and determine structures with connected TM octahedra of same ion
with open(EDGE_INFO_PATH) as f:
    dict_all_stats = json.load(f)
all_stats = {key: pd.DataFrame.from_dict(d) for key, d in dict_all_stats.items()}

for ang_df in all_stats.values():
    ang_df["site_is_tm"] = ang_df["site_element"].apply(lambda el: Element(el).is_transition_metal)
    ang_df["site_to_is_tm"] = ang_df["site_to_element"].apply(lambda el: Element(el).is_transition_metal)
    ang_df["site_ion"] = ang_df.apply(lambda r: r["site_element"] + str(r["site_oxidation"]), axis=1)
    ang_df["site_to_ion"] = ang_df.apply(lambda r: r["site_to_element"] + str(r["site_to_oxidation"]), axis=1)
    ang_df["ligand_el_set"] = ang_df["ligand_elements"].apply(lambda ls: set(ls))

same_ion_octahedra_ids = set()
for md_id, ang_df in all_stats.items():
    subdf = ang_df.loc[
        (ang_df["site_ce"] == "O:6")
        & (ang_df["site_to_ce"] == "O:6")
        & (ang_df["site_is_tm"])
        & (ang_df["site_to_is_tm"])
    ]
    subdf = subdf.loc[
        (subdf["site_element"] == subdf["site_to_element"])
        & (subdf["site_oxidation"] == subdf["site_to_oxidation"])
    ]

    if not subdf.empty:
        same_ion_octahedra_ids.add(md_id)

summarise_overlap(same_ion_octahedra_ids, "Same-ion TM-octahedra motif")
