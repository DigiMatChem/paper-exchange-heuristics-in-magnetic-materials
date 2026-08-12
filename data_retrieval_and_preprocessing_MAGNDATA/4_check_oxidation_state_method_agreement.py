"""Robustness check of oxidation-state determination for the MAGNDATA dataset.
Also used later in statistical analysis for excluding compounds with
ambiguous oxidation states or mixed-valence compounds.

For every chosen structure, oxidation states are determined by two complementary
methods and their agreement is recorded:

  1. BVAnalyzer().get_valences(structure)  -> integer valences per site.
     Raises for some structures; in that case no comparison is possible.
  2. structure.add_oxidation_state_by_guess() -> guess from composition
     (max_sites=-1, i.e. reduced composition, above threshold_reduced_composition).

Agreement:
  - None if only one (or neither) method yields oxidation states.
  - Otherwise element-wise exact comparison of the two lists (2.0 == 2, 2.67 != 3).
"""
import json
import warnings

import pandas as pd
from monty.json import MontyDecoder, MontyEncoder
from pymatgen.analysis.bond_valence import BVAnalyzer


threshold_reduced_composition = 200


with open("data/df_grouped_and_chosen_commensurate_MAGNDATA.json") as f:
    df = json.load(f, cls=MontyDecoder)

has_origin_col = "oxidation_states_origin" in df.columns
if not has_origin_col:
    print('Note: no "oxidation_states_origin" column present in this df; '
          "skipping the origin-consistency check.")


def oxi_states_agree(bva_states, guess_states):
    """Element-wise exact agreement of two per-site oxidation-state lists.

    Numeric equality, so 2.0 == 2 but 2.67 != 3. Different lengths -> False.
    """
    if len(bva_states) != len(guess_states):
        return False
    return all(a == b for a, b in zip(bva_states, guess_states))


rows = []

for row_id, row in df.iterrows():
    if not row["chosen_one"]:
        continue

    structure = json.loads(row["mag_structure"], cls=MontyDecoder)

    # --- Method 1: BVA ---
    oxid_states_bva = None
    bva_error = None
    try:
        bv = BVAnalyzer()
        oxid_states_bva = bv.get_valences(structure.copy())
    except Exception as e:
        bva_error = str(e)

    # --- Origin-consistency check (only if the column exists) ---
    if has_origin_col:
        origin = row["oxidation_states_origin"]
        expected_origin = "BVA" if oxid_states_bva is not None else "pymatgen_composition_guess"
        if origin != expected_origin:
            warnings.warn(
                f"[{row_id}] oxidation_states_origin mismatch: recorded "
                f"'{origin}', but BVA {'works' if oxid_states_bva is not None else 'fails'} "
                f"now (expected '{expected_origin}')."
            )

    # --- Method 2: pymatgen composition guess ---
    oxid_states_guess = None
    guess_error = None
    try:
        structure_guess = structure.copy()
        if len(structure_guess) > threshold_reduced_composition:
            structure_guess.add_oxidation_state_by_guess(max_sites=-1)
        else:
            structure_guess.add_oxidation_state_by_guess()
        oxid_states_guess = [site.specie.oxi_state for site in structure_guess.sites]
    except Exception as e:
        guess_error = str(e)

    # --- Agreement ---
    if oxid_states_bva is not None and oxid_states_guess is not None:
        agreement = oxi_states_agree(oxid_states_bva, oxid_states_guess)
    else:
        agreement = None

    out_row = {
        "mag_structure": row["mag_structure"],
        "coordination_features": row["coordination_features"],
        "oxid_states_bva": list(oxid_states_bva) if oxid_states_bva is not None else None,
        "oxid_states_guess": oxid_states_guess,
        "bva_error": bva_error,
        "guess_error": guess_error,
        "agreement": agreement,
    }
    if has_origin_col:
        out_row["oxidation_states_origin"] = row["oxidation_states_origin"]

    rows.append(pd.Series(out_row, name=row_id))

result_df = pd.DataFrame(rows)

with open("data/oxidation_state_robustness_MAGNDATA.json", "w") as f:
    json.dump(result_df, f, cls=MontyEncoder)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
n_total = len(result_df)
n_bva = result_df["oxid_states_bva"].notna().sum()
n_guess = result_df["oxid_states_guess"].notna().sum()
n_both = ((result_df["oxid_states_bva"].notna()) & (result_df["oxid_states_guess"].notna())).sum()
n_bva_only = ((result_df["oxid_states_bva"].notna()) & (result_df["oxid_states_guess"].isna())).sum()
n_guess_only = ((result_df["oxid_states_bva"].isna()) & (result_df["oxid_states_guess"].notna())).sum()
n_neither = ((result_df["oxid_states_bva"].isna()) & (result_df["oxid_states_guess"].isna())).sum()

comparable = result_df[result_df["agreement"].notna()]
n_agree = (comparable["agreement"] == True).sum()
n_disagree = (comparable["agreement"] == False).sum()

print("=" * 70)
print("Oxidation-state robustness summary (MAGNDATA)")
print("=" * 70)
print(f"Total chosen structures:            {n_total}")
print(f"BVA available:                      {n_bva}")
print(f"Composition guess available:        {n_guess}")
print(f"Both methods available:             {n_both}")
print(f"  of which agree:                   {n_agree}")
print(f"  of which disagree:                {n_disagree}")
print(f"Only BVA available:                 {n_bva_only}")
print(f"Only composition guess available:   {n_guess_only}")
print(f"Neither method available:           {n_neither}")
if n_both:
    print(f"Agreement rate (of comparable):     {n_agree / n_both:.3f}")
print("=" * 70)
