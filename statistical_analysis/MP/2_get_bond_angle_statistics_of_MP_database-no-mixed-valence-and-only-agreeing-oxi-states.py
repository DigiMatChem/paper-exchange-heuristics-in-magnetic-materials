"""Ablation of the same-ions bond-angle analysis for the MP
dataset, additionally requiring oxidation-state-method agreement.

A structure contributes only if ALL of the following hold:
  1. In the oxidation-state robustness df (oxidation_state_robustness_MP.json),
     BOTH methods (BVAnalyzer + pymatgen composition guess) succeeded and
     produced identical per-site oxidation states  -> agreement is True.
  2. Its edge df contains no element with more than one BVA oxidation state
     across magnetic-magnetic edges (already provided by point 1, serves
     mostly as sanity check).

Two datastrings are analyzed:
  - "..._no_mixed_valence_and_oxi_state_method_agreement": as above.
  - "..._no_oo_ions": additionally restricted to ions where orbital ordering
    can be more or less ruled out.

Settings (as in the base analysis): zero_magmom_threshold = 0.5, absolute
occurrences, ligand multiplicity excluded, TM octahedra (O:6) at both nodes,
same ion at both nodes.
"""
import os
import json
from monty.json import MontyDecoder
import pandas as pd
import plotly.graph_objects as go
from pymatgen.core import Element
from scipy.stats import kstest

from utils_kga.statistical_analysis.get_spin_and_bond_angle_statistics import (get_mp_magnetic_edge_information,
                                                                               get_bond_angle_occurrences)
from utils_kga.statistical_analysis.ks_test import compute_ks_weighted
from utils_kga.general import pretty_plot


ZERO_MAGMOM_THRESHOLD = 0.5
LIGAND_MULTIPLICITY_BOOL = False          # exclude ligand multiplicity
NORMALIZE_BOOL = False                    # absolute occurrences


DATASTRINGS = [
    "connected_TM_octahedra_same_ions_no_mixed_valence_and_oxi_state_method_agreement",
    "connected_TM_octahedra_same_ions_no_mixed_valence_and_oxi_state_method_agreement_no_oo_ions",
]

# element -> integer oxidation states with no assumed orbital ordering
no_oo_map = {"V": {2}, "Cr": {3}, "Mn": {4, 2}, "Fe": {3}}
no_oo_pairs = {(el, ox) for el, oxset in no_oo_map.items() for ox in oxset}

OUT_DIR = "data_and_plots/same_ions_no_mixed_valence_and_oxi_state_method_agreement"
os.makedirs(OUT_DIR, exist_ok=True)


with open("data_and_plots/df_stable_and_unique_MP_db.json") as f:
    df = json.load(f, cls=MontyDecoder)


# ---------------------------------------------------------------------------
# Load oxidation-state robustness results and build the set of qualifying ids:
# both methods present AND agreeing (agreement is True, not None/False).
# ---------------------------------------------------------------------------
with open("data_and_plots/oxidation_state_robustness_MP.json") as f:
    robustness_df = json.load(f, cls=MontyDecoder)

# agreement column holds True / False / None. `== True` selects agreeing rows
# only (None and False are excluded), and agreement is only ever True when both
# methods were available.
agreeing_ids = set(robustness_df.index[robustness_df["agreement"] == True])
print(f"{len(agreeing_ids)} / {len(robustness_df)} structures have both oxidation "
      f"methods present and in agreement.")


# ---------------------------------------------------------------------------
# Build per-structure edge dataframes (threshold 0.5), same as base script
# ---------------------------------------------------------------------------
all_stats_dict = {}
zero_magmom_failures = []
isolated_sites_count = []

for row_id, row in df.iterrows():
    structure = json.loads(row["structure"], cls=MontyDecoder)
    coordination_features = json.loads(row["coordination_features"], cls=MontyDecoder)
    try:
        edge_result = get_mp_magnetic_edge_information(structure=structure,
                                                       coordination_features=coordination_features,
                                                       magmoms=row["magmoms"]["vasp"],
                                                       zero_magmom_threshold=ZERO_MAGMOM_THRESHOLD)
    except AssertionError as e:
        zero_magmom_failures.append((str(e), row_id, row["task_id"]))
        continue

    if not edge_result.empty:  # empty in the case of isolated magnetic sites
        edge_result["ligand_el_set"] = edge_result["ligand_elements"].apply(lambda ls: set(ls))
        edge_result["site_is_tm"] = edge_result["site_element"].apply(lambda el: Element(el).is_transition_metal)
        edge_result["site_to_is_tm"] = edge_result["site_to_element"].apply(lambda el: Element(el).is_transition_metal)
        edge_result["site_ion"] = edge_result.apply(lambda r: r["site_element"] + str(r["site_oxidation"]), axis=1)
        edge_result["site_to_ion"] = edge_result.apply(lambda r: r["site_to_element"] + str(r["site_to_oxidation"]), axis=1)
        all_stats_dict[row_id] = edge_result
    else:
        isolated_sites_count.append(row_id)

print(f"Zero magmom threshold: {ZERO_MAGMOM_THRESHOLD}, "
      f"{len(zero_magmom_failures)} failed structures, "
      f"{len(isolated_sites_count)} structures with isolated magnetic sites, "
      f"{len(all_stats_dict)} structures analyzed")


# ---------------------------------------------------------------------------
# Run the analysis for each datastring subset
# ---------------------------------------------------------------------------
ks_result = {}

for DATASTRING in DATASTRINGS:
    print("\n" + "=" * 70)
    print(f"Datastring: {DATASTRING}")
    print("=" * 70)

    entries = 0
    mixed_valence_skipped = 0
    oxi_disagreement_skipped = 0
    all_spin_occus = []

    for mp_id, ang_df in all_stats_dict.items():
        # Both oxidation methods present and agreeing (structure-wide).
        if mp_id not in agreeing_ids:
            oxi_disagreement_skipped += 1
            continue

        # Skip mixed-valence structures
        elem_ox_pairs = set(
            zip(ang_df["site_element"], ang_df["site_oxidation"])
        ) | set(
            zip(ang_df["site_to_element"], ang_df["site_to_oxidation"])
        )
        ox_states_per_element = {}
        for elem, ox in elem_ox_pairs:
            ox_states_per_element.setdefault(elem, set()).add(ox)
        if any(len(ox_set) > 1 for ox_set in ox_states_per_element.values()):
            mixed_valence_skipped += 1
            continue  # mixed valence -> skip structure

        # TM octahedra (O:6) at both nodes, same ion at both nodes
        test_df = ang_df.loc[(ang_df["site_is_tm"]) & (ang_df["site_to_is_tm"])]
        test_df = test_df.loc[(test_df["site_ce"] == "O:6") & (test_df["site_to_ce"] == "O:6")]
        test_df = test_df.loc[(test_df["site_element"] == test_df["site_to_element"])
                              & (test_df["site_oxidation"] == test_df["site_to_oxidation"])]

        # Additional restriction to ions where orbital ordering is ~ruled out.
        if "no_oo_ions" in DATASTRING:
            oxi = test_df["site_oxidation"]
            is_integral = (oxi - oxi.round()).abs() <= 1e-6
            # build (element, rounded-oxidation) tuples; only integral rows can match
            pair = list(zip(test_df["site_element"], oxi.round().astype("Int64")))
            in_set = pd.Series([p in no_oo_pairs for p in pair], index=test_df.index)
            test_df = test_df.loc[is_integral & in_set]

        if not test_df.empty:
            entries += 1
            n_lattice_points = df.at[mp_id, "n_mag_lattice_points"]
            occus = get_bond_angle_occurrences(df=test_df,
                                               include_ligand_multiplicity=LIGAND_MULTIPLICITY_BOOL,
                                               normalize=NORMALIZE_BOOL,
                                               n_lattice_points=n_lattice_points,
                                               spin_angle_round=-1,
                                               bond_angle_round=7)
            all_spin_occus.extend(occus)

    print(f"Skipped {oxi_disagreement_skipped} structures without oxidation-method agreement.")
    print(f"Skipped {mixed_valence_skipped} mixed-valence structures (edge-df check, among agreeing).")
    print(f"{entries} structures contribute to the {DATASTRING} subset.")

    all_spin_occus_df = pd.DataFrame(columns=["spin_angle", "bond_angle", "occurrence"], data=all_spin_occus)

    print(DATASTRING, "absolute_occurrences", "no_ligand_multiplicity_included")
    for ba in [100, 110, 120]:
        afm_l = all_spin_occus_df.loc[(all_spin_occus_df["bond_angle"] > ba)
                                      & (all_spin_occus_df["spin_angle"] >= 170.0)]["occurrence"].values.sum()
        fm_l = all_spin_occus_df.loc[(all_spin_occus_df["bond_angle"] > ba)
                                     & (all_spin_occus_df["spin_angle"] <= 10.0)]["occurrence"].values.sum()
        denom = afm_l + fm_l
        print(f"Fraction of orderings above {ba}° that are AFM: {afm_l / denom if denom else float('nan')}")

    for ba_interval in [5, 10, 15]:
        afm_l = all_spin_occus_df.loc[(all_spin_occus_df["bond_angle"] >= 90 - ba_interval)
                                      & (all_spin_occus_df["bond_angle"] <= 90 + ba_interval)
                                      & (all_spin_occus_df["spin_angle"] >= 170.0)]["occurrence"].values.sum()
        fm_l = all_spin_occus_df.loc[(all_spin_occus_df["bond_angle"] >= 90 - ba_interval)
                                     & (all_spin_occus_df["bond_angle"] <= 90 + ba_interval)
                                     & (all_spin_occus_df["spin_angle"] <= 10.0)]["occurrence"].values.sum()
        denom = afm_l + fm_l
        print(f"Fraction of orderings in interval (90 plus minus {ba_interval})° that are FM: "
              f"{fm_l / denom if denom else float('nan')}")

    for spin_ang, spin_label in [(0.0, "FM"), (180.0, "AFM")]:
        sub_df = all_spin_occus_df.loc[all_spin_occus_df["spin_angle"] == spin_ang]

        one_d_fig = go.Figure(layout=go.Layout(
            xaxis=go.layout.XAxis(title="Bond angle (°)"),
            yaxis=go.layout.YAxis(title="Occurrence"),
            title=f"MP: ({entries} structures with connected mag. sites "
                  f"({DATASTRING})), no_ligand_multiplicity_included, absolute_occurrences, {spin_label}"))

        one_d_fig.add_trace(go.Histogram(
            histfunc="sum",
            x=sub_df["bond_angle"].values,
            y=sub_df["occurrence"].values,
            nbinsx=181,
            marker_color="#025268",
            name=spin_label
        ))
        one_d_fig = pretty_plot(one_d_fig)
        one_d_fig.update_layout(title=dict(font=dict(size=10)))
        one_d_fig.update_layout(xaxis_range=[57, 182])
        one_d_fig.update_layout(yaxis_range=[0, 980])
        one_d_fig.write_image(os.path.join(
            OUT_DIR,
            f"MP_bond_angle_distribution_{DATASTRING}_{ZERO_MAGMOM_THRESHOLD}_magmom_threshold_"
            f"no_ligand_multiplicity_absolute_occurrences_{spin_label}.pdf"))

    # -----------------------------------------------------------------------
    # KS test between AFM and FM bond-angle distributions
    # -----------------------------------------------------------------------
    fm_occus = [ls for ls in all_spin_occus if ls[0] == 0.0]
    afm_occus = [ls for ls in all_spin_occus if ls[0] == 180.0]
    assert len(fm_occus) + len(afm_occus) == len(all_spin_occus), \
        "Unexpected spin angles present besides 0.0 (FM) and 180.0 (AFM)."

    weighted_ks_test_d, weighted_ks_test_p = compute_ks_weighted(afm_occus, fm_occus)

    # Sanity check against scipy
    if all(ls[2] % 1 == 0 for ls in all_spin_occus):
        fm_occus_flatten = []
        for ls in fm_occus:
            fm_occus_flatten.extend([ls[1] for _ in range(int(ls[2]))])
        afm_occus_flatten = []
        for ls in afm_occus:
            afm_occus_flatten.extend([ls[1] for _ in range(int(ls[2]))])
        scipy_ks_test = kstest(afm_occus_flatten, fm_occus_flatten, alternative="two-sided", method="exact")
        assert round(scipy_ks_test.statistic, 10) == abs(round(weighted_ks_test_d, 10))
        assert round(scipy_ks_test.pvalue, 16) == round(weighted_ks_test_p, 16)

    ks_result[f"{ZERO_MAGMOM_THRESHOLD}_zeromagmomthr_{DATASTRING}_no_ligand_multiplicity_included_absolute_occurrences"] = {
        "ks_test_p_value": weighted_ks_test_p,
        "ks_test_statistic": weighted_ks_test_d,
        "n_afm": round(sum(l[2] for l in afm_occus), 2),
        "n_fm": round(sum(l[2] for l in fm_occus), 2),
        "n_structures": entries,
        "n_oxi_disagreement_skipped": oxi_disagreement_skipped,
        "n_mixed_valence_skipped": mixed_valence_skipped,
    }
    print("KS test (AFM vs FM):", ks_result[
        f"{ZERO_MAGMOM_THRESHOLD}_zeromagmomthr_{DATASTRING}_no_ligand_multiplicity_included_absolute_occurrences"])


with open(os.path.join(OUT_DIR, "ks_test_results_same_ions_no_mixed_valence_and_oxi_state_method_agreement.json"), "w") as f:
    json.dump(ks_result, f, indent=2)
