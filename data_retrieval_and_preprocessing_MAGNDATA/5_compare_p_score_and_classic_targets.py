"""
Compares p and ap score labels introduced in this work to conventional
magnetism classes (Sankey diagram in SI).
"""
from collections import Counter
import json
import os
import plotly.graph_objects as go
import pandas as pd
from monty.json import MontyDecoder, MontyEncoder
from pymatgen.analysis.magnetism.analyzer import CollinearMagneticStructureAnalyzer
from utils_kga.data_retrieval_and_preprocessing.get_p_ap_scores import get_p_ap_scores


# Combine p and ap (same spin-angle tol) into a joint class, e.g. "p0_ap2".
# Set to a tolerance present in SPIN_ANGLE_TOLS to build the column
# "pap_sat{tol}_binned3"; set to None to disable.
COMBINE_TOL = 10

# ---------------------------------------------------------------------------
# Which two targets to relate in the Sankey diagram.
# Available (binned) columns, e.g.:
#   "p_sat10_binned3", "ap_sat5_binned3", "classical_ordering"
# To use a combined p x ap class, set COMBINE_TOL below and point
# SOURCE_TARGET (or DEST_TARGET) at f"pap_sat{COMBINE_TOL}_binned3".
# ---------------------------------------------------------------------------
SOURCE_TARGET = f"pap_sat{COMBINE_TOL}_binned3"
DEST_TARGET = "classical_ordering"


SPIN_ANGLE_TOLS = [0, 5, 10, 20, 30]
weighting = "exclude_ligand_multiplicities"

OUTPUT_DIR = "label_comparison"
LABELS_PATH = os.path.join(OUTPUT_DIR, "df_with_labels.json")

# Readable names for the binned3 classes
BIN3_LABELS = {
    0: "≤0.005",
    1: "intermediate",
    2: ">0.995",
    3: "-1 (excluded)",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def bin3(target):
    if target < 0:
        return 3
    elif target <= 0.005:
        return 0
    elif target <= 0.995:
        return 1
    else:
        return 2


def readable(col, value):
    """Map a raw class value to a readable label for a given column."""
    # Combined p x ap column: values are strings like "p0_ap2", except the
    # sentinel 3. Map each component bin through BIN3_LABELS for clarity.
    if col.startswith("pap_sat"):
        if value == 3 or value == "3":
            return "-1 (excluded)"
        p_part, ap_part = str(value).split("_")       # "p0", "ap2"
        p_lab = BIN3_LABELS.get(int(p_part[1:]), p_part)
        ap_lab = BIN3_LABELS.get(int(ap_part[2:]), ap_part)
        return f"p:{p_lab} / ap:{ap_lab}"
    if col.endswith("_binned3"):
        return BIN3_LABELS.get(int(value), str(value))
    return str(value)


def make_combined_pap(df, tol):
    """
    Add column "pap_sat{tol}_binned3" holding joint classes like "p0_ap2".
    """
    p_col = f"p_sat{tol}_binned3"
    ap_col = f"ap_sat{tol}_binned3"
    combined_col = f"pap_sat{tol}_binned3"
    for c in (p_col, ap_col):
        if c not in df.columns:
            raise KeyError(f"{c} not in df; check COMBINE_TOL={tol} matches your SPIN_ANGLE_TOLS.")

    def combine(row):
        p, ap = row[p_col], row[ap_col]
        # Propagate sentinel: if either is excluded (-1 -> bin 3), the pair is too.
        if int(p) == 3 or int(ap) == 3:
            return 3
        return f"p{int(p)}_ap{int(ap)}"

    df[combined_col] = df.apply(combine, axis=1)
    return combined_col


def compute_labels():
    with open("data/df_grouped_and_chosen_commensurate_MAGNDATA.json") as f:
        df = json.load(f, cls=MontyDecoder)
    df = df.loc[df["chosen_one"]]

    for sat in SPIN_ANGLE_TOLS:
        for base in ("p", "ap"):
            df[f"{base}_sat{sat}"] = None
            df[f"{base}_sat{sat}_binned3"] = None
    df["classical_ordering"] = None

    for row_id, row in df.iterrows():
        struct = json.loads(row["mag_structure"], cls=MontyDecoder)
        cn_feat = json.loads(row["coordination_features"], cls=MontyDecoder)

        for sat in SPIN_ANGLE_TOLS:
            p, ap = get_p_ap_scores(
                structure=struct,
                coordination_features=cn_feat,
                spin_angle_tol=float(sat),
                weighting=weighting,
            )
            df.at[row_id, f"p_sat{sat}"] = p
            df.at[row_id, f"ap_sat{sat}"] = ap
            df.at[row_id, f"p_sat{sat}_binned3"] = bin3(p)
            df.at[row_id, f"ap_sat{sat}_binned3"] = bin3(ap)

        analyzer = CollinearMagneticStructureAnalyzer(struct, threshold_nonmag=0.0)
        df.at[row_id, "classical_ordering"] = analyzer.ordering.value

    with open(LABELS_PATH, "w") as f:
        json.dump(df, f, cls=MontyEncoder)
    print(f"Computed labels and wrote {LABELS_PATH}")
    return df


# ---------------------------------------------------------------------------
# Load cached labels if present, otherwise compute
# ---------------------------------------------------------------------------
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH) as f:
        df = json.load(f, cls=MontyDecoder)
    print(f"Loaded cached labels from {LABELS_PATH}")
else:
    df = compute_labels()

# ---------------------------------------------------------------------------
# Build combined p x ap column (recomputed each run from the binned columns
# ---------------------------------------------------------------------------
if COMBINE_TOL is not None:
    combined_col = make_combined_pap(df, COMBINE_TOL)

# ---------------------------------------------------------------------------
# Build Sankey
# ---------------------------------------------------------------------------
sankey_df = df[[SOURCE_TARGET, DEST_TARGET]].copy()

# Exclude entries with p or ap == -1 (i.e. binned value 3) on either binned axis.
# For the combined column the non-excluded values are strings, so "!= 3" still
# correctly drops only the int sentinel.
for col in (SOURCE_TARGET, DEST_TARGET):
    if col.endswith("_binned3"):
        sankey_df = sankey_df[sankey_df[col] != 3]

src_labels = sankey_df[SOURCE_TARGET].map(lambda v: readable(SOURCE_TARGET, v))
dst_labels = sankey_df[DEST_TARGET].map(lambda v: readable(DEST_TARGET, v))

src_classes = sorted(src_labels.unique())
dst_classes = sorted(dst_labels.unique())

# Build nodes: keep a UNIQUE internal key per node (side + class) so source and
# dest classes never collide in node_index, but show a clean, prefix-free label.
src_keys = [("src", c) for c in src_classes]
dst_keys = [("dst", c) for c in dst_classes]
node_keys = src_keys + dst_keys
node_index = {key: i for i, key in enumerate(node_keys)}
node_labels = [c for (_side, c) in node_keys]          # display text only

# x/y positions so headings line up over the correct column.
# Sankey x: 0 = left, 1 = right. Pin sources left, destinations right.
n_src, n_dst = len(src_keys), len(dst_keys)
node_x = [0.001] * n_src + [0.999] * n_dst
# spread nodes vertically within each column (avoid exact 0/1 which Plotly dislikes)
def _spread(n):
    if n == 1:
        return [0.5]
    return [0.05 + 0.9 * i / (n - 1) for i in range(n)]
node_y = _spread(n_src) + _spread(n_dst)

flow_counter = Counter(zip(src_labels, dst_labels))

source_idx, target_idx, values = [], [], []
print(f"\nSankey flows: {SOURCE_TARGET} -> {DEST_TARGET} (n={len(sankey_df)})")
print("-" * 60)
for (s, d), n in sorted(flow_counter.items()):
    source_idx.append(node_index[("src", s)])
    target_idx.append(node_index[("dst", d)])
    values.append(n)
    print(f"  {s:>20}  ->  {d:<20}  {n:>5}  ({n / len(sankey_df):.1%})")
print("-" * 60)
print(f"  {'total':>20}      {'':<20}  {sum(values):>5}")

fig = go.Figure(
    go.Sankey(
        arrangement="snap",
        node=dict(
            label=node_labels,
            x=node_x,
            y=node_y,
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
        ),
        link=dict(source=source_idx, target=target_idx, value=values),
    )
)

fig.update_layout(
    font=dict(size=16),               
    margin=dict(t=90),                    
    annotations=[
        dict(
            text="new scores",
            x=0.0, xref="paper", xanchor="left",
            y=1.08, yref="paper", yanchor="bottom",
            showarrow=False,
            font=dict(size=21),         
        ),
        dict(
            text="classical ordering",
            x=1.0, xref="paper", xanchor="right",
            y=1.08, yref="paper", yanchor="bottom",
            showarrow=False,
            font=dict(size=21),
        ),
    ],
)

base = os.path.join(OUTPUT_DIR, f"sankey_{SOURCE_TARGET}_vs_{DEST_TARGET}")
fig.write_html(base + ".html")
fig.write_image(base + ".pdf")             
print(f"Wrote {base}.html and {base}.pdf (n={len(sankey_df)})")
