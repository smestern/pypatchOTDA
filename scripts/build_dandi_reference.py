"""
Build the ``DANDI`` reference dataset for patchOTDA from the intraSPCA DANDI explorer map.

Reads the master table written by ``intraSPCA_DANDI_explorer`` (``all_new.csv``) and writes
``patchOTDA/DANDI_ephys.csv`` and ``patchOTDA/DANDI_meta.csv`` in the same schema as the other
bundled references (index ``Cell ID``; human-readable feature names; ``{SCHEME}_1/_2/_3`` label
columns with ``"unk"`` for missing labels).

Label schemes written:

* ``DANDI_cluster``  coarse cluster -> fine cluster (level 3 repeats level 2)
* ``DANDI_species``  species -> species / brain region -> species / region / subregion
* ``CTKE_T``         joined from ``CTKE_M1_meta.csv`` via ``cell_id`` (dandiset 000008)
* ``VISp_T``, ``VISp_MET``  joined from ``VISp_Viewer`` for dandiset 000020 cells. The NWB files
  carry no Allen specimen id, so cells are matched by a feature fingerprint (threshold V, peak V,
  fast-trough V, resting potential, log input resistance): mutual nearest neighbours that are
  within ``--visp-tol`` and clearly closer than the second-nearest neighbour.

Usage::

    python scripts/build_dandi_reference.py ../intraSPCA_DANDI_explorer/all_new.csv
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

PKG_DIR = Path(__file__).resolve().parents[1] / "patchOTDA"
UNK = "unk"

# (app feature name, DANDI column, scale factor)
FEATURE_MAP = [
    ("Input resistance (MΩ)", "input_resistance", 1.0),
    ("Resting membrane potential (mV)", "v_baseline", 1.0),
    ("Sag ratio", "sag_nearest_minus_100", 1.0),
    ("AP width (ms)", "ap_1_width_0_long_square", 1000.0),
    ("AP threshold (mV)", "ap_1_threshold_v_0_long_square", 1.0),
    ("Upstroke/downstroke ratio (long square)", "ap_1_upstroke_downstroke_ratio_0_long_square", 1.0),
    ("F I curve slope", "fi_linear_fit_slope", 1.0),
    ("Rheobase (pA)", "rheobase_i", 1.0),
    ("Threshold I (long square) (picoamps)", "rheobase_i", 1.0),
    ("AP peak (mV)", "ap_1_peak_v_0_long_square", 1.0),
    ("AP fast trough (mV)", "ap_1_fast_trough_v_0_long_square", 1.0),
    ("AP upstroke (mV/ms)", "ap_1_upstroke_0_long_square", 1.0),
    ("Membrane time constant (ms)", "tau", 1000.0),
    ("Threshold V (long square) (millivolts)", "ap_1_threshold_v_0_long_square", 1.0),
    ("Latency (ms)", "latency_0_long_square", 1000.0),
]

META_COLS = ["dandiset_id", "dandiset label", "species", "brain_region", "brain_subregion",
             "lab", "contributor", "coarse cluster", "fine cluster", "umap X", "umap Y"]

# VISp_Viewer column -> DANDI column, used for the fingerprint join
VISP_FINGERPRINT = [
    ("Threshold V (long square) (millivolts)", "ap_1_threshold_v_0_long_square"),
    ("AP peak (mV)", "ap_1_peak_v_0_long_square"),
    ("AP fast trough (mV)", "ap_1_fast_trough_v_0_long_square"),
    ("Resting membrane potential (mV)", "v_baseline"),
]


def build_ephys(df):
    ephys = pd.DataFrame(index=df.index)
    for name, col, scale in FEATURE_MAP:
        ephys[name] = df[col] * scale
    ephys["AP amplitude (mV)"] = (df["ap_1_peak_v_0_long_square"]
                                  - df["ap_1_threshold_v_0_long_square"])
    return ephys[sorted(ephys.columns)]


def _clean(s):
    return s.astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA})


def build_meta(df):
    meta = df[[c for c in META_COLS if c in df.columns]].copy()

    coarse = _clean(df["coarse cluster"].astype("Int64").astype("string"))
    fine = _clean(df["fine cluster"].astype("string"))
    meta["DANDI_cluster_1"] = ("C" + coarse).fillna(UNK)
    meta["DANDI_cluster_2"] = ("C" + fine).fillna(UNK)
    meta["DANDI_cluster_3"] = meta["DANDI_cluster_2"]

    species = _clean(df["species"]).fillna(UNK)
    region = _clean(df["brain_region"]).fillna("Unknown")
    subregion = _clean(df["brain_subregion"])
    lvl2 = species + " / " + region
    meta["DANDI_species_1"] = species
    meta["DANDI_species_2"] = lvl2.where(species != UNK, UNK)
    meta["DANDI_species_3"] = (lvl2 + " / " + subregion).fillna(lvl2).where(species != UNK, UNK)
    return meta


def join_ctke(df, meta):
    ctke = pd.read_csv(PKG_DIR / "CTKE_M1_meta.csv", index_col=0)
    ctke.index = ctke.index.astype(str)
    key = df["cell_id"].astype("string")
    ok = key.isin(ctke.index) & (df["dandiset_id"] == 8)
    for x in (1, 2, 3):
        col = f"CTKE_T_{x}"
        meta[col] = UNK
        meta.loc[ok, col] = ctke.loc[key[ok], col].fillna(UNK).values
    meta["CTKE cell ID"] = key.where(ok)
    print(f"CTKE_M1 join: {int(ok.sum())} cells")


def join_visp(df, meta, tol, ratio_max):
    v_ephys = pd.read_csv(PKG_DIR / "VISp_Viewer_ephys.csv", index_col=0)
    v_meta = pd.read_csv(PKG_DIR / "VISp_Viewer_meta.csv", index_col=0)

    def fingerprint(frame, cols, ir_col):
        fp = frame[cols].copy()
        fp.columns = range(len(cols))
        fp["lr"] = np.log10(frame[ir_col].clip(lower=1)) * 20  # 20 units per decade
        return fp.dropna()

    A = fingerprint(v_ephys, [a for a, _ in VISP_FINGERPRINT], "Input resistance (MΩ)")
    B = fingerprint(df[df["dandiset_id"] == 20], [b for _, b in VISP_FINGERPRINT],
                    "input_resistance")
    dist, idx = NearestNeighbors(n_neighbors=2).fit(A.values).kneighbors(B.values)
    _, back = NearestNeighbors(n_neighbors=1).fit(B.values).kneighbors(A.values)
    mutual = back[idx[:, 0], 0] == np.arange(len(B))
    ok = mutual & (dist[:, 0] < tol) & (dist[:, 0] < ratio_max * dist[:, 1])

    dandi_ids, visp_ids = B.index[ok], A.index[idx[ok, 0]]
    copy_cols = ["VISp_T_1", "VISp_T_2", "VISp_T_3", "VISp_MET_1", "VISp_MET_2", "VISp_MET_3",
                 "VISp Viewer T type", "VISp Viewer MET type"]
    for col in copy_cols:
        fill = UNK if col.startswith("VISp_") else None  # None, not NaN: a float column refuses the string ids
        meta[col] = fill
        vals = v_meta.loc[visp_ids, col].values
        if col.startswith("VISp_"):
            vals = pd.Series(vals).fillna(UNK).values
        meta.loc[dandi_ids, col] = vals
    meta["VISp Viewer cell ID"] = pd.NA
    meta.loc[dandi_ids, "VISp Viewer cell ID"] = visp_ids.astype(str)
    print(f"VISp_Viewer join (dandiset 000020, tol={tol}): {int(ok.sum())} of {len(B)} cells; "
          f"with T type: {int((meta['VISp_T_1'] != UNK).sum())}, "
          f"with MET type: {int((meta['VISp_MET_1'] != UNK).sum())}")


def unit_check(ephys):
    refs = {n: pd.read_csv(PKG_DIR / f"{n}_ephys.csv", index_col=0)
            for n in ("VISp_Viewer", "CTKE_M1")}
    rows = []
    for col in ephys.columns:
        row = {"feature": col, "DANDI": ephys[col].median()}
        for n, r in refs.items():
            row[n] = r[col].median() if col in r.columns else np.nan
        rows.append(row)
    print("\nMedian of each feature (unit check):")
    print(pd.DataFrame(rows).set_index("feature").round(3).to_string())


def write_trace_config(explorer_dir, site_url, metadata_path):
    """Copy the explorer's trace-image locations into ref_config.DANDI.traces.

    The explorer (``index.html`` ``traceUrl()``) serves ``base + <Cell ID> + suffix``, where
    ``base`` is ``trace_base_url`` unless the dandiset is listed in ``trace_base_overrides``.
    """
    data_js = Path(explorer_dir) / "assets" / "data.js"
    line = data_js.read_text().splitlines()[0]  # 'var webviz_cfg = {...}'
    cfg = json.loads(line[line.index("{"):].rstrip().rstrip(";"))
    traces = {
        "base_url": urljoin(site_url, cfg["trace_base_url"]),
        "overrides": {k: urljoin(site_url, v) for k, v in sorted(cfg["trace_base_overrides"].items())},
        "images": {"Trace": ".svg", "FI curve": "_FI.svg"},
    }
    meta = json.loads(Path(metadata_path).read_text())
    meta.setdefault("ref_config", {}).setdefault("DANDI", {})["traces"] = traces
    Path(metadata_path).write_text(json.dumps(meta, indent=4) + "\n")
    print(f"Trace images: {traces['base_url']} ({len(traces['overrides'])} dandisets overridden), "
          f"written to {metadata_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("all_new_csv", type=Path, help="intraSPCA_DANDI_explorer/all_new.csv")
    p.add_argument("--out-dir", type=Path, default=PKG_DIR)
    p.add_argument("--visp-tol", type=float, default=1.0,
                   help="max fingerprint distance for a VISp match (default 1.0)")
    p.add_argument("--visp-ratio", type=float, default=0.5,
                   help="nearest must be < ratio * second-nearest distance (default 0.5)")
    p.add_argument("--explorer-dir", type=Path, default=None,
                   help="intraSPCA_DANDI_explorer checkout, for the trace-image locations in "
                        "assets/data.js (default: the folder holding all_new.csv)")
    p.add_argument("--site-url", default="https://smestern.com/intraDANDI_explorer/",
                   help="where the explorer is hosted; relative trace paths are resolved against it")
    args = p.parse_args()

    df = pd.read_csv(args.all_new_csv, index_col=0, low_memory=False)
    df.index = df.index.astype(str)
    df.index.name = "Cell ID"
    print(f"Loaded {len(df)} cells from {args.all_new_csv}")

    ephys = build_ephys(df)
    meta = build_meta(df)
    join_ctke(df, meta)
    join_visp(df, meta, args.visp_tol, args.visp_ratio)
    unit_check(ephys)

    ephys.index.name = meta.index.name = "Cell ID"
    ephys.to_csv(args.out_dir / "DANDI_ephys.csv")
    meta.to_csv(args.out_dir / "DANDI_meta.csv")
    print(f"\nWrote {args.out_dir / 'DANDI_ephys.csv'} and {args.out_dir / 'DANDI_meta.csv'}")

    explorer_dir = args.explorer_dir or args.all_new_csv.resolve().parent
    if (explorer_dir / "assets" / "data.js").exists():
        write_trace_config(explorer_dir, args.site_url, args.out_dir / "mms_metadata.json")
    else:
        print(f"No {explorer_dir / 'assets' / 'data.js'}: trace-image config left unchanged")


if __name__ == "__main__":
    main()
