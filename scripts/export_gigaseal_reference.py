"""
Export the bundled ``DANDI`` reference to gigaseal, which maps cells onto the DANDI atlas itself.

Reads ``patchOTDA/DANDI_ephys.csv``, ``DANDI_meta.csv`` and ``mms_metadata.json`` (run
``build_dandi_reference.py`` first if the atlas changed) and writes two files to *out_dir*:

* ``dandi_atlas_v1.csv.gz``  one row per reference cell: features, map position, clusters, provenance
* ``dandi_atlas_v1.json``    how to compare a cell with them: the map features, their transform
  (log10, centre, scale, clip) and where the trace images are

The centre and scale are those of a RobustScaler (median, interquartile range) fitted on the
reference cells, ignoring missing values.

Usage::

    python scripts/export_gigaseal_reference.py ~/source/gigaseal/gigaseal/database/reference
"""
import argparse
import datetime
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

PKG_DIR = Path(__file__).resolve().parents[1] / "patchOTDA"
SCHEMA = "atlas_v1"
# meta column -> column in the exported table
META_COLS = {
    "umap X": "map_x", "umap Y": "map_y", "coarse cluster": "coarse_cluster", "fine cluster": "fine_cluster",
    "dandiset label": "dandiset", "species": "species", "brain_region": "brain_region",
    "brain_subregion": "brain_subregion", "lab": "lab",
    "CTKE_T_2": "ctke_type", "VISp_T_2": "visp_t_type", "VISp_MET_2": "visp_met_type",
}


def build(pkg_dir=PKG_DIR):
    """The reference table and its config."""
    ephys = pd.read_csv(pkg_dir / "DANDI_ephys.csv", index_col=0)
    # labels such as cluster "1.10" and dandiset "000020" must stay text
    meta = pd.read_csv(pkg_dir / "DANDI_meta.csv", index_col=0, low_memory=False,
                       dtype={"fine cluster": str, "coarse cluster": str, "dandiset label": str})
    if not ephys.index.equals(meta.index) or not ephys.index.is_unique:
        raise ValueError("DANDI_ephys.csv and DANDI_meta.csv must hold the same cells, each once")
    ref_cfg = json.loads((pkg_dir / "mms_metadata.json").read_text())["ref_config"]["DANDI"]
    space = ref_cfg["map_space"]
    if space["scaler"] != "robust":
        raise ValueError(f"gigaseal only knows the robust scaler, not {space['scaler']!r}")

    labels = meta[list(META_COLS)].rename(columns=META_COLS).replace("unk", np.nan)
    labels["dandiset"] = labels["dandiset"].str.zfill(6)
    table = ephys.join(labels)
    table = table[np.isfinite(table[["map_x", "map_y"]]).all(axis=1)]

    X = table[space["features"]].to_numpy(dtype=float)
    logged = [f in set(space["log10"]) for f in space["features"]]
    X[:, logged] = np.log10(np.clip(X[:, logged], 1e-6, None))
    lo, centre, hi = np.nanpercentile(X, [25, 50, 75], axis=0)
    config = {
        "schema": SCHEMA,
        "built": datetime.date.today().isoformat(),
        "n_cells": len(table),
        "map_features": [{"name": f, "log10": bool(is_log), "center": float(c), "scale": float(s)}
                         for f, is_log, c, s in zip(space["features"], logged, centre, hi - lo)],
        "clip": space["clip"],
        "traces": ref_cfg["traces"],
    }
    return table, config


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path, help="gigaseal/database/reference in a gigaseal checkout")
    args = p.parse_args()

    table, config = build()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv = args.out_dir / f"dandi_{SCHEMA}.csv.gz"
    # mtime=0: the same table always gives the same file
    csv.write_bytes(gzip.compress(table.to_csv(float_format="%.7g").encode("utf-8"), mtime=0))
    (args.out_dir / f"dandi_{SCHEMA}.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(table)} cells to {csv} ({csv.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
