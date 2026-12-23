"""
Check that DANDI atlas cells survive the round trip: raw NWB -> gigaseal -> patchOTDA -> atlas.

For a sample of atlas cells, this re-extracts the long square features from the cached NWB file with
gigaseal, exports them as gigaseal does for users (``write_atlas_csv``), reads the CSV back, matches its
columns the way the app does (one cell at a time), and checks that:

* every feature equals the bundled ``DANDI_ephys.csv`` value, with no rescaling suggested;
* the cell's nearest reference cell, in the map's own feature space, is the cell itself.

It also reports how far from its own map position the cell is placed. That is not zero and is not a
failure: ``place_on_map`` uses the medoid of the 15 nearest reference cells.

Cells the atlas analyzed on other sweeps than gigaseal picks (the atlas's ``dandiset_overrides.toml``)
are extracted again on the atlas's sweeps. They are reported as ``sweep choice`` if they then match.

Needs the local dandiset cache, and an environment with gigaseal, ipfx and patchOTDA's dependencies
(``intraspca_dandi_explorer``). The app itself is covered by ``tests/test_atlas_roundtrip.py``, which
runs on a saved export; regenerate that with ``--write-fixture`` after rebuilding the reference.

Usage::

    python scripts/check_atlas_roundtrip.py
    python scripts/check_atlas_roundtrip.py --cells 000020/sub-.../..._icephys.nwb
    python scripts/check_atlas_roundtrip.py --write-fixture tests/test_data/gigaseal_atlas_export.csv
"""
import argparse
import io
import logging
import os
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this checkout, not an installed copy of patchOTDA
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # the cells are the unit of parallelism
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RTOL = 1e-6
# The atlas leaves out this cell's LSCOARSE / LSFINEST sweeps (their stored current is wrong);
# gigaseal does not know that rule, so this exercises the "sweep choice" path.
OVERRIDE_CELL = "000337/sub-825455761/sub-825455761_ses-PLACEHOLDER_icephys.nwb"


def extract(cell_id, cache, sweep_ids=""):
    """(gigaseal's atlas CSV for one file, as text; the sweeps it used; an error message or None)."""
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    from gigaseal.analysis import LongSquareAnalysis, run_batch
    from gigaseal.database.atlas import write_atlas_csv
    try:
        df = run_batch(LongSquareAnalysis(sweep_ids=sweep_ids), [os.path.join(cache, cell_id)]).to_dataframe()
        row = df.iloc[0]
        with tempfile.TemporaryDirectory() as tmp:
            text = write_atlas_csv(df, Path(tmp) / "cell.csv").read_text(encoding="utf-8")
        error = row.get("error_message") if isinstance(row.get("error_stage"), str) else None
        return text, row.get("analyzed_sweeps"), error
    except Exception as exc:  # report the cell as failed and carry on with the others
        return None, None, f"{type(exc).__name__}: {exc}"


def pick_cells(ref, cache, per_dandiset, max_mb, seed=0):
    """[cell id], [skipped cell id]: some cells of every dandiset, plus the awkward cases."""
    def usable(cell_id):
        path = os.path.join(cache, cell_id)
        return os.path.exists(path) and os.path.getsize(path) <= max_mb * 1e6

    shuffled = ref.sample(frac=1, random_state=seed)
    dandiset = shuffled.index.str.split("/").str[0]
    groups = [(g, per_dandiset) for _, g in shuffled.groupby(dandiset)]
    groups += [(shuffled[shuffled["Sag ratio"] < 0], 2), (shuffled[shuffled["F I curve slope"] < 0], 2)]
    groups += [(shuffled[shuffled[c].isna()], 2) for c in ref.columns if ref[c].isna().any()]
    picks, skipped = [], []
    for group, n in groups:
        for cell_id in group.index:
            if n == 0:
                break
            if not usable(cell_id):
                skipped.append(cell_id)
                continue
            picks.append(cell_id)
            n -= 1
    if OVERRIDE_CELL in ref.index and usable(OVERRIDE_CELL):
        picks.append(OVERRIDE_CELL)
    return list(dict.fromkeys(picks)), list(dict.fromkeys(skipped))


class Atlas:
    """The bundled DANDI reference, prepared for placement with the app's steps and settings.

    The app fits its imputer and scaler on half the reference plus the upload; here it is half the
    reference only, so the fit is shared by every cell.
    """

    def __init__(self):
        from sklearn.impute import KNNImputer
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from patchOTDA import MMS_DATA, utils

        self.utils = utils
        self.ref, meta = MMS_DATA["DANDI"]["ephys"], MMS_DATA["DANDI"]["meta"]
        self.feats = utils.ref_match_features("DANDI")
        self.medians = pd.concat(
            [MMS_DATA[r]["ephys"].reindex(columns=utils.all_match_features(utils.REF_DATA_))
             for r in utils.REF_DATA_]).median().to_dict()
        self.cols = np.intersect1d(self.ref.columns, self.feats)
        self.xy = meta[utils.ref_embedding_cols("DANDI")].to_numpy(float)
        X = self.ref[self.cols].to_numpy()
        train, _ = train_test_split(X, test_size=0.5, random_state=42)
        self.pipeline = Pipeline([("imputer", KNNImputer()), ("scaler", StandardScaler())]).fit(train)
        units = self._units(X)
        self.space = utils.make_map_space("DANDI", self.cols).fit(units)
        self.Z = self.space.transform(units)

    def _units(self, X):
        return self.pipeline["scaler"].inverse_transform(self.pipeline.transform(X))

    def check(self, cell_id, csv_text):
        """Dict of results for one exported cell, uploaded on its own; problems is a list of text."""
        df = pd.read_csv(io.StringIO(csv_text), index_col=0)
        df.columns = df.columns.astype(str)
        matches = self.utils.suggest_feature_matches(df.columns, self.feats, data=df, ref_medians=self.medians)
        ephys, _ = self.utils.apply_feature_matches(df, matches)
        problems = [f"{r.reference_feature}: scale {r.scale:g} suggested from the {r.scale_from}"
                    for r in matches.itertuples() if r.scale != 1]

        # every exported column, as exported (the two Threshold columns are not matched by the app)
        got, want = df.iloc[0].reindex(self.ref.columns).astype(float), self.ref.loc[cell_id]
        close = np.isclose(got, want, rtol=RTOL, atol=1e-12, equal_nan=True)
        problems += [f"{c}: {got[c]:.6g}, atlas {want[c]:.6g}" for c in self.ref.columns[~close]]

        Z = self.space.transform(self._units(ephys.reindex(columns=self.cols).to_numpy()))
        idx, dist = self.utils.nearest_reference(self.Z, Z, 1)
        nearest, i = self.ref.index[idx[0, 0]], self.ref.index.get_loc(cell_id)
        if nearest != cell_id:
            problems.append(f"nearest reference cell is {nearest}")
        placed = self.utils.place_on_map(self.Z, self.xy, Z, k=15)[0]
        return {"problems": problems, "nn_dist": dist[0, 0], "map_dist": np.linalg.norm(placed - self.xy[i])}


def fixture_rows(passed, ref):
    """Up to 6 passing cells for the saved export: a negative sag, a negative slope, a missing
    feature, then cells of other dandisets."""
    rows = ref.loc[passed]
    picks = []
    for mask in (rows["Sag ratio"] < 0, rows["F I curve slope"] < -1e-6, rows.isna().any(axis=1)):
        picks += [c for c in rows.index[mask] if c not in picks][:1]
    for cell_id in passed:
        if len(picks) < 6 and cell_id[:6] not in {p[:6] for p in picks}:
            picks.append(cell_id)
    return picks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default="/media/inouelinux/sgbackup/", help="dandiset cache root (holds 000008/...)")
    p.add_argument("--atlas-csv", type=Path, default=REPO.parent / "intraSPCA_DANDI_explorer" / "all_new.csv",
                   help="the atlas table, for the sweeps it used")
    p.add_argument("--cells", nargs="+", help="check these Cell IDs instead of a sample")
    p.add_argument("--per-dandiset", type=int, default=2, help="cells sampled per dandiset (default 2)")
    p.add_argument("--max-mb", type=float, default=150, help="leave out bigger files when sampling (default 150)")
    p.add_argument("--jobs", type=int, default=10, help="files extracted at once (default 10)")
    p.add_argument("--write-fixture", type=Path, help="save the export of a few passing cells here, for the tests")
    args = p.parse_args()

    ref = pd.read_csv(REPO / "patchOTDA" / "DANDI_ephys.csv", index_col=0)
    sweeps = pd.read_csv(args.atlas_csv, index_col=0, usecols=["specimen_id", "analyzed_sweeps"])["analyzed_sweeps"]
    if args.cells:
        unknown = [c for c in args.cells if c not in ref.index]
        if unknown:
            p.error(f"not in the DANDI reference: {', '.join(unknown)}")
        cells, skipped = args.cells, []
    else:
        cells, skipped = pick_cells(ref, args.cache, args.per_dandiset, args.max_mb)

    start = time.time()
    # big files first, so no worker is left with one at the end
    size = {c: os.path.getsize(os.path.join(args.cache, c)) for c in cells}
    order = sorted(cells, key=size.get, reverse=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        first = dict(zip(order, pool.map(extract, order, [args.cache] * len(order))))
        redo = [c for c in cells if first[c][1] != sweeps[c]]
        again = dict(zip(redo, pool.map(extract, redo, [args.cache] * len(redo), [str(sweeps[c]) for c in redo])))
    print(f"Extracted {len(cells)} cells in {time.time() - start:.0f} s")

    atlas = Atlas()
    results = {}
    for c in cells:
        text, _, error = first[c]
        res = {"problems": ["no export"]} if text is None else atlas.check(c, text)
        status = "FAIL" if error or res["problems"] else "ok"
        if status == "FAIL" and c in again and again[c][0] is not None:
            retry = atlas.check(c, again[c][0])
            if not retry["problems"] and not again[c][2]:
                status = "sweep choice"
        results[c] = {"status": status, **res, "problems": ([error] if error else []) + res["problems"]}

    for c, r in results.items():
        print(f"{r['status']:13s} {c}  nn {r.get('nn_dist', np.nan):.1e}  map {r.get('map_dist', np.nan):.2f}")
        for problem in r["problems"]:
            print(f"{'':15s}{problem}")
    status = pd.Series({c: r["status"] for c, r in results.items()})
    passed = list(status.index[status == "ok"])
    print(f"\n{len(passed)} of {len(cells)} cells ({status.index.str[:6].nunique()} dandisets) round trip; "
          f"{(status == 'sweep choice').sum()} differ only by sweep choice; {(status == 'FAIL').sum()} failed")
    if passed:
        d = [results[c]["map_dist"] for c in passed]
        print(f"Map distance to the cell's own position: median {np.median(d):.2f}, max {np.max(d):.2f}")
    if skipped:
        print(f"Passed over while sampling (missing, or over {args.max_mb:g} MB): {len(skipped)}")
        print("\n".join(f"  {c}" for c in skipped))

    if args.write_fixture:
        picks = fixture_rows(passed, ref)
        args.write_fixture.parent.mkdir(parents=True, exist_ok=True)
        lines = [first[c][0].splitlines() for c in picks]
        args.write_fixture.write_text("\n".join([lines[0][0]] + [row[1] for row in lines]) + "\n", encoding="utf-8")
        print(f"Wrote {len(picks)} exported cells to {args.write_fixture}")
    return int((status == "FAIL").any())


if __name__ == "__main__":
    sys.exit(main())
