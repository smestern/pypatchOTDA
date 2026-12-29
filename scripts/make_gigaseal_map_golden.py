"""
Write gigaseal's expected atlas map positions, computed with patchOTDA's own functions.

Makes cells that are not in the atlas (atlas cells with 10% noise added to every feature) and places
them the way the Streamlit app does with "No Transport": impute the reference, fit the map's
feature space on it, medoid of the 15 nearest reference cells. gigaseal's
tests/test_atlas_map.py checks that ``gigaseal.database.atlas_map`` puts them in the same places.

Usage::

    python scripts/make_gigaseal_map_golden.py ~/source/gigaseal/tests/test_data/atlas_map_expected.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from patchOTDA.utils import MMS_DATA, make_map_space, place_on_map, ref_embedding_cols  # noqa: E402

N_CELLS = 200


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    args = p.parse_args()

    ephys, meta = MMS_DATA["DANDI"]["ephys"], MMS_DATA["DANDI"]["meta"]
    features = MMS_DATA["ref_config"]["DANDI"]["map_space"]["features"]
    pipeline = Pipeline([("imputer", KNNImputer()), ("scaler", StandardScaler())])
    X_ref = pipeline["scaler"].inverse_transform(pipeline.fit_transform(ephys[features].to_numpy()))
    space = make_map_space("DANDI", features).fit(X_ref)

    rng = np.random.default_rng(0)
    cells = ephys[features].dropna().sample(N_CELLS, random_state=0)
    cells = (cells * rng.normal(1, 0.1, cells.shape)).round(6).reset_index(drop=True)
    xy = place_on_map(space.transform(X_ref), meta[ref_embedding_cols("DANDI")].to_numpy(float),
                      space.transform(cells.to_numpy()), k=15)
    cells["expected_x"], cells["expected_y"] = xy[:, 0], xy[:, 1]
    cells.to_csv(args.out)
    print(f"Wrote {len(cells)} cells to {args.out}")


if __name__ == "__main__":
    main()
