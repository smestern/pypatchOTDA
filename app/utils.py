"""
Thin re-export shim — all utilities now live in patchOTDA.utils.
This file exists for backward compatibility with streamlit_app.py imports.
"""
import sys
from pathlib import Path

# Use the patchOTDA package from this same checkout (the repo root), not the copy pip installed
# from GitHub: Streamlit Cloud only reinstalls when requirements.txt changes, so the installed
# copy can lag behind the app code. The pip install still provides the dependencies.
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from patchOTDA import MMS_DATA
from patchOTDA.utils import (
    EXAMPLE_DATA_,
    REF_DATA_,
    VISp_MET_nodes,
    VISp_T_nodes,
    SCHEME_TREES,
    ref_label_schemes,
    ref_embedding_cols,
    ref_match_features,
    all_match_features,
    ref_default_model,
    ref_trace_urls,
    nearest_reference,
    place_on_map,
    placement_reliability,
    make_map_space,
    HICLASS_METHOD,
    MODELS,
    CLASS_MODELS,
    select_by_col,
    not_select_by_col,
    filter_MMS,
    param_grid_from_dict,
    find_outlier_idxs,
    stratified_subsample_idx,
    split_query,
    few_cells_warning,
    suggest_feature_matches,
    duplicate_matches,
    mapped_rows,
    apply_feature_matches,
)

# Runtime state — stays in the app, not in the library
USER_DATA = {}


