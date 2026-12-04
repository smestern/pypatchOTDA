"""
Thin re-export shim — all utilities now live in patchOTDA.utils.
This file exists for backward compatibility with streamlit_app.py imports.
"""

from patchOTDA import MMS_DATA
from patchOTDA.utils import (
    EXAMPLE_DATA_,
    REF_DATA_,
    VISp_MET_nodes,
    VISp_T_nodes,
    SCHEME_TREES,
    ref_label_schemes,
    ref_embedding_cols,
    HICLASS_METHOD,
    MODELS,
    CLASS_MODELS,
    select_by_col,
    not_select_by_col,
    filter_MMS,
    param_grid_from_dict,
    find_outlier_idxs,
)

# Runtime state — stays in the app, not in the library
USER_DATA = {}


