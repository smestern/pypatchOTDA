"""
Utility functions and configuration constants for patchOTDA.

Provides DataFrame helpers, MMS label-tree builders, hyperparameter grid
construction, outlier detection, and pre-built model/classifier registries.
"""

import logging
from urllib.parse import quote

import numpy as np
import ot
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import NearestNeighbors

from .datasets import MMS_DATA
from .feature_matching import (  # noqa: F401  (re-exported for the app)
    FEATURE_SYNONYMS,
    suggest_feature_matches,
    suggest_unit_scale,
    suggest_data_scale,
    duplicate_matches,
    mapped_rows,
    apply_feature_matches,
)
from .domainAdapt import dummyTransporter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependencies — guarded per project convention
# ---------------------------------------------------------------------------

try:
    from hiclass import (
        LocalClassifierPerNode,
        LocalClassifierPerParentNode,
        LocalClassifierPerLevel,
    )
except ImportError:
    logger.warning(
        "hiclass not installed — HICLASS_METHOD will be empty. "
        "Install with: pip install hiclass"
    )
    LocalClassifierPerNode = None
    LocalClassifierPerParentNode = None
    LocalClassifierPerLevel = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None
    logger.warning(
        "xgboost not installed — XGBoost will not be available in CLASS_MODELS. "
        "Install with: pip install xgboost"
    )

try:
    from .external import skada as _skada
except Exception:
    _skada = None
    logger.warning(
        "skada wrappers could not be loaded — JDOTC will not be available in MODELS."
    )

# ---------------------------------------------------------------------------
# Dataset name lists
# ---------------------------------------------------------------------------

EXAMPLE_DATA_ = ['Query1', 'Query2', 'Query3', 'CTKE_M1', 'VISp_Viewer', 'DANDI']

REF_DATA_ = ['CTKE_M1', 'VISp_Viewer', 'DANDI']

# Label schemes each reference supports (from mms_metadata.json 'ref_config'). A scheme
# ``S`` is a set of meta columns ``S_1``, ``S_2``, ``S_3`` (coarse -> fine), ``"unk"`` = missing.
_LEGACY_SCHEMES = {'CTKE_M1': ['VISp_T'], 'VISp_Viewer': ['VISp_T', 'VISp_MET']}


def ref_label_schemes(data):
    """Return the label schemes usable for reference *data* (those with fitted encoders)."""
    cfg = MMS_DATA.get('ref_config', {}).get(data, {})
    schemes = cfg.get('label_schemes', _LEGACY_SCHEMES.get(data, []))
    return [s for s in schemes if f'{s}_LE_1' in MMS_DATA.get(data, {})]


def ref_embedding_cols(data):
    """Return the stored 2D embedding columns of reference *data*'s meta, or None."""
    cols = MMS_DATA.get('ref_config', {}).get(data, {}).get('embedding')
    if cols and all(c in MMS_DATA[data]['meta'].columns for c in cols):
        return list(cols)
    return None


def ref_match_features(data):
    """The reference features an upload is matched against for reference *data*.

    ``ref_config[data]['match_feats']`` if set (e.g. DANDI: its own feature columns), otherwise
    ``MMS_DATA['upload_feats']``.
    """
    feats = MMS_DATA.get('ref_config', {}).get(data, {}).get('match_feats')
    return list(feats) if feats else list(MMS_DATA.get('upload_feats', []))


def all_match_features(datasets):
    """Every feature any of *datasets* matches uploads against, in first-seen order."""
    out = []
    for data in datasets:
        out += [f for f in ref_match_features(data) if f not in out]
    return out


def ref_default_model(data, model_names):
    """Index in *model_names* of reference *data*'s preferred domain-adaptation model (else 0).

    Set per reference with ``ref_config[data]['default_model']`` in mms_metadata.json.
    """
    name = MMS_DATA.get('ref_config', {}).get(data, {}).get('default_model')
    model_names = list(model_names)
    return model_names.index(name) if name in model_names else 0


def ref_trace_urls(data, cell_id):
    """Return ``{label: url}`` of the trace images of reference cell *cell_id*, or None.

    Uses ``ref_config[data]['traces']`` (written by scripts/build_dandi_reference.py from the
    intraDANDI explorer): ``url = base + cell_id + suffix``, where ``base`` is the dandiset's
    entry in ``overrides`` (dandiset = the part of the ID before the first ``/``) or ``base_url``.
    """
    cfg = MMS_DATA.get('ref_config', {}).get(data, {}).get('traces')
    if not cfg:
        return None
    cell_id = str(cell_id)
    base = cfg.get('overrides', {}).get(cell_id.split('/')[0], cfg['base_url'])
    path = quote(cell_id, safe='/')
    return {label: base + path + suffix for label, suffix in cfg['images'].items()}


def nearest_reference(X_ref, X_query, k):
    """Return ``(idx, dist)``, each ``(n_query, k)``: the *k* nearest rows of *X_ref* per query row.

    Euclidean distance; neighbours are sorted nearest first.
    """
    k = min(int(k), len(X_ref))
    nn = NearestNeighbors(n_neighbors=k).fit(X_ref)
    dist, idx = nn.kneighbors(np.atleast_2d(X_query))
    return idx, dist


class MapFeatureSpace:
    """The feature transform a stored 2D map was fitted with: log10 of some features, then scaling.

    Fit on the reference (in reference units, no missing values) and use the same transform for
    the query cells, so neighbour searches match the space the map was built in. Values to be
    logged are floored at 1e-6 first (transported values can be <= 0).

    *features* names the columns of the X passed in; *use* (default: all) the ones the map was
    built from, so cells are compared only on those (the others are dropped by the transform).
    """

    def __init__(self, features, log10=(), scaler='robust', clip=None, use=None):
        self.all_features = list(features)
        used = [f for f in self.all_features if use is None or f in set(use)]
        if not used:  # none of the map's features available: fall back to everything
            used = list(self.all_features)
        self.cols = [self.all_features.index(f) for f in used]
        self.features = used
        self.missing = [f for f in (use or ()) if f not in self.all_features]
        self.log_cols = [i for i, f in enumerate(self.features) if f in set(log10)]
        self.scaler = scaler
        self.clip = clip

    def _log(self, X):
        X = np.array(X, dtype=float)[:, self.cols]
        if self.log_cols:
            X[:, self.log_cols] = np.log10(np.clip(X[:, self.log_cols], 1e-6, None))
        return X

    def fit(self, X):
        self.scaler_ = (RobustScaler() if self.scaler == 'robust' else StandardScaler()).fit(self._log(X))
        return self

    def transform(self, X):
        X = self.scaler_.transform(self._log(X))
        return np.clip(X, -self.clip, self.clip) if self.clip else X

    def describe(self):
        logged = [self.features[i] for i in self.log_cols]
        subset = ''
        if len(self.features) < len(self.all_features):
            subset = f"{len(self.features)} of {len(self.all_features)} features, those the map was built from; "
        missing = f"; map features you did not provide: {', '.join(self.missing)}" if self.missing else ''
        return (subset + (f"log10 of {', '.join(logged)}; " if logged else '') +
                f"{self.scaler} scaling" + (f", clipped to ±{self.clip}" if self.clip else '') + missing)


def make_map_space(data, features):
    """An unfitted :class:`MapFeatureSpace` for reference *data*'s stored map, or None.

    Configured with ``ref_config[data]['map_space']`` (``log10``, ``scaler``, ``clip``, and
    ``features``: the features the map was built from, the only ones neighbours are found on).
    """
    cfg = MMS_DATA.get('ref_config', {}).get(data, {}).get('map_space')
    if not cfg:
        return None
    return MapFeatureSpace(features, log10=cfg.get('log10', ()), scaler=cfg.get('scaler', 'robust'),
                           clip=cfg.get('clip'), use=cfg.get('features'))


def _medoids(points):
    """For each set in *points* ``(n, k, 2)``, the point with the smallest summed distance to the others."""
    D = np.linalg.norm(points[:, :, None, :] - points[:, None, :, :], axis=-1).sum(axis=2)
    return points[np.arange(len(points)), D.argmin(axis=1)]


def place_on_map(X_ref, xy_ref, X_query, k=15, batch=2000):
    """Place query cells on a reference's stored 2D map.

    Each query cell goes to the medoid of its *k* nearest reference cells' map positions (nearest
    in feature space). Unlike a weighted mean, a medoid always sits on a real reference cell, so a
    cell whose neighbours are scattered across the map is not dropped into the empty space between
    them. Returns an ``(n_query, 2)`` array.
    """
    X_query = np.atleast_2d(X_query)
    idx, _ = nearest_reference(X_ref, X_query, k)
    xy_ref = np.asarray(xy_ref, dtype=float)
    return np.vstack([_medoids(xy_ref[idx[i:i + batch]]) for i in range(0, len(idx), batch)])


def placement_reliability(X_ref, xy_ref, k_show=5, k_place=15, n_sample=2000, random_state=0):
    """How well feature-space neighbours agree with a stored map, measured on the reference itself.

    For a sample of reference cells (whose true map positions are known), finds their neighbours
    in feature space, leaving the cell itself out, and returns median map distances:

    * ``neighbour_spread``: from a cell to its *k_show* nearest neighbours;
    * ``placement_error``: from a cell to where :func:`place_on_map` would put it;
    * ``random_pair``: between two random cells, for scale.

    Small values mean the features in *X_ref* pin down a cell's place on the map. Query cells from
    another dataset can do worse than this, so it is a best case.
    """
    X_ref, xy_ref = np.asarray(X_ref, dtype=float), np.asarray(xy_ref, dtype=float)
    rng = np.random.default_rng(random_state)
    sample = rng.choice(len(X_ref), min(n_sample, len(X_ref)), replace=False)
    k = min(max(k_show, k_place) + 1, len(X_ref))
    idx, _ = nearest_reference(X_ref, X_ref[sample], k)
    # drop the cell itself (normally the first neighbour; duplicates can put it elsewhere)
    idx = np.array([[j for j in row if j != s][:k - 1] for s, row in zip(sample, idx)])
    true_xy = xy_ref[sample][:, None, :]
    spread = np.median(np.linalg.norm(xy_ref[idx[:, :k_show]] - true_xy, axis=-1), axis=1)
    placed = _medoids(xy_ref[idx[:, :k_place]])
    return {
        'neighbour_spread': float(np.median(spread)),
        'placement_error': float(np.median(np.linalg.norm(placed - xy_ref[sample], axis=1))),
        'random_pair': float(np.median(np.linalg.norm(xy_ref[sample] - xy_ref[rng.permutation(sample)], axis=1))),
        'n_features': int(X_ref.shape[1]),
    }

# ---------------------------------------------------------------------------
# Hierarchical label trees (built from MMS_DATA at import time)
# ---------------------------------------------------------------------------

VISp_MET_nodes = [
    {'label': 'inhibitory', 'value': 'inhibitory', 'color': '#0000FF', 'children': []},
]

VISp_T_nodes = [
    {'label': 'excitatory', 'value': 'excitatory', 'color': '#FF0000', 'children': []},
    {'label': 'inhibitory', 'value': 'inhibitory', 'color': '#0000FF', 'children': []},
]


def _build_met_nodes():
    """Parse MMS_DATA to populate VISp_MET_nodes hierarchy."""
    for data in REF_DATA_:
        if data not in MMS_DATA:
            continue
        mms_temp = MMS_DATA[data]['meta']
        if 'VISp Viewer MET type' not in mms_temp.columns:
            continue
        labels = mms_temp['VISp Viewer MET type'].fillna('unk').values
        unique_labels = np.unique(labels)
        for label in unique_labels:
            label_split = label.split('-')
            if len(label_split) == 1:
                continue
            parent = label_split[0]
            child = '_'.join(label_split)
            if parent not in [x['label'] for x in VISp_MET_nodes[0]['children']]:
                VISp_MET_nodes[0]['children'].append(
                    {'label': parent, 'value': parent, 'color': '#00FF00', 'children': []})
            idx = [x['label'] for x in VISp_MET_nodes[0]['children']].index(parent)
            if child not in [x['label'] for x in VISp_MET_nodes[0]['children'][idx]['children']]:
                VISp_MET_nodes[0]['children'][idx]['children'].append(
                    {'label': child, 'value': child, 'color': '#00FF00'})


def _build_t_nodes():
    """Parse MMS_DATA to populate VISp_T_nodes hierarchy."""
    for data in REF_DATA_:
        if data not in MMS_DATA:
            continue
        mms_temp = MMS_DATA[data]['meta']
        if 'VISp Viewer T type' not in mms_temp.columns:
            continue
        labels = mms_temp['VISp Viewer T type'].fillna('unk').values
        unique_labels = np.unique(labels)
        for label in unique_labels:
            label_split = label.split(' ')
            if len(label_split) == 1:
                continue
            if label_split[0] in ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L6b', 'L2/3']:
                parent = label_split[0] + '_' + label_split[1]
                idx0 = 0
                child1 = '_'.join(label_split[0:3])
                child2 = '_'.join(label_split[0:4])
            else:
                parent = label_split[0]
                idx0 = 1
                child1 = '_'.join(label_split[0:2])
                child2 = '_'.join(label_split[0:3])

            if parent not in [x['label'] for x in VISp_T_nodes[idx0]['children']]:
                VISp_T_nodes[idx0]['children'].append(
                    {'label': parent, 'value': parent, 'color': '#00FF00', 'children': []})

            if child1 == parent:
                continue
            idx1 = [x['label'] for x in VISp_T_nodes[idx0]['children']].index(parent)
            if child1 not in [x['label'] for x in VISp_T_nodes[idx0]['children'][idx1]['children']]:
                VISp_T_nodes[idx0]['children'][idx1]['children'].append(
                    {'label': child1, 'value': child1, 'color': '#00FF00', 'children': []})

            if child2 == child1:
                continue
            idx2 = [x['label'] for x in VISp_T_nodes[idx0]['children'][idx1]['children']].index(child1)
            if child2 not in [x['label'] for x in VISp_T_nodes[idx0]['children'][idx1]['children'][idx2]['children']]:
                VISp_T_nodes[idx0]['children'][idx1]['children'][idx2]['children'].append(
                    {'label': child2, 'value': child2, 'color': '#00FF00'})


def _build_label_encoders():
    """Fit LabelEncoders for each reference dataset's hierarchical label schemes.

    For every scheme ``S`` listed for a reference (``ref_config`` in mms_metadata.json), adds
    ``MMS_DATA[data]['S_LE_{1,2,3}']`` and integer columns ``meta['S_{1,2,3}_en']``.
    """
    for data in REF_DATA_:
        if data not in MMS_DATA:
            continue
        meta = MMS_DATA[data]['meta']
        schemes = MMS_DATA.get('ref_config', {}).get(data, {}).get(
            'label_schemes', _LEGACY_SCHEMES.get(data, []))

        if 'VISp_MET' in schemes and 'VISp_MET_2' in meta.columns:
            # MET types only have two meaningful levels
            meta['VISp_MET_3'] = meta['VISp_MET_2']

        for scheme in schemes:
            if not all(f'{scheme}_{x}' in meta.columns for x in [1, 2, 3]):
                logger.warning(f"{data}: label scheme {scheme} missing columns, skipped")
                continue
            for x in [1, 2, 3]:
                labels = meta[f'{scheme}_{x}'].fillna('unk').astype(str).values
                le = LabelEncoder()
                le.fit(np.unique(labels))
                MMS_DATA[data][f'{scheme}_LE_{x}'] = le
                meta[f'{scheme}_{x}_en'] = le.transform(labels)


def _build_scheme_tree(scheme):
    """Build a tree_select node list for *scheme* from its ``_1/_2/_3`` column values.

    Node values are the exact column values, so a checked level-3 leaf matches
    ``filter_MMS(data, f'{scheme}_3', ...)``. Values are kept unique across the tree.
    """
    nodes, seen = [], set()
    for data in REF_DATA_:
        if data not in MMS_DATA or f'{scheme}_3' not in MMS_DATA[data]['meta'].columns:
            continue
        meta = MMS_DATA[data]['meta']
        cols = [f'{scheme}_{x}' for x in [1, 2, 3]]
        paths = meta[cols].fillna('unk').astype(str).drop_duplicates().sort_values(cols)
        for path in paths.itertuples(index=False):
            if path[0] == 'unk':
                continue
            level = nodes
            for value in path:
                existing = next((n for n in level if n['value'] == value), None)
                if existing is None:
                    if value in seen:  # duplicate of an ancestor (e.g. level 3 == level 2)
                        break
                    existing = {'label': value, 'value': value, 'children': []}
                    level.append(existing)
                    seen.add(value)
                level = existing['children']

    def _prune(level):
        for n in level:
            if n['children']:
                _prune(n['children'])
            else:
                del n['children']
    _prune(nodes)
    return nodes


_build_met_nodes()
_build_t_nodes()
_build_label_encoders()

# Tree for each label scheme, used by the app's reference filter. VISp_T / VISp_MET keep the
# legacy hand-parsed trees.
SCHEME_TREES = {'VISp_T': VISp_T_nodes, 'VISp_MET': VISp_MET_nodes}
for _data in REF_DATA_:
    for _scheme in ref_label_schemes(_data):
        if _scheme not in SCHEME_TREES:
            SCHEME_TREES[_scheme] = _build_scheme_tree(_scheme)

# ---------------------------------------------------------------------------
# Model registries
# ---------------------------------------------------------------------------

HICLASS_METHOD = {}
if LocalClassifierPerNode is not None:
    HICLASS_METHOD = {
        'LocalClassifierPerNode': LocalClassifierPerNode,
        'LocalClassifierPerParentNode': LocalClassifierPerParentNode,
        'LocalClassifierPerLevel': LocalClassifierPerLevel,
    }

# Domain adaptation learns how a whole dataset is shifted: with fewer cells than this the result is
# unreliable. A model's own 'min_cells' is the fewest it can be fitted on at all (default 1).
MIN_ADAPT_CELLS = 5

MODELS = {
    'EMDLaplace (EMD based distance transport) - Unsupervised': {
        'model': ot.da.EMDLaplaceTransport,
        'min_cells': 4,  # builds a graph of each cell's 3 nearest neighbours
        'params': {
            'reg_lap': (0., 10., 10.),
            'reg_src': (0., 10., 0.9),
            'norm': ['median', None, 'max'],
            'verbose': False,
        },
        'Description': '',
    },
    'UnbalancedSinkhornTransport (Optimal Transport) - Unsupervised - unevenly Sampled': {
        'model': ot.da.UnbalancedSinkhornTransport,
        'params': {
            'reg_e': (0., 2., 0.1),
            'reg_m': (0., 2., 0.1),
            'max_iter': (10, 10000, 1000),
            'norm': [None, 'median', 'max'],
            'verbose': False,
        },
        'Description': '',
    },
    'No Transport - Baseline': {
        'model': dummyTransporter,
        'params': {},
        'Description': '',
    }
}

if _skada is not None and hasattr(_skada, 'JDOTC'):
    MODELS['JDOT (Joint Distribution Optimal Transport) - Semisupervised - unevenly Sampled'] = {
        'model': _skada.JDOTC,
        'params': {
            'alpha': (0., 10., 0.1),
            'n_iter_max': (10, 10000, 1000),
        },
        'Description': '',
    }

CLASS_MODELS = {
    'Random Forest': {
        'model': RandomForestClassifier,
        'params': {
            'n_estimators': (1, 1000, 100, 3),
            'max_depth': [50, None, 3, 5, 25, 100, 200],
            'min_samples_split': (2, 100, 2, 3),
            'min_samples_leaf': (1, 100, 2),
            'min_impurity_decrease': (0.0, 1., 0.0, 3),
        },
        'Description': '',
    },
    'Logistic Regression': {
        'model': LogisticRegression,
        'params': {
            'C': (0., 1., 1.0, 4),
            'penalty': ['l2', 'l1', 'elasticnet'],
            'solver': ['saga', 'sag'],
            'l1_ratio': [None, 0.1, 0.3, 0.5, 0.75, 0.9],
        },
        'Description': '',
    },
    'SVM': {
        'model': SVC,
        'params': {
            'C': (0., 1., 1.0, 4),
            'kernel': ['rbf', 'linear', 'poly', 'sigmoid'],
        },
        'Description': '',
    },
}

if xgb is not None:
    CLASS_MODELS['XGBoost'] = {
        'model': xgb.XGBClassifier,
        'params': {
            'n_estimators': (1, 1000, 100, 3),
            'max_depth': (1, 100, 2, 4),
            'learning_rate': (0.0, 1.0, 0.1, 4),
        },
        'Description': '',
    }

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def select_by_col(df, cols):
    """Return DataFrame columns whose names intersect with *cols*."""
    if isinstance(cols, str):
        cols = [cols]
    union = np.intersect1d(cols, df.columns)
    return df[union]


def not_select_by_col(df, cols):
    """Return DataFrame columns NOT in *cols*."""
    if isinstance(cols, str):
        cols = [cols]
    set_diff = np.setdiff1d(df.columns, cols)
    return df[set_diff]


def filter_MMS(data, label_query, query):
    """Return row indices of MMS_DATA[data] where *label_query* column contains any of query['checked'].

    If *label_query* is not a column, all rows are returned (no filtering).
    """
    mms_temp = MMS_DATA[data]['meta']
    selected_labels = query['checked']
    if label_query not in mms_temp.columns:
        return np.arange(len(mms_temp))
    labels = mms_temp[label_query].fillna('unk').values
    idx = np.nonzero([x in selected_labels for x in labels])[0]
    return idx


def param_grid_from_dict(param_dict):
    """Convert a hyperparameter spec dict to a grid suitable for GridSearchCV.

    Tuple values are expanded via ``np.linspace``:
    - ``(min, max, default, n_steps)`` -> ``linspace(min, max, n_steps)``
    - ``(min, max, default)`` -> ``linspace(min, max, 4)``
    - ``(min, max)`` -> ``linspace(min, max, 4)``
    Bool values become ``[True, False]``.  Lists are converted to arrays.
    """
    return_dict = {}
    for key, value in param_dict.items():
        if isinstance(value, tuple):
            if len(value) == 4:
                return_dict[key] = np.linspace(value[0], value[1], value[-1]).astype(type(value[0]))
            else:
                return_dict[key] = np.linspace(value[0], value[1], 4).astype(type(value[0]))
        elif isinstance(value, bool):
            return_dict[key] = np.array([True, False])
        elif isinstance(value, list):
            return_dict[key] = np.array(value)
    return return_dict


def find_outlier_idxs(X, n_outliers=10):
    """Return indices of outliers in *X* using IsolationForest (contamination=0.1)."""
    scale_and_imputer = Pipeline([
        ('impute', SimpleImputer()),
        ('scaler', StandardScaler()),
    ])
    x = scale_and_imputer.fit_transform(X)
    clf = IsolationForest(contamination=0.1)
    clf.fit(x)
    return np.where(clf.predict(x) == -1)[0]


def few_cells_warning(model_name, n_cells):
    """Text warning that *n_cells* is too few for domain adaptation model *model_name*, or None."""
    if MODELS[model_name]['model'] is dummyTransporter or n_cells >= MIN_ADAPT_CELLS:
        return None
    text = (f"Domain adaptation needs at least {MIN_ADAPT_CELLS} cells to be reliable, and you uploaded {n_cells}. "
            "Upload more cells, or choose 'No Transport - Baseline' to map them as they are.")
    min_cells = MODELS[model_name].get('min_cells', 1)
    if n_cells < min_cells:
        text += f" The selected model cannot run with fewer than {min_cells}."
    return text


def split_query(Xs, Ys, test_size, random_state=None):
    """``train_test_split`` for the user's cells, which can be too few to split.

    Returns ``(Xs_train, Xs_test, Ys_train, Ys_test)``. When the training half would have fewer than
    ``MIN_ADAPT_CELLS`` cells, both halves hold every cell, so domain adaptation is fitted on all of
    them. The user's cells have no labels to score, so this does not bias any reported accuracy.
    """
    if len(Xs) - np.ceil(len(Xs) * test_size) < MIN_ADAPT_CELLS:
        return Xs, Xs, Ys, Ys
    return train_test_split(Xs, Ys, test_size=test_size, random_state=random_state)


def stratified_subsample_idx(y, max_n, random_state=None):
    """Return sorted row indices of a label-stratified subsample of at most ~*max_n* rows.

    Used to cap how many reference cells the optimal-transport step is fitted on: its memory grows
    with the square of that number. Every class keeps at least one cell, so with many rare classes
    the result can exceed *max_n* by up to the number of classes. Returns all rows when
    ``len(y) <= max_n`` or *max_n* is falsy.
    """
    y = np.asarray(y)
    n = len(y)
    if not max_n or n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(random_state)
    _, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    quota = np.minimum(counts, np.maximum(1, np.floor(counts * max_n / n).astype(int)))
    # hand out the rows lost to rounding, largest classes first, until max_n is reached
    spare = max_n - quota.sum()
    for c in np.argsort(-counts):
        if spare <= 0:
            break
        extra = min(spare, counts[c] - quota[c])
        quota[c] += extra
        spare -= extra
    idx = [rng.choice(np.flatnonzero(inverse == c), quota[c], replace=False) for c in range(len(counts))]
    return np.sort(np.concatenate(idx))
