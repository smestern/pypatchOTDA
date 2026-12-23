"""The last half of the DANDI atlas round trip: cells exported by gigaseal, mapped back onto the atlas.

``test_data/gigaseal_atlas_export.csv`` is gigaseal's export of a few atlas cells, extracted again from
their NWB files; ``scripts/check_atlas_roundtrip.py --write-fixture`` regenerates it (and checks the
extraction). Do that whenever the DANDI reference is rebuilt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from patchOTDA.datasets import MMS_DATA

utils = pytest.importorskip("patchOTDA.utils")

REPO = Path(__file__).resolve().parents[1]
EXPORT = pd.read_csv(Path(__file__).parent / "test_data" / "gigaseal_atlas_export.csv", index_col=0)
REF = MMS_DATA['DANDI']['ephys']
FEATS = utils.ref_match_features('DANDI')
#the export is indexed by file stem, the atlas by path in the dandiset
CELL_IDS = {Path(c).stem: c for c in REF.index}


def _ref_medians():
    cols = utils.all_match_features(utils.REF_DATA_)
    return pd.concat([MMS_DATA[r]['ephys'].reindex(columns=cols) for r in utils.REF_DATA_]).median().to_dict()


def test_export_matches_reference():
    assert len(CELL_IDS) == len(REF)  # file stems are unique, so they identify the cells
    want = REF.loc[[CELL_IDS[s] for s in EXPORT.index]]
    np.testing.assert_allclose(EXPORT[REF.columns], want, rtol=1e-6, equal_nan=True)
    assert (EXPORT['feature_schema'] == 'atlas_v1').all()
    #the awkward cases stay covered when the file is regenerated
    assert (EXPORT['Sag ratio'] < 0).any() and (EXPORT['F I curve slope'] < 0).any()
    assert EXPORT[FEATS].isna().any(axis=None)


@pytest.mark.parametrize('stem', EXPORT.index)
def test_single_cell_upload_is_not_rescaled(stem):
    df = EXPORT.loc[[stem]]
    matches = utils.suggest_feature_matches(df.columns, FEATS, data=df, ref_medians=_ref_medians())
    assert (matches['scale'] == 1).all(), matches[matches['scale'] != 1]
    ephys, _ = utils.apply_feature_matches(df, matches)
    np.testing.assert_allclose(ephys.iloc[0], REF.loc[CELL_IDS[stem], ephys.columns], rtol=1e-6, equal_nan=True)


@pytest.fixture
def app(monkeypatch):
    """Function that opens the real app with some exported cells uploaded, and a reference (and
    domain adaptation model) selected."""
    testing = pytest.importorskip("streamlit.testing.v1")
    for module in ('hiclass', 'xgboost', 'streamlit_tree_select', 'altair'):
        pytest.importorskip(module)
    import requests

    def offline(*args, **kwargs):
        raise requests.RequestException("no network in tests")
    monkeypatch.setattr(requests, 'head', offline)  # the trace image check
    monkeypatch.syspath_prepend(str(REPO / 'app'))
    sys.modules.pop('utils', None)

    def select(at, label, option):
        next(s for s in at.sidebar.selectbox if s.label == label).set_value(option)
        at.run()
        assert not at.exception, at.exception

    def open_app(cells, reference, model=None):
        at = testing.AppTest.from_file(str(REPO / 'app' / 'streamlit_app.py'), default_timeout=300).run()
        at.sidebar.file_uploader[0].set_value(('cells.csv', cells.to_csv().encode(), 'text/csv'))
        select(at, 'Reference data', reference)
        if model:
            select(at, 'Select Domain Adaptation model', next(m for m in utils.MODELS if m.startswith(model)))
        return at
    return open_app


def _run_model(at):
    next(b for b in at.sidebar.button if b.label == 'Run model').click()
    at.run()
    assert not at.exception, at.exception


def _few_cells_warnings(at):
    return [w.value for w in at.warning if 'Domain adaptation needs at least 5 cells' in w.value]


def test_app_places_single_cell_on_itself(app):
    """Upload one exported cell to the real app, run it, and find that cell in the atlas."""
    stem = EXPORT.index[EXPORT['Sag ratio'] < 0][0]
    at = app(EXPORT.loc[[stem]], 'DANDI')
    assert not _few_cells_warnings(at)  # no adaptation by default on DANDI
    _run_model(at)

    res = at.session_state['results']
    assert res['ref'] == 'DANDI' and res['user_ids'] == [stem]
    nearest = res['ref_ids'][res['nn_idx'][0, 0]]
    assert nearest == CELL_IDS[stem] and res['nn_dist'][0, 0] < 1e-6
    neighbours_xy = res['Xt_embedded'][res['nn_idx'][0, :15]]
    assert (res['Xs_embedded'][0] == neighbours_xy).all(axis=1).any()  # placed on one of its 15 neighbours


def test_app_warns_about_adapting_few_cells(app):
    at = app(EXPORT.iloc[:3], 'CTKE_M1', 'EMDLaplace')
    assert len(_few_cells_warnings(at)) == 1
    _run_model(at)  # cannot be fitted on 3 cells: stops with a message, not a traceback
    assert any('cannot run with fewer than 4' in e.value for e in at.error)
    assert 'results' not in at.session_state


def test_app_adapts_five_cells(app):
    at = app(EXPORT.iloc[:5], 'CTKE_M1', 'EMDLaplace')
    assert not _few_cells_warnings(at)
    _run_model(at)
    assert at.session_state['results']['transported'] and len(at.session_state['results']['user_ids']) == 5


def test_few_cells_warning():
    for name in utils.MODELS:
        adapts = not name.startswith('No Transport')
        assert bool(utils.few_cells_warning(name, 4)) == adapts
        assert utils.few_cells_warning(name, 5) is None
        assert ('cannot run' in (utils.few_cells_warning(name, 3) or '')) == name.startswith('EMDLaplace')


def test_split_query():
    X = np.arange(20.0).reshape(10, 2)
    y = np.arange(10)
    parts = utils.split_query(X, y, 0.5, random_state=0)
    from sklearn.model_selection import train_test_split
    for a, b in zip(parts, train_test_split(X, y, test_size=0.5, random_state=0)):
        assert np.array_equal(a, b)
    for n, test_size in ((1, 0.5), (2, 0.9), (5, 0.5), (9, 0.5)):  # under 5 to train on: every cell in both halves
        X_train, X_test, y_train, y_test = utils.split_query(X[:n], y[:n], test_size, random_state=0)
        assert np.array_equal(X_train, X[:n]) and np.array_equal(X_test, X[:n])
        assert np.array_equal(y_train, y[:n]) and np.array_equal(y_test, y[:n])
