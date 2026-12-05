"""Checks for the bundled reference datasets and their label schemes (incl. DANDI)."""
import numpy as np
import pytest

from patchOTDA.datasets import MMS_DATA

utils = pytest.importorskip("patchOTDA.utils")


def _leaves(nodes):
    out = []
    for n in nodes:
        out += _leaves(n['children']) if n.get('children') else [n['value']]
    return out


def test_dandi_loads():
    ephys, meta = MMS_DATA['DANDI']['ephys'], MMS_DATA['DANDI']['meta']
    assert len(ephys) > 10000
    assert ephys.index.equals(meta.index)
    # shares the core features with the other references
    for feat in MMS_DATA['joint_feats']:
        if feat != 'Rebound APs (number)':  # not extracted for DANDI
            assert feat in ephys.columns, feat
    # units: AP width in ms, not seconds
    assert 0.2 < ephys['AP width (ms)'].median() < 3


@pytest.mark.parametrize("ref", utils.REF_DATA_)
def test_label_schemes_have_encoders(ref):
    cfg_schemes = MMS_DATA['ref_config'][ref]['label_schemes']
    assert utils.ref_label_schemes(ref) == cfg_schemes
    meta = MMS_DATA[ref]['meta']
    for scheme in cfg_schemes:
        for x in (1, 2, 3):
            le = MMS_DATA[ref][f'{scheme}_LE_{x}']
            decoded = le.inverse_transform(meta[f'{scheme}_{x}_en'])
            assert (decoded == meta[f'{scheme}_{x}'].fillna('unk').astype(str)).all()


@pytest.mark.parametrize("scheme", ['DANDI_cluster', 'DANDI_species', 'CTKE_T'])
def test_scheme_tree_leaves_filter_dandi(scheme):
    tree = utils.SCHEME_TREES[scheme]
    leaves = _leaves(tree)
    assert leaves
    level3 = set(MMS_DATA['DANDI']['meta'][f'{scheme}_3'])
    missing = [leaf for leaf in leaves if leaf not in level3]
    # a leaf can only be missing at level 3 if it is a level-2 value repeated at level 3
    assert not missing, missing[:5]
    idx = utils.filter_MMS('DANDI', f'{scheme}_3', {'checked': leaves[:1]})
    assert len(idx) > 0


def test_dandi_embedding_and_joins():
    assert utils.ref_embedding_cols('DANDI') == ['umap X', 'umap Y']
    meta = MMS_DATA['DANDI']['meta']
    assert (meta['CTKE_T_1'] != 'unk').sum() > 1000
    assert (meta['VISp_T_1'] != 'unk').sum() > 1000
    assert np.isfinite(meta[['umap X', 'umap Y']].to_numpy()).all()


def test_filter_missing_column_returns_all_rows():
    idx = utils.filter_MMS('DANDI', 'not_a_column', {'checked': []})
    assert len(idx) == len(MMS_DATA['DANDI']['meta'])


def test_stratified_subsample_idx():
    y = np.array(['a'] * 900 + ['b'] * 95 + ['c'] * 5)
    idx = utils.stratified_subsample_idx(y, 100, random_state=0)
    assert len(idx) == 100 and len(np.unique(idx)) == 100
    counts = dict(zip(*np.unique(y[idx], return_counts=True)))
    assert counts['a'] == 90 and counts['b'] == 9 and counts['c'] == 1  # proportional, rare class kept
    assert np.array_equal(idx, utils.stratified_subsample_idx(y, 100, random_state=0))  # reproducible
    assert np.array_equal(utils.stratified_subsample_idx(y, 5000), np.arange(len(y)))  # no cap needed


def test_ref_trace_urls():
    cfg = MMS_DATA['ref_config']['DANDI']['traces']
    ids = MMS_DATA['DANDI']['meta'].index.astype(str)
    dandisets = ids.str.split('/').str[0]
    override_id = ids[dandisets.isin(list(cfg['overrides']))][0]
    plain_id = ids[~dandisets.isin(list(cfg['overrides']))][0]

    urls = utils.ref_trace_urls('DANDI', override_id)
    assert set(urls) == {'Trace', 'FI curve'}
    assert urls['Trace'] == cfg['overrides'][override_id.split('/')[0]] + override_id + '.svg'
    assert urls['FI curve'].endswith(override_id + '_FI.svg')
    assert utils.ref_trace_urls('DANDI', plain_id)['Trace'] == cfg['base_url'] + plain_id + '.svg'
    assert utils.ref_trace_urls('CTKE_M1', 'anything') is None
    assert utils.ref_trace_urls('DANDI', '000008/a b.nwb')['Trace'].endswith('000008/a%20b.nwb.svg')


def test_every_dandi_cell_has_trace_urls():
    for cell_id in MMS_DATA['DANDI']['meta'].index[::500]:
        urls = utils.ref_trace_urls('DANDI', cell_id)
        assert all(u.startswith('https://') for u in urls.values())


def test_nearest_reference():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    idx, dist = utils.nearest_reference(X, X[:10], 5)
    assert idx.shape == dist.shape == (10, 5)
    assert (idx[:, 0] == np.arange(10)).all() and np.allclose(dist[:, 0], 0)
    assert (np.diff(dist, axis=1) >= 0).all()
    idx, _ = utils.nearest_reference(X[:3], X[:1], 20)  # k capped at the reference size
    assert idx.shape == (1, 3)


def test_ref_default_model():
    names = list(utils.MODELS)
    assert names[utils.ref_default_model('DANDI', names)] == 'No Transport - Baseline'
    assert utils.ref_default_model('CTKE_M1', names) == 0
    assert utils.ref_default_model('DANDI', ['a', 'b']) == 0
