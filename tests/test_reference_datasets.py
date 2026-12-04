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
