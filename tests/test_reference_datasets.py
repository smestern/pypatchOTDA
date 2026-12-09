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


def test_place_on_map_uses_medoid_of_neighbours():
    # neighbours split between two far-apart map clusters: a mean would land in the empty middle
    X_ref = np.array([[0.0], [0.1], [0.2], [0.3], [10.0]])
    xy_ref = np.array([[0, 0], [0, 0.1], [0.1, 0], [20, 20], [50, 50]], dtype=float)
    placed = utils.place_on_map(X_ref, xy_ref, [[0.15]], k=4)
    assert placed.shape == (1, 2)
    assert any(np.allclose(placed[0], p) for p in xy_ref[:3])  # on a real cell in the majority cluster


def test_placement_reliability_tracks_feature_count():
    from sklearn.impute import KNNImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ephys, meta = MMS_DATA['DANDI']['ephys'], MMS_DATA['DANDI']['meta']
    xy = meta[['umap X', 'umap Y']].to_numpy()

    def check(cols):
        X = make_pipeline(KNNImputer(), StandardScaler()).fit_transform(ephys[cols])
        return utils.placement_reliability(X, xy, n_sample=1000)

    few = check(['AP amplitude (mV)', 'AP width (ms)', 'Input resistance (MΩ)',
                 'Resting membrane potential (mV)', 'Sag ratio'])
    many = check(list(ephys.columns))
    assert few['n_features'] == 5 and many['n_features'] == ephys.shape[1]
    assert many['neighbour_spread'] < few['neighbour_spread'] < few['random_pair']
    assert many['placement_error'] < few['placement_error']


MAP_FEATS = ['AP peak (mV)', 'AP fast trough (mV)', 'AP upstroke (mV/ms)', 'Membrane time constant (ms)',
             'Latency (ms)']


def test_new_upload_features_in_references():
    assert all(f in MMS_DATA['upload_feats'] for f in MAP_FEATS)
    dandi = MMS_DATA['DANDI']['ephys']
    assert all(f in dandi.columns for f in MMS_DATA['upload_feats'] if f != 'Rebound APs (number)')
    visp = MMS_DATA['VISp_Viewer']['ephys']
    for f in MAP_FEATS[:4]:
        assert f in visp.columns and visp[f].notna().mean() > 0.9, f
    assert 'Peak V (long square) (millivolts)' not in visp.columns  # renamed
    # same units in both references
    for f in MAP_FEATS[:4]:
        ratio = dandi[f].median() / visp[f].median()
        assert 0.5 < ratio < 2, (f, ratio)


def test_map_feature_space():
    assert utils.make_map_space('CTKE_M1', ['AP width (ms)']) is None
    space = utils.make_map_space('DANDI', ['AP width (ms)', 'Sag ratio'])
    X = np.array([[0.5, 0.1], [1.0, 0.2], [2.0, 0.3], [-1.0, 0.4]])  # a transported value can be <= 0
    Z = space.fit(X[:3]).transform(X)
    assert np.isfinite(Z).all() and np.abs(Z).max() <= space.clip
    assert np.allclose(np.median(space._log(X[:3]), axis=0), space.scaler_.center_)  # robust, logged width
    assert 'log10 of AP width (ms)' in space.describe()


def test_full_ipfx_upload_places_well_in_map_space():
    from sklearn.impute import KNNImputer
    ephys, meta = MMS_DATA['DANDI']['ephys'], MMS_DATA['DANDI']['meta']
    xy = meta[['umap X', 'umap Y']].to_numpy()
    feats = [f for f in MMS_DATA['upload_feats'] if f in ephys.columns]
    X_units = KNNImputer().fit_transform(ephys[feats])
    space = utils.make_map_space('DANDI', feats).fit(X_units)
    check = utils.placement_reliability(space.transform(X_units), xy, n_sample=1000)
    assert check['neighbour_spread'] / check['random_pair'] < 0.15  # the app calls this "good"


DANDI_THRESHOLD_ALIASES = ['Threshold I (long square) (picoamps)', 'Threshold V (long square) (millivolts)']
DANDI_MAP_FEATS = ['Input resistance (MΩ)', 'Membrane time constant (ms)', 'Resting membrane potential (mV)',
                   'Sag ratio', 'AP threshold (mV)', 'AP peak (mV)', 'AP upstroke (mV/ms)', 'AP width (ms)',
                   'AP fast trough (mV)', 'F I curve slope', 'Latency (ms)']


def test_dandi_matches_its_own_features():
    # uploads mapped onto DANDI are matched against DANDI's features (not the CTKE-shaped list),
    # without the two Threshold columns that duplicate AP threshold / Rheobase
    dandi = MMS_DATA['DANDI']['ephys']
    feats = utils.ref_match_features('DANDI')
    assert sorted(feats) == sorted(c for c in dandi.columns if c not in DANDI_THRESHOLD_ALIASES)
    assert 'Rebound APs (number)' not in feats
    assert utils.ref_match_features('CTKE_M1') == MMS_DATA['upload_feats']
    every = utils.all_match_features(utils.REF_DATA_)
    assert set(MMS_DATA['upload_feats']) <= set(every) and set(feats) <= set(every)


def test_dandi_map_space_uses_map_features():
    common = utils.ref_match_features('DANDI')
    space = utils.make_map_space('DANDI', common)
    assert space.features == [f for f in common if f in DANDI_MAP_FEATS]
    assert sorted(space.features) == sorted(DANDI_MAP_FEATS) and space.missing == []
    X = np.abs(np.random.default_rng(0).normal(1, 0.2, (20, len(common))))
    assert space.fit(X).transform(X).shape == (20, len(DANDI_MAP_FEATS))
    assert '11 of 14 features' in space.describe()
    # a map feature the user lacks is reported; with none of them, every feature is used
    part = utils.make_map_space('DANDI', [f for f in common if f != 'Latency (ms)'])
    assert part.missing == ['Latency (ms)'] and 'Latency (ms)' in part.describe()
    other = utils.MapFeatureSpace(['Rebound APs (number)'], use=DANDI_MAP_FEATS)
    assert other.features == ['Rebound APs (number)']


def test_map_features_place_better_than_all_features():
    # measured on the reference itself: neighbours on the map's own features land closer to the
    # true map position than neighbours on every matched feature
    from sklearn.impute import KNNImputer
    ephys, meta = MMS_DATA['DANDI']['ephys'], MMS_DATA['DANDI']['meta']
    xy = meta[['umap X', 'umap Y']].to_numpy()
    feats = utils.ref_match_features('DANDI')
    X = KNNImputer().fit_transform(ephys[feats])
    map_space = utils.make_map_space('DANDI', feats).fit(X)
    cfg = MMS_DATA['ref_config']['DANDI']['map_space']
    all_space = utils.MapFeatureSpace(feats, log10=cfg['log10'], scaler=cfg['scaler'], clip=cfg['clip']).fit(X)
    on_map = utils.placement_reliability(map_space.transform(X), xy, n_sample=1000)
    on_all = utils.placement_reliability(all_space.transform(X), xy, n_sample=1000)
    assert on_map['placement_error'] < on_all['placement_error']
