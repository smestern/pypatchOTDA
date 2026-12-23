"""Checks for matching uploaded column names to the reference features."""
import numpy as np
import pandas as pd
import pytest

from patchOTDA.feature_matching import (
    apply_feature_matches,
    duplicate_matches,
    normalize_name,
    suggest_data_scale,
    suggest_feature_matches,
    suggest_unit_scale,
)

REF_FEATS = ['AP amplitude (mV)', 'AP width (ms)', 'Input resistance (MΩ)', 'Rebound APs (number)',
             'Resting membrane potential (mV)', 'Sag ratio', 'AP threshold (mV)',
             'Upstroke/downstroke ratio (long square)', 'F I curve slope', 'Rheobase (pA)']


def _as_dict(matches):
    return dict(zip(matches['reference_feature'], matches['your_column']))


def test_normalize_name_strips_units_and_punctuation():
    assert normalize_name('Input resistance (MΩ)') == 'input_resistance'
    assert normalize_name('input_resistance_MOhm') == 'input_resistance'
    assert normalize_name('Upstroke/downstroke ratio (long square)') == 'upstroke_downstroke_ratio'


def test_exact_names_match_with_full_confidence():
    m = suggest_feature_matches(REF_FEATS + ['cell_type'], REF_FEATS)
    assert (m['your_column'] == m['reference_feature']).all()
    assert (m['method'] == 'exact').all() and (m['confidence'] == 1.0).all()
    assert (m['scale'] == 1.0).all()


def test_ipfx_style_names_are_suggested():
    cols = ['ri', 'vrest', 'width', 'sag', 'threshold_v_long_square', 'upstroke_downstroke_ratio_long_square',
            'f_i_curve_slope', 'threshold_i_long_square', 'peak_height', 'rebound_spikes', 'tau']
    m = suggest_feature_matches(cols, REF_FEATS)
    got = _as_dict(m)
    assert got['Input resistance (MΩ)'] == 'ri'
    assert got['Resting membrane potential (mV)'] == 'vrest'
    assert got['Sag ratio'] == 'sag'
    assert got['AP width (ms)'] == 'width'
    assert got['Rheobase (pA)'] == 'threshold_i_long_square'
    assert 'tau' not in got.values()
    # IPFX reports spike width in seconds
    assert m.set_index('reference_feature').loc['AP width (ms)', 'scale'] == 1000


def test_case_and_unit_suffix_variants():
    got = _as_dict(suggest_feature_matches(['input_resistance_MOhm', 'Vrest', 'SAG RATIO'], REF_FEATS))
    assert got['Input resistance (MΩ)'] == 'input_resistance_MOhm'
    assert got['Resting membrane potential (mV)'] == 'Vrest'
    assert got['Sag ratio'] == 'SAG RATIO'


@pytest.mark.parametrize('user_col, ref_feat, expected', [
    ('AP width (s)', 'AP width (ms)', 1000),
    ('width', 'AP width (ms)', 1000),
    ('AP width (ms)', 'AP width (ms)', 1),
    ('Input resistance (GΩ)', 'Input resistance (MΩ)', 1000),
    ('rheobase (nA)', 'Rheobase (pA)', 1000),
    ('RMP (V)', 'Resting membrane potential (mV)', 1000),
    ('threshold_v', 'AP threshold (mV)', 1),  # IPFX voltages are already in mV
    ('Sag', 'Sag ratio', 1),
    ('AP width (mV)', 'AP width (ms)', 1),  # different dimension: leave alone
])
def test_unit_scale(user_col, ref_feat, expected):
    assert suggest_unit_scale(user_col, ref_feat) == pytest.approx(expected)


def test_each_user_column_used_once():
    # 'threshold' is a synonym only for AP threshold, but fuzzy matching must not reuse it elsewhere
    m = suggest_feature_matches(['threshold', 'sag'], REF_FEATS)
    used = m.loc[m['your_column'] != 'None', 'your_column']
    assert used.is_unique
    assert not duplicate_matches(m)


def test_modes():
    cols = ['ri', 'Sag ratio']
    exact = _as_dict(suggest_feature_matches(cols, REF_FEATS, mode='exact'))
    assert exact['Sag ratio'] == 'Sag ratio' and exact['Input resistance (MΩ)'] == 'None'
    manual = suggest_feature_matches(cols, REF_FEATS, mode='manual')
    assert (manual['your_column'] == 'None').all()
    with pytest.raises(ValueError):
        suggest_feature_matches(cols, REF_FEATS, mode='fuzzy')


def test_apply_feature_matches_scales_and_splits():
    df = pd.DataFrame({'width': [0.001, 0.002], 'ri': ['100', 'oops'], 'cell_type': ['a', 'b']},
                      index=['c1', 'c2'])
    m = suggest_feature_matches(df.columns, REF_FEATS)
    ephys, meta = apply_feature_matches(df, m)
    assert list(ephys.columns) == ['AP width (ms)', 'Input resistance (MΩ)']
    np.testing.assert_allclose(ephys['AP width (ms)'], [1.0, 2.0])
    assert ephys['Input resistance (MΩ)'].iloc[0] == 100 and np.isnan(ephys['Input resistance (MΩ)'].iloc[1])
    assert list(meta.columns) == ['cell_type']
    assert ephys.index.equals(df.index)


def test_preferred_synonym_wins():
    # a dedicated sag-ratio column beats a plain "sag" column (often a sag amplitude)
    got = _as_dict(suggest_feature_matches(['sag', 'sagRat'], REF_FEATS))
    assert got['Sag ratio'] == 'sagRat'
    got = _as_dict(suggest_feature_matches(['RinHD', 'RinSS'], REF_FEATS))
    assert got['Input resistance (MΩ)'] == 'RinSS'


def test_lab_spellings():
    cols = ['htTP_LP', 'widTP_LP', 'thresLP', 'peakStrkRatLP', 'fIslope', 'Rheo', 'Vrest']
    got = _as_dict(suggest_feature_matches(cols, REF_FEATS))
    assert got['AP amplitude (mV)'] == 'htTP_LP'
    assert got['AP width (ms)'] == 'widTP_LP'
    assert got['AP threshold (mV)'] == 'thresLP'
    assert got['Upstroke/downstroke ratio (long square)'] == 'peakStrkRatLP'
    assert got['F I curve slope'] == 'fIslope'


def test_contains_match_for_longer_names():
    m = suggest_feature_matches(['Averaged RMP', 'Sag Ratio 001', 'filename'], REF_FEATS)
    got = _as_dict(m)
    assert got['Resting membrane potential (mV)'] == 'Averaged RMP'
    assert got['Sag ratio'] == 'Sag Ratio 001'
    assert m.set_index('reference_feature').loc['Sag ratio', 'method'] == 'contains'


def test_empty_columns_are_skipped_when_data_given():
    df = pd.DataFrame({'RMP': [np.nan, np.nan], 'Vrest': [-70.0, -65.0], 'name': ['a', 'b']})
    got = _as_dict(suggest_feature_matches(df.columns, REF_FEATS, data=df))
    assert got['Resting membrane potential (mV)'] == 'Vrest'
    assert 'name' not in got.values()


@pytest.mark.parametrize('user_med, ref_med, expected', [
    (0.0012, 0.8, 1000),   # width in seconds
    (0.9, 180.0, 1000),    # input resistance in GΩ
    (-3.0, 2.4, -1),       # ratio stored with the opposite sign
    (300.0, 180.0, 1),     # ordinary biological difference: leave alone
    (1.08, 0.086, 1),      # within ~1 decade: leave alone
    (0.0, 1.0, 1),
    (np.nan, 1.0, 1),
])
def test_data_scale(user_med, ref_med, expected):
    assert suggest_data_scale(user_med, ref_med) == pytest.approx(expected)


def test_data_scale_only_without_unit_labels():
    df = pd.DataFrame({'spike_width': [0.001, 0.0012], 'Rheobase (nA)': [0.05, 0.06]})
    med = {'AP width (ms)': 0.8, 'Rheobase (pA)': 80.0}
    m = suggest_feature_matches(df.columns, REF_FEATS, data=df, ref_medians=med).set_index('reference_feature')
    assert m.loc['AP width (ms)', 'scale'] == 1000 and m.loc['AP width (ms)', 'scale_from'] == 'data'
    assert m.loc['Rheobase (pA)', 'scale'] == 1000 and m.loc['Rheobase (pA)', 'scale_from'] == 'units'
    assert (m['scale_from'] == '').sum() == len(REF_FEATS) - 2


def test_apply_feature_matches_blank_scale_and_duplicates():
    df = pd.DataFrame({'x': [1.0, 2.0]})
    m = pd.DataFrame({'reference_feature': ['Sag ratio', 'AP width (ms)'], 'your_column': ['x', None],
                      'scale': [np.nan, 1.0]})
    ephys, _ = apply_feature_matches(df, m)
    np.testing.assert_allclose(ephys['Sag ratio'], [1.0, 2.0])

    m.loc[1, 'your_column'] = 'x'
    assert duplicate_matches(m) == ['x']
    with pytest.raises(ValueError):
        apply_feature_matches(df, m)


def test_ipfx_names_for_map_features():
    feats = REF_FEATS + ['AP peak (mV)', 'AP fast trough (mV)', 'AP upstroke (mV/ms)',
                         'Membrane time constant (ms)', 'Latency (ms)']
    cols = ['peak_v_long_square', 'fast_trough_v_long_square', 'upstroke_long_square',
            'upstroke_downstroke_ratio_long_square', 'tau', 'latency', 'peak_height']
    data = pd.DataFrame({'peak_v_long_square': [30.0], 'fast_trough_v_long_square': [-50.0],
                         'upstroke_long_square': [250.0], 'upstroke_downstroke_ratio_long_square': [2.0],
                         'tau': [0.016], 'latency': [0.12], 'peak_height': [70.0]})
    ref_medians = {'Membrane time constant (ms)': 16.0, 'Latency (ms)': 110.0}
    m = suggest_feature_matches(cols, feats, data=data, ref_medians=ref_medians).set_index('reference_feature')
    got = m['your_column'].to_dict()
    assert got['AP peak (mV)'] == 'peak_v_long_square'
    assert got['AP fast trough (mV)'] == 'fast_trough_v_long_square'
    assert got['AP upstroke (mV/ms)'] == 'upstroke_long_square'
    assert got['Upstroke/downstroke ratio (long square)'] == 'upstroke_downstroke_ratio_long_square'
    assert got['AP amplitude (mV)'] == 'peak_height'
    assert got['Membrane time constant (ms)'] == 'tau' and m.loc['Membrane time constant (ms)', 'scale'] == 1000
    assert got['Latency (ms)'] == 'latency' and m.loc['Latency (ms)', 'scale'] == 1000


def test_generic_map_aliases_do_not_match_inside_other_names():
    m = _as_dict(suggest_feature_matches(['tau_slow_component', 'trough_to_peak_time'],
                                         ['Membrane time constant (ms)', 'AP fast trough (mV)', 'AP peak (mV)']))
    assert set(m.values()) == {'None'}


def test_gigaseal_export_is_not_rescaled():
    # a one-cell export whose sag ratio really is negative: its units are known, so nothing to guess
    ref_medians = {'Sag ratio': 0.1, 'F I curve slope': 0.1, 'AP width (ms)': 0.8}
    df = pd.DataFrame({'Sag ratio': [-0.05], 'F I curve slope': [1e-5], 'feature_schema': ['atlas_v1']})
    m = suggest_feature_matches(df.columns, REF_FEATS, data=df, ref_medians=ref_medians)
    assert (m['scale'] == 1).all() and (m['scale_from'] == '').all()
    # without the gigaseal marker the guess stays
    m = suggest_feature_matches(['Sag ratio'], REF_FEATS, data=df[['Sag ratio']], ref_medians=ref_medians)
    assert m.set_index('reference_feature').loc['Sag ratio', 'scale'] == -1
    # gigaseal's raw results have the marker too, but ipfx names and units: still guessed
    raw = pd.DataFrame({'spike_width': [0.0008], 'feature_schema': ['atlas_v1']})
    m = suggest_feature_matches(raw.columns, REF_FEATS, data=raw, ref_medians=ref_medians)
    assert m.set_index('reference_feature').loc['AP width (ms)', 'scale'] == 1000
