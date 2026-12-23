"""
Match the columns of a user's feature table to the reference feature names.

Uploaded CSVs rarely use the reference column names verbatim (e.g. IPFX / Allen
Cell Types exports use ``ri``, ``vrest``, ``width`` ...). These helpers suggest a
column for each reference feature, plus a unit scale factor, so the app can show
an editable review table instead of demanding exact names.

Only pandas and the standard library are used, so this module is cheap to import
and test.
"""
import difflib
import re

import numpy as np
import pandas as pd

MATCH_MODES = ('auto', 'exact', 'manual')
NONE = 'None'  # placeholder for "no column matched" (what the app's selectbox shows)

# Aliases for each reference feature, in normalized form (see `normalize_name`), ordered by
# preference: when two columns both match an alias, the one matching the earlier alias wins
# (e.g. a sag *ratio* column beats a plain "sag" column, which is often a sag amplitude).
# Covers IPFX / Allen Cell Types names and common lab spellings (LP/SP = long/short pulse).
FEATURE_SYNONYMS = {
    'AP amplitude (mV)': ['ap_amplitude', 'ap_amp', 'spike_amplitude', 'height_tp', 'heighttp',
                          'http_lp', 'heighttp_lp', 'rheobase_heighttp', 'mean_heighttp', 'http',
                          'peak_height', 'ap_height', 'spike_height', 'amplitude'],
    'AP width (ms)': ['ap_width', 'spike_width', 'ap_half_width', 'ap_halfwidth', 'half_width',
                      'halfwidth', 'width_long_square', 'widtp_lp', 'widthtp_lp', 'rheobase_width',
                      'mean_width', 'widtp', 'widthtp', 'width_tp', 'fwhm', 'width'],
    'Input resistance (MΩ)': ['input_resistance', 'input_resistance_mohm', 'ri', 'rin', 'r_in',
                              'rin_ss', 'rinss', 'membrane_resistance', 'membrane_resist',
                              'averaged_membrane_resist', 'rinhd', 'rm'],
    'Rebound APs (number)': ['rebound_aps', 'rebound_spikes', 'n_rebound', 'rebound_ap_count',
                             'rebound_spike_count', 'rebound_spike_number'],
    'Resting membrane potential (mV)': ['resting_membrane_potential', 'resting_potential', 'vrest',
                                        'v_rest', 'rmp', 'averaged_rmp', 'mean_rmp', 'avg_rmp',
                                        'v_baseline', 'vm', 'v_m'],
    'Sag ratio': ['sag_ratio', 'sagrat', 'sag_rat', 'sagratio', 'sag_index', 'sag_fraction', 'sag'],
    'AP threshold (mV)': ['ap_threshold', 'ap_thresh', 'spike_threshold', 'threshold_v',
                          'threshold_v_long_square', 'threslp', 'thres_lp', 'threshold_lp',
                          'rheo_thres', 'rheobase_thres', 'mean_thres', 'vthresh', 'v_thresh',
                          'v_threshold', 'thres', 'thresh', 'threshold'],
    'Upstroke/downstroke ratio (long square)': ['upstroke_downstroke_ratio',
                                                'upstroke_downstroke_ratio_long_square',
                                                'peakstrkratlp', 'peak_strk_rat_lp',
                                                'peakstrokeratio', 'peak_stroke_ratio',
                                                'stroke_ratio', 'updown_ratio', 'up_down_ratio',
                                                'udr'],
    'F I curve slope': ['f_i_curve_slope', 'fi_curve_slope', 'fi_slope', 'fislope', 'fi_fit_slope',
                        'f_i_slope', 'gain'],
    'Rheobase (pA)': ['rheobase', 'rheobase_i', 'rheobase_current', 'threshold_i_long_square',
                      'threshold_i', 'rheo'],
    # absolute voltages of the first spike (IPFX peak_v / fast_trough_v), not amplitudes
    'AP peak (mV)': ['ap_peak', 'peak_v', 'peak_v_long_square', 'ap_1_peak_v', 'ap_peak_v',
                     'spike_peak', 'peak_voltage', 'ap_peak_voltage', 'overshoot', 'peak'],
    'AP fast trough (mV)': ['ap_fast_trough', 'fast_trough_v', 'fast_trough_v_long_square',
                            'ap_1_fast_trough_v', 'fast_trough', 'fast_trough_voltage',
                            'ap_trough', 'trough_v', 'trough'],
    'AP upstroke (mV/ms)': ['ap_upstroke', 'upstroke', 'upstroke_v', 'upstroke_long_square',
                            'ap_1_upstroke', 'max_upstroke', 'max_dvdt', 'dvdt_max', 'maxdvdt',
                            'max_rate_of_rise', 'ap_maximum_rate_of_rise_upstroke',
                            'ap_maximum_rate_of_rise', 'rate_of_rise'],
    'Membrane time constant (ms)': ['membrane_time_constant', 'time_constant', 'tau', 'tau_m',
                                    'taum', 'membrane_tau', 'tau_membrane', 'membrane_constant'],
    'Latency (ms)': ['latency', 'ap_latency', 'spike_latency', 'first_spike_latency',
                     'latency_long_square', 'rheobase_latency', 'latency_to_first_spike'],
}

# Aliases too generic to match as *part* of a longer column name.
_NO_CONTAINS = {'amplitude', 'width', 'threshold', 'thresh', 'thres', 'gain', 'rheo', 'http',
                'vm', 'v_m', 'ri', 'rin', 'r_in', 'rm',
                # 'upstroke' is part of the upstroke/downstroke ratio, 'peak' of 'peak_height' (an
                # amplitude), 'trough' of AHP columns; 'tau' and 'latency' have many variants
                'upstroke', 'peak', 'trough', 'tau', 'latency'}

# Unit spellings -> (dimension, factor to the SI base unit). Matched case-sensitively first
# (so 'MΩ' is mega, not milli), then lower-cased.
_UNITS = {
    's': ('time', 1.0), 'sec': ('time', 1.0), 'seconds': ('time', 1.0),
    'ms': ('time', 1e-3), 'msec': ('time', 1e-3), 'milliseconds': ('time', 1e-3),
    'us': ('time', 1e-6), 'µs': ('time', 1e-6), 'microseconds': ('time', 1e-6),
    'V': ('voltage', 1.0), 'volts': ('voltage', 1.0),
    'mV': ('voltage', 1e-3), 'mv': ('voltage', 1e-3), 'millivolts': ('voltage', 1e-3),
    'uV': ('voltage', 1e-6), 'µV': ('voltage', 1e-6), 'microvolts': ('voltage', 1e-6),
    'Ω': ('resistance', 1.0), 'ohm': ('resistance', 1.0), 'ohms': ('resistance', 1.0),
    'kΩ': ('resistance', 1e3), 'kohm': ('resistance', 1e3), 'kohms': ('resistance', 1e3),
    'MΩ': ('resistance', 1e6), 'Mohm': ('resistance', 1e6), 'MOhm': ('resistance', 1e6),
    'mohm': ('resistance', 1e6), 'megaohms': ('resistance', 1e6),  # in ephys "mohm" means mega
    'GΩ': ('resistance', 1e9), 'Gohm': ('resistance', 1e9), 'GOhm': ('resistance', 1e9),
    'gohm': ('resistance', 1e9), 'gigaohms': ('resistance', 1e9),
    'A': ('current', 1.0), 'amps': ('current', 1.0),
    'nA': ('current', 1e-9), 'na': ('current', 1e-9), 'nanoamps': ('current', 1e-9),
    'pA': ('current', 1e-12), 'pa': ('current', 1e-12), 'picoamps': ('current', 1e-12),
}
# Unit tokens trusted as a trailing name suffix (e.g. 'input_resistance_mohm'). Single letters
# are excluded on purpose: IPFX's 'peak_v' / 'threshold_v' are in mV, not volts.
_SUFFIX_UNITS = {'ms', 'msec', 'mv', 'mohm', 'gohm', 'kohm', 'pa', 'na', 'us'}
# Bare names whose units are known without a unit label (IPFX reports spike width in seconds).
_KNOWN_UNITS = {'width': 's', 'half_width': 's', 'halfwidth': 's'}

_BRACKETS = re.compile(r'[\(\[]([^\)\]]*)[\)\]]')


def _lookup_unit(token):
    token = token.strip()
    if token in _UNITS:
        return _UNITS[token]
    return _UNITS.get(token.lower())


def _raw_normalize(name):
    s = _BRACKETS.sub(' ', str(name))
    s = s.replace('Ω', 'ohm').replace('µ', 'u').lower()
    s = re.sub(r'[^a-z0-9]+', '_', s)
    return s.strip('_')


def normalize_name(name):
    """Lower-case *name*, drop bracketed units / unit suffixes and punctuation.

    >>> normalize_name('Input resistance (MΩ)')
    'input_resistance'
    >>> normalize_name('input_resistance_MOhm')
    'input_resistance'
    """
    s = _raw_normalize(name)
    parts = s.split('_')
    if len(parts) > 1 and parts[-1] in _SUFFIX_UNITS:
        s = '_'.join(parts[:-1])
    return s


def parse_unit(name):
    """Return the ``(dimension, si_factor)`` of the unit in a column name, or None."""
    for group in reversed(_BRACKETS.findall(str(name))):
        unit = _lookup_unit(group)
        if unit is not None:
            return unit
    parts = _raw_normalize(name).split('_')
    if len(parts) > 1 and parts[-1] in _SUFFIX_UNITS:
        return _lookup_unit(parts[-1])
    known = _KNOWN_UNITS.get(_raw_normalize(name))
    return _lookup_unit(known) if known else None


def _unit_scale(user_col, ref_feat):
    """Scale implied by the units in the two names, or None if they can't be compared."""
    user_unit, ref_unit = parse_unit(user_col), parse_unit(ref_feat)
    if user_unit is None or ref_unit is None or user_unit[0] != ref_unit[0]:
        return None
    return float(round(user_unit[1] / ref_unit[1], 12))


def suggest_unit_scale(user_col, ref_feat):
    """Factor to multiply *user_col* by so it is in *ref_feat*'s units (1.0 if unknown)."""
    scale = _unit_scale(user_col, ref_feat)
    return 1.0 if scale is None else scale


def suggest_data_scale(user_median, ref_median):
    """Guess a scale (a power of 1000, possibly negated) from typical values.

    Used when the column name carries no units, e.g. a spike width stored in seconds, an
    input resistance in GΩ, or a ratio stored with the opposite sign. A power of 1000 is
    only proposed when it brings the user's median more than 10x closer to the reference
    median, so ordinary biological differences are left alone. Returns 1.0 otherwise.
    """
    try:
        u, r = float(user_median), float(ref_median)
    except (TypeError, ValueError):
        return 1.0
    if not (np.isfinite(u) and np.isfinite(r)) or u == 0 or r == 0:
        return 1.0
    sign = -1.0 if u * r < 0 else 1.0
    dist = lambda k: abs(np.log10(abs(u) * k / abs(r)))
    best = min((1e3, 1.0, 1e-3), key=dist)
    if dist(1.0) - dist(best) <= 1:
        best = 1.0
    return sign * best


def _contains(name, alias):
    """True if *alias* appears as whole ``_``-separated tokens inside *name*."""
    n, a = name.split('_'), alias.split('_')
    return len(a) < len(n) and any(n[i:i + len(a)] == a for i in range(len(n) - len(a) + 1))


def _candidates(user_cols, ref_feats, mode):
    """Yield (confidence, method, ref_feat, user_col) for every plausible pairing.

    Confidence bands keep the kinds of evidence in order: exact (1.0) > normalized (0.95) >
    synonym (0.81-0.9, earlier aliases higher) > contains (0.71-0.8) > fuzzy (<=0.7).
    """
    norm_user = {c: normalize_name(c) for c in user_cols}
    for feat in ref_feats:
        norm_feat = normalize_name(feat)
        aliases = [norm_feat] + [a for a in FEATURE_SYNONYMS.get(feat, []) if a != norm_feat]
        for col in user_cols:
            if col == feat:
                yield 1.0, 'exact', feat, col
                continue
            if mode == 'exact':
                continue
            nc = norm_user[col]
            if not nc:
                continue
            if nc == norm_feat:
                yield 0.95, 'normalized', feat, col
            elif nc in aliases:
                yield round(max(0.9 - 0.004 * aliases.index(nc), 0.81), 3), 'synonym', feat, col
            else:
                hits = [i for i, a in enumerate(aliases) if a not in _NO_CONTAINS and _contains(nc, a)]
                if hits:
                    yield round(max(0.8 - 0.004 * hits[0], 0.71), 3), 'contains', feat, col
                    continue
                ratio = max(difflib.SequenceMatcher(None, nc, a).ratio() for a in aliases)
                if ratio >= 0.75:
                    yield round(ratio * 0.7, 2), 'fuzzy', feat, col


def suggest_feature_matches(user_cols, ref_feats, mode='auto', data=None, ref_medians=None):
    """Suggest which user column holds each reference feature.

    Parameters
    ----------
    user_cols : iterable of str
        Column names of the uploaded table.
    ref_feats : iterable of str
        Reference feature names (e.g. ``MMS_DATA['upload_feats']``).
    mode : {'auto', 'exact', 'manual'}
        ``'exact'`` only pairs identical names, ``'manual'`` suggests nothing, ``'auto'``
        also uses normalized names, IPFX-style synonyms, partial names and fuzzy matching.
    data : pandas.DataFrame, optional
        The uploaded table. When given, columns with no numeric values are never suggested,
        and (with *ref_medians*) a scale is guessed from the data when names carry no units.
        Not for exact names in a gigaseal atlas export (it has a ``feature_schema`` column):
        those are already in reference units, and a guess from a few cells can corrupt them
        (e.g. flip a sag ratio that really is negative).
    ref_medians : mapping, optional
        Typical (median) reference value for each feature, used for the data-based scale.

    Returns
    -------
    pandas.DataFrame
        One row per reference feature with columns ``reference_feature``, ``your_column``
        (``'None'`` if unmatched), ``method``, ``confidence``, ``scale`` and ``scale_from``
        (``'units'``, ``'data'`` or ``''`` when no rescaling is suggested). Each user column
        is used at most once (best-scoring pairs win).
    """
    if mode not in MATCH_MODES:
        raise ValueError(f"mode must be one of {MATCH_MODES}, got {mode!r}")
    user_cols, ref_feats = [str(c) for c in user_cols], list(ref_feats)
    numeric = {}
    if data is not None:
        data = data.rename(columns=str)
        for c in user_cols:
            if c in data.columns:
                col = data[c]
                col = col.iloc[:, 0] if isinstance(col, pd.DataFrame) else col  # duplicate names
                numeric[c] = pd.to_numeric(col, errors='coerce')
        user_cols = [c for c in user_cols if c not in numeric or numeric[c].notna().any()]
    chosen = {}
    if mode != 'manual':
        used_cols = set()
        for conf, method, feat, col in sorted(_candidates(user_cols, ref_feats, mode),
                                              key=lambda c: -c[0]):
            if feat in chosen or col in used_cols:
                continue
            chosen[feat] = (col, method, conf)
            used_cols.add(col)
    gigaseal_export = data is not None and 'feature_schema' in data.columns
    rows = []
    for feat in ref_feats:
        col, method, conf = chosen.get(feat, (NONE, 'none', 0.0))
        scale, scale_from = 1.0, ''
        if col != NONE:
            unit_scale = _unit_scale(col, feat)
            if unit_scale is not None:
                scale, scale_from = unit_scale, ('units' if unit_scale != 1 else '')
            elif gigaseal_export and method == 'exact':
                pass  # already in reference units
            elif col in numeric and ref_medians is not None and feat in ref_medians:
                scale = suggest_data_scale(numeric[col].median(), ref_medians[feat])
                scale_from = 'data' if scale != 1 else ''
        rows.append({'reference_feature': feat, 'your_column': col, 'method': method,
                     'confidence': conf, 'scale': scale, 'scale_from': scale_from})
    return pd.DataFrame(rows, columns=['reference_feature', 'your_column', 'method',
                                       'confidence', 'scale', 'scale_from'])


def _is_unmatched(col):
    return col is None or (isinstance(col, float) and np.isnan(col)) or str(col) in (NONE, '')


def mapped_rows(matches):
    """Rows of a matches table that actually point at a user column."""
    matches = pd.DataFrame(matches)
    return matches[~matches['your_column'].map(_is_unmatched)]


def duplicate_matches(matches):
    """User columns assigned to more than one reference feature."""
    cols = mapped_rows(matches)['your_column']
    return sorted(cols[cols.duplicated()].unique())


def apply_feature_matches(df, matches):
    """Split *df* into (ephys, meta) using a matches table.

    ``ephys`` has the reference feature names as columns, holding the matched user column
    multiplied by its ``scale`` (a blank scale counts as 1). ``meta`` holds every user
    column that was not matched. Raises ``ValueError`` if a user column is matched twice
    or does not exist in *df*.
    """
    dups = duplicate_matches(matches)
    if dups:
        raise ValueError(f"Columns matched to more than one feature: {dups}")
    rows = mapped_rows(matches)
    missing = sorted(set(rows['your_column']) - set(map(str, df.columns)))
    if missing:
        raise ValueError(f"Matched columns not found in the data: {missing}")
    df = df.rename(columns=str)
    ephys = pd.DataFrame(index=df.index)
    for _, row in rows.iterrows():
        scale = row.get('scale', 1.0)
        scale = 1.0 if scale is None or pd.isna(scale) else float(scale)
        ephys[row['reference_feature']] = pd.to_numeric(df[row['your_column']], errors='coerce') * scale
    meta = df.drop(columns=list(rows['your_column']))
    return ephys, meta
