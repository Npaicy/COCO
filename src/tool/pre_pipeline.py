"""
Single-file feature-extraction pipeline (replaces the previous
meta_info.py / column_data_distribution.py / get_column_stats.py / merge.py
scripts).

Key design point: each column is sampled exactly **once** per pipeline run.
That single sample feeds both the distribution-feature output and the
column-statistics output, eliminating the double ``ORDER BY RANDOM()`` cost
that the old four-script layout incurred.

Stages:
    1. meta     : build features/meta/metaInfo.pkl   (PGHelper-driven)
    2. samples  : per-database column sampling, writes
                  features/distribution/{db}.json    (distribution features)
                  features/dataset/{db}_column_statistics.json  (SQLGen stats)
    3. merge    : assindex.pkl / column.pkl / table.pkl

CLI (run from the project root):

    python ./src/tool/pre_pipeline.py                 # all stages (recommended)
    python ./src/tool/pre_pipeline.py meta            # metaInfo only
    python ./src/tool/pre_pipeline.py samples         # one sampling pass, both outputs
    python ./src/tool/pre_pipeline.py distribution    # samples but write only distribution
    python ./src/tool/pre_pipeline.py stats           # samples but write only column stats
    python ./src/tool/pre_pipeline.py merge           # final feature pickles
    python ./src/tool/pre_pipeline.py meta samples merge --databases imdb stats
"""
import os
import sys
import math
import json
import pickle
import random
import argparse
import collections
import datetime as dt

import numpy as np
import pandas as pd
import psycopg2
from scipy.optimize import curve_fit
from scipy.stats import median_abs_deviation
from sklearn.cluster import KMeans

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.GenConfig import GenConfig
from LCQO.pghelper import PGHelper
from util.util import load_schema_json
from SQLGen.Constant import Datatype


# ============================================================
# Common utilities
# ============================================================

class CustomEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars/arrays and the Datatype enum."""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Datatype):
            return str(obj)
        return super().default(obj)


def open_connection(dbname):
    """psycopg2 connection using GenConfig.db_config with `database` overridden."""
    config = {**GenConfig.db_config, 'database': dbname}
    return psycopg2.connect(
        database=config["database"],
        user=config["user"],
        password=config["password"],
        host=config.get("host", "localhost"),
        port=config.get("port", "5432"),
    )


def one_hot_transform(i, max_class):
    one_hot_data = np.zeros(max_class, dtype=np.int8)
    one_hot_data[i - 1] = 1
    return one_hot_data


def convert_to_datetime(d):
    """Coerce a sample value to a datetime; return None on failure."""
    try:
        if isinstance(d, dt.datetime):
            return d
        if isinstance(d, dt.date):
            return dt.datetime.combine(d, dt.time())
        if isinstance(d, dt.time):
            return dt.datetime.combine(dt.date(1970, 1, 1), d)
        if isinstance(d, str):
            try:
                return dt.datetime.fromisoformat(d)
            except Exception:
                from dateutil import parser
                return parser.parse(d)
        raise Exception(f"Unknown timestamp data type: {type(d)}")
    except Exception as e:
        print(f"Error converting to timestamp {d}: {e}")
        return None


# ============================================================
# Column-type introspection (single classify-once pass)
# ============================================================

TIMESTAMP_TYPES = {
    "timestamp without time zone",
    "timestamp with time zone",
    "date",
    "time without time zone",
}
CHARACTER_TYPES_BASE = {"character varying", "varchar", "character", "text"}
CHARACTER_TYPES_WITH_BYTEA = CHARACTER_TYPES_BASE | {"bytea"}
NUMERIC_TYPES = {
    "integer", "numeric", "smallint", "bigint",
    "double precision", "real", "decimal",
}


def get_all_tables(conn):
    """Table names in the 'public' schema."""
    cur = conn.cursor()
    cur.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'public';"
    )
    tables = [row[0] for row in cur.fetchall()]
    cur.close()
    return tables


def _check_is_timestamp(conn, table, column):
    """Return True if a sample of `column` parses as a datetime."""
    cur = conn.cursor()
    try:
        cur.execute(
            f'SELECT "{column}" FROM "{table}" '
            f'WHERE "{column}" IS NOT NULL LIMIT 100'
        )
        rows = cur.fetchall()
        if not rows:
            return False
        try:
            pd.to_datetime([row[0] for row in rows])
            return True
        except (ValueError, TypeError):
            return False
    except Exception as e:
        print(f"Error sampling data from {table}.{column}: {e}")
        return False
    finally:
        cur.close()


def classify_columns(conn, table, *, probe_text_for_timestamp=True):
    """
    Single-pass column classification.

    Returns a list of ``(col_name, kind_fast, kind_probed)`` for each column,
    where each ``kind`` is one of {'numeric', 'character', 'timestamp', None}.

    - ``kind_fast``  matches the original distribution-stage classifier
      (no text-as-timestamp probing, no 'bytea' bucket).
    - ``kind_probed`` matches the original stats-stage classifier
      (text and bytea columns are probed; values that parse as dates become
      'timestamp').

    A single information_schema query is issued per table; each text/bytea
    column is probed at most once even though both classifications are
    derived from the same call.
    """
    cur = conn.cursor()
    try:
        cur.execute(
            f"SELECT column_name, data_type FROM information_schema.columns "
            f"WHERE table_name = '{table}';"
        )
        rows = cur.fetchall()
    except Exception as e:
        print(f"Error retrieving columns for table {table}: {e}")
        return []
    finally:
        cur.close()

    out = []
    for col_name, col_type in rows:
        if col_type in TIMESTAMP_TYPES:
            out.append((col_name, 'timestamp', 'timestamp'))
        elif col_type in CHARACTER_TYPES_BASE:
            kind_probed = 'character'
            if probe_text_for_timestamp and _check_is_timestamp(conn, table, col_name):
                kind_probed = 'timestamp'
            out.append((col_name, 'character', kind_probed))
        elif col_type == 'bytea':
            # Original distribution path: 'bytea' was unrecognised and skipped.
            # Original stats path: 'bytea' was treated as character (and probed).
            kind_probed = 'character'
            if probe_text_for_timestamp and _check_is_timestamp(conn, table, col_name):
                kind_probed = 'timestamp'
            out.append((col_name, None, kind_probed))
        elif col_type in NUMERIC_TYPES:
            out.append((col_name, 'numeric', 'numeric'))
        else:
            print(f"Unknown column type: {col_type} for column {col_name}")
            out.append((col_name, None, None))
    return out


def get_columns_info(conn, table, probe_string_timestamps=True):
    """
    Backward-compatible wrapper.

    Returns ``(timestamp_columns, character_columns, numeric_columns)`` lists
    matching the old API. Internally re-uses ``classify_columns``.
    """
    timestamp_cols, character_cols, numeric_cols = [], [], []
    for col_name, kind_fast, kind_probed in classify_columns(
        conn, table, probe_text_for_timestamp=probe_string_timestamps,
    ):
        kind = kind_probed if probe_string_timestamps else kind_fast
        if kind == 'timestamp':
            timestamp_cols.append(col_name)
        elif kind == 'character':
            character_cols.append(col_name)
        elif kind == 'numeric':
            numeric_cols.append(col_name)
    return timestamp_cols, character_cols, numeric_cols


# ============================================================
# Sampling primitives (one query → one in-memory list reused everywhere)
# ============================================================

def _fetch_column_rows(conn, table, column, sample_size):
    """SELECT a random sample for one column; return raw values as a list."""
    cur = conn.cursor()
    try:
        cur.execute(
            f'SELECT "{column}" '
            f'FROM "{table}" '
            f'WHERE "{column}" IS NOT NULL '
            f'ORDER BY RANDOM() '
            f'LIMIT {sample_size}'
        )
        return [row[0] for row in cur.fetchall()]
    except Exception as e:
        print(f"Error sampling data from {table}.{column}: {e}")
        return []
    finally:
        cur.close()


# -------- Pure transforms over an already-fetched row list --------

def _value_counts(rows):
    """Plain {value: count} (Nones dropped)."""
    counts = {}
    for v in rows:
        if v is not None:
            counts[v] = counts.get(v, 0) + 1
    return counts


def _numeric_value_counts_from_rows(rows, table, column):
    """{float(v): count}; falls back to raw counts on conversion failure."""
    counts = _value_counts(rows)
    try:
        counts = {float(x): n for x, n in counts.items() if x is not None}
        print(f"Successfully sampled {len(counts)} numeric values from {table}.{column}")
    except Exception as e:
        print(f"Could not convert data to float for {table}.{column}: {e}")
    return counts


def _timestamp_value_counts_from_rows(rows, epoch=None):
    """{seconds_since_epoch: count}; values that don't parse are dropped."""
    if epoch is None:
        epoch = dt.datetime(1970, 1, 1)
    counts = {}
    for v in rows:
        if v is None:
            continue
        ts = convert_to_datetime(v)
        if ts is not None:
            counts[(ts - epoch).total_seconds()] = counts.get((ts - epoch).total_seconds(), 0) + 1
    return counts


def _build_sample_series(rows, datatype):
    """Wrap rows in a pandas Series with stats-stage type coercion."""
    series = pd.Series(rows)
    if datatype == 'numeric':
        series = pd.to_numeric(series, errors='coerce')
    elif datatype == 'timestamp':
        series = series.astype(str)
    return series


# -------- Public 'fetch+transform' wrappers (kept for ad-hoc callers) --------

def fetch_value_counts(conn, table, column, sample_size=10_000_000):
    return _value_counts(_fetch_column_rows(conn, table, column, sample_size))


def fetch_sample_series(conn, table, column, datatype, sample_size=10_000_000):
    return _build_sample_series(
        _fetch_column_rows(conn, table, column, sample_size), datatype,
    )


def get_numeric_value_counts(conn, table, column, sample_size=10_000_000):
    return _numeric_value_counts_from_rows(
        _fetch_column_rows(conn, table, column, sample_size), table, column,
    )


def get_character_value_counts(conn, table, column, sample_size=1000):
    counts = _value_counts(_fetch_column_rows(conn, table, column, sample_size))
    print(f"Successfully sampled {len(counts)} character values from {table}.{column}")
    return counts


def get_timestamp_value_counts(conn, table, column, sample_size=1000):
    counts = _timestamp_value_counts_from_rows(
        _fetch_column_rows(conn, table, column, sample_size),
    )
    print(f"Successfully sampled {len(counts)} timestamp values from {table}.{column}")
    return counts


# ============================================================
# Distribution feature extraction (operates on value_counts dicts)
# ============================================================

def _safe_fit(func, xdata, ydata, p0):
    """Fit ``func`` to (xdata, ydata) and return clipped R^2, or 0 on failure."""
    try:
        popt, _ = curve_fit(func, xdata, ydata, p0=p0, maxfev=2000)
        y_pred = func(xdata, *popt)
        ss_res = np.sum((ydata - y_pred) ** 2)
        ss_tot = np.sum((ydata - np.mean(ydata)) ** 2)
        return max(0.0, min(1.0, 1 - ss_res / (ss_tot + 1e-10)))
    except Exception:
        return 0.0


def get_bin_distribution_features(values, normalize_method='zscore'):
    """6-element feature vector summarising the distribution of `values`."""
    if len(values) < 2:
        return [0.0] * 6

    raw_values = np.asarray(values, dtype=np.float64)
    raw_mean = raw_values.mean()
    raw_std = raw_values.std()
    if raw_std == 0:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 1]

    median = np.median(raw_values)
    mad = median_abs_deviation(raw_values, scale='normal')
    dispersion = mad / median if median != 0 else 0.0

    valid_normalization = True
    if normalize_method == 'zscore':
        if raw_std > 1e-8:
            values = (raw_values - raw_mean) / raw_std
        else:
            valid_normalization = False
    elif normalize_method == 'minmax':
        data_range = np.ptp(raw_values)
        if data_range > 1e-8:
            values = (raw_values - raw_values.min()) / data_range
        else:
            valid_normalization = False
    elif normalize_method == 'log':
        if raw_values.min() >= 0:
            values = np.log1p(raw_values)
        else:
            valid_normalization = False
    else:
        valid_normalization = False

    if not valid_normalization:
        values = raw_values

    n_bins = int(np.ceil(np.log2(len(values)) + 1)) if len(values) > 0 else 1
    hist, bin_edges = np.histogram(values, bins=n_bins, density=True)
    hist = hist / (hist.sum() + 1e-10)

    nonzero_hist = hist[hist > 1e-10]
    if len(nonzero_hist) < 2:
        uniformity = 1.0
    else:
        entropy = -np.sum(nonzero_hist * np.log2(nonzero_hist))
        max_entropy = np.log2(len(nonzero_hist))
        uniformity = entropy / max_entropy if max_entropy > 0 else 1.0

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    gauss_r2 = _safe_fit(
        lambda x, a, b: a * np.exp(-(x - b) ** 2 / 0.1),
        bin_centers, hist, p0=[1.0, 0.5],
    )
    power_r2 = _safe_fit(
        lambda x, a: a * np.power(np.clip(x, 1e-5, None), -2),
        bin_centers, hist, p0=[1.0],
    )

    if valid_normalization:
        std_safe = np.std(values) + 1e-10
        normed = (values - np.mean(values)) / std_safe
        skew = np.mean(normed ** 3)
        kurt = np.mean(normed ** 4) - 3
    else:
        skew = 0.0
        kurt = 0.0

    skew_norm = 1 / (1 + np.exp(-abs(skew)))
    kurt_norm = 1 / (1 + np.exp(-abs(kurt)))
    fit_quality = max(gauss_r2, power_r2)
    if gauss_r2 == 0 and power_r2 == 0:
        dist_type = 0
    elif gauss_r2 > power_r2:
        dist_type = 1
    elif gauss_r2 < power_r2:
        dist_type = 2
    else:
        dist_type = 3

    return [
        round(uniformity, 4),
        round(dispersion, 4),
        round(skew_norm, 4),
        round(kurt_norm, 4),
        round(fit_quality, 4),
        dist_type,
    ]


def get_data_features_with_boundaries(value_counts, N_split, isString=False):
    """
    Split value_counts into ``N_split`` bins of approximately equal weight
    (keeping equal values together) and return per-bin feature vectors plus
    bin boundaries.
    """
    if not value_counts:
        return [[0.0] * 6] * N_split, [[]] * N_split

    if isString:
        unique_values = list(dict(sorted(value_counts.items(), key=lambda item: item[1])).keys())
    else:
        unique_values = sorted(value_counts.keys())

    total_points = sum(value_counts.values())
    bins, bin_boundaries = [], []
    current_bin, current_count = [], 0
    remaining_bins = N_split
    remaining_points = total_points

    for index, val in enumerate(unique_values):
        count = value_counts[val]
        if remaining_bins > 1:
            target = remaining_points / remaining_bins
            if current_bin and current_count + count > target:
                remaining_bins -= 1
                remaining_points -= current_count
                bins.append(current_bin)
                if isString:
                    bin_boundaries.append(
                        [unique_values[current_bin[0]], unique_values[current_bin[-1]]]
                    )
                else:
                    bin_boundaries.append([current_bin[0], current_bin[-1]])
                current_bin, current_count = [], 0
        if isString:
            current_bin.extend([index] * count)
        else:
            current_bin.extend([val] * count)
        current_count += count

    if current_bin:
        bins.append(current_bin)
        if isString:
            bin_boundaries.append(
                [unique_values[current_bin[0]], unique_values[current_bin[-1]]]
            )
        else:
            bin_boundaries.append([current_bin[0], current_bin[-1]])

    data_features = [get_bin_distribution_features(b) for b in bins]
    while len(data_features) < N_split:
        data_features.append([0.0] * 6)
        bin_boundaries.append([])

    return data_features, bin_boundaries


# ============================================================
# Column statistics (operates on a pd.Series)
# ============================================================

def get_sample_for_generate(samples, N_split, max_sample_size, mode, min_occurance=1):
    """
    Bin ``samples`` into ``N_split`` groups according to ``mode`` and return a
    list-of-lists, sub-sampled if the total exceeds ``max_sample_size``.
    """
    if len(samples) == 0:
        return []
    samples_per_bin = max_sample_size // N_split

    if mode == 'sort_by_value':
        unique_samples = pd.Series(samples.unique())
        sorted_samples = unique_samples.sort_values()
        n = len(sorted_samples)
        if n <= N_split:
            return sorted_samples.tolist()

        bin_size = n // N_split
        too_large = n > max_sample_size
        result = []
        for i in range(N_split):
            start = i * bin_size
            end = (i + 1) * bin_size if i < N_split - 1 else n
            bin_samples = sorted_samples.iloc[start:end]
            if too_large:
                if len(bin_samples) > samples_per_bin:
                    bin_samples = bin_samples.sample(samples_per_bin)
                result.append(bin_samples.sort_values().tolist())
            else:
                result.append(bin_samples.tolist())
        return result

    if mode == 'sort_by_occurance':
        vc = samples.value_counts(ascending=True)
        vc = vc[vc > min_occurance]
        all_result = vc.index.tolist()
        n = len(all_result)
        if n <= N_split:
            return all_result

        bin_size = n // N_split
        too_large = n > max_sample_size
        result = []
        for i in range(N_split):
            start = i * bin_size
            end = (i + 1) * bin_size if i < N_split - 1 else n
            bin_values = all_result[start:end]
            if too_large and len(bin_values) > samples_per_bin:
                bin_values = random.sample(bin_values, samples_per_bin)
            result.append(bin_values)
        return result

    return []


def get_freq_words(samples, min_word_length=3):
    """Frequent LIKE-style word fragments extracted from a string Series."""
    if len(samples) == 0:
        return pd.Series([])

    string_samples = samples[samples.apply(lambda x: isinstance(x, str))]
    if len(string_samples) == 0:
        return pd.Series([])

    possible_words = []
    try:
        for text in string_samples:
            words = text.split()
            n_words = len(words)
            if n_words > 1:
                last_idx = n_words - 1
                for i, word in enumerate(words):
                    if len(word) >= min_word_length:
                        if i == 0:
                            possible_words.append(word + '%')
                        elif i == last_idx:
                            possible_words.append('%' + word)
                        else:
                            possible_words.append('%' + word)
                            possible_words.append(word + '%')
                            possible_words.append('%' + word + '%')
            else:
                current_type = None
                current_word = ""
                last_pos = 0
                len_text = len(text)
                for current_pos, char in enumerate(text):
                    if char.isalpha():
                        char_type = "alpha"
                    elif char.isdigit():
                        char_type = "digit"
                    else:
                        char_type = "special"
                    if char == "'":
                        char = "\\'"
                    if current_type is None:
                        current_type = char_type
                        current_word = char
                    elif char_type != current_type:
                        if len(current_word) >= min_word_length:
                            if last_pos == 0 and last_pos + len(current_word) != len_text:
                                possible_words.append(current_word + '%')
                            elif last_pos == 0 and last_pos + len(current_word) == len_text:
                                pass
                            elif last_pos != 0 and last_pos + len(current_word) == len_text:
                                possible_words.append('%' + current_word)
                            else:
                                possible_words.append('%' + current_word + '%')
                        last_pos = current_pos
                        current_type = char_type
                        current_word = char
                    else:
                        current_word += char
                if len(current_word) >= min_word_length and last_pos != 0:
                    possible_words.append('%' + current_word)
        return pd.Series(possible_words)
    except Exception:
        return pd.Series([])


def _compute_column_stats(samples, num_unique, kind_probed, *,
                          N_split, max_sample_size, categorical_threshold):
    """
    Build one column's stats dict from an already-sampled ``pd.Series``.

    The dispatch on ``samples.dtype`` mirrors the original
    ``generate_column_stats`` logic exactly.
    """
    stats = {}
    if len(samples) == 0:
        stats['datatype'] = Datatype.NULL
    elif samples.dtype == float:
        sd = get_sample_for_generate(samples, N_split, max_sample_size, mode='sort_by_value')
        stats.update(
            datatype=Datatype.FLOAT,
            max=samples.max(),
            min=samples.min(),
            mean=samples.mean(),
            sample_data=sd,
        )
    elif samples.dtype == int:
        sd = get_sample_for_generate(samples, N_split, max_sample_size, mode='sort_by_value')
        stats.update(
            datatype=Datatype.INT,
            max=samples.max(),
            min=samples.min(),
            mean=samples.mean(),
            sample_data=sd,
        )
    elif samples.dtype == object:
        if kind_probed == 'timestamp':
            stats['datatype'] = Datatype.DATETIME
        elif num_unique > categorical_threshold:
            stats['datatype'] = Datatype.MISC
        else:
            stats['datatype'] = Datatype.CATEGORICAL

        freq_words = get_freq_words(samples, min_word_length=3)
        freq_words = get_sample_for_generate(
            freq_words, N_split, max_sample_size, mode='sort_by_occurance',
        )
        sd = get_sample_for_generate(
            samples, N_split, max_sample_size, mode='sort_by_occurance',
        )
        stats.update(sample_data=sd, freq_words=freq_words)
    return stats


# ============================================================
# Truly-fused per-database driver
# ============================================================

def process_database_features(dbname, db_meta, *,
                              sample_size=1_000_000,
                              N_split=10,
                              max_sample_size=10_000,
                              categorical_threshold=10_000,
                              do_distribution=True,
                              do_stats=True):
    """
    Single-pass per-database feature extraction.

    For every column in the database we open the sampling cursor exactly
    once and reuse the returned rows for both the distribution-feature
    computation and the column-statistics computation. The two outputs land
    in the same files the original two scripts produced:

        ``GenConfig.distribution_dir/{dbname}.json``
        ``GenConfig.column_stats_dir/{dbname}_column_statistics.json``

    Args:
        dbname:                 database name
        db_meta:                metaInfo[dbname] (must contain 'tableAttr' and
                                'colAttr'); only required when do_stats=True
        sample_size:            LIMIT for the per-column SELECT
        N_split:                bins for distribution + sample-data output
        max_sample_size:        max sample rows per stats column
        categorical_threshold:  num_unique cutoff for MISC vs CATEGORICAL
        do_distribution:        skip distribution output if False
        do_stats:               skip stats output if False
    """
    distribution_path = os.path.join(GenConfig.distribution_dir, f'{dbname}.json')
    stats_path = os.path.join(GenConfig.column_stats_dir, f'{dbname}_column_statistics.json')

    # Match the original "skip if exists" semantic — only the distribution
    # output had it; stats was always recomputed.
    if do_distribution and os.path.exists(distribution_path):
        print(f"Column distribution data already exists for {dbname}; skipping that output.")
        do_distribution = False
    if not (do_distribution or do_stats):
        return None

    os.makedirs(GenConfig.distribution_dir, exist_ok=True)
    os.makedirs(GenConfig.column_stats_dir, exist_ok=True)

    print(f"Processing database: {dbname}")
    try:
        conn = open_connection(dbname)
    except Exception as e:
        print(f"Error connecting to database {dbname}: {e}")
        raise

    try:
        meta_tables = set((db_meta or {}).get('tableAttr', {}).keys())
        public_tables = set(get_all_tables(conn))
        all_tables = sorted(meta_tables | public_tables)

        if not all_tables:
            print(f"No tables found in database {dbname}")
            raise Exception(f"No tables found in database {dbname}")

        empty_features = [[0] * 6] * N_split
        empty_bounds = [[]] * N_split
        epoch = dt.datetime(1970, 1, 1)

        dist_out = {"features": {}, "boundaries": {}}
        stats_out = {}

        for table in all_tables:
            table_in_meta = table in meta_tables
            table_in_public = table in public_tables

            cols = classify_columns(
                conn, table,
                # Only probe text columns when stats is going to consume the
                # probed kind. Saves a pile of LIMIT-100 queries when running
                # distribution-only mode.
                probe_text_for_timestamp=do_stats,
            )
            if not cols:
                continue

            # Match original logging.
            print(f"Processing table: {table}")
            print(f"Numeric columns: {[c for c, kf, _ in cols if kf == 'numeric']}")
            print(f"Character columns: {[c for c, kf, _ in cols if kf == 'character']}")
            print(f"Timestamp columns: {[c for c, kf, _ in cols if kf == 'timestamp']}")

            stats_out_table = {}
            for col_name, kind_fast, kind_probed in cols:
                want_dist_col = (
                    do_distribution and table_in_meta and (kind_fast is not None)
                )
                want_stats_col = (
                    do_stats and table_in_public and (kind_probed is not None)
                    and f'{table}.{col_name}' in (db_meta.get('colAttr', {}) if db_meta else {})
                )
                if not (want_dist_col or want_stats_col):
                    continue

                # ===== ONE sample of the column, reused below =====
                raw_rows = _fetch_column_rows(conn, table, col_name, sample_size)

                # ----- Distribution-feature output -----
                if want_dist_col:
                    key = f"{dbname}.{table}.{col_name}"
                    print(f"Processing {kind_fast} column: {key}")
                    if kind_fast == 'numeric':
                        vc = _numeric_value_counts_from_rows(raw_rows, table, col_name)
                        is_string = False
                    elif kind_fast == 'character':
                        vc = _value_counts(raw_rows)
                        print(f"Successfully sampled {len(vc)} character values "
                              f"from {table}.{col_name}")
                        is_string = True
                    else:  # 'timestamp'
                        vc = _timestamp_value_counts_from_rows(raw_rows, epoch)
                        print(f"Successfully sampled {len(vc)} timestamp values "
                              f"from {table}.{col_name}")
                        is_string = False

                    if not vc:
                        print(f"No {kind_fast} data for {key}")
                        dist_out["features"][key] = empty_features
                        dist_out["boundaries"][key] = empty_bounds
                    else:
                        feats, bounds = get_data_features_with_boundaries(
                            vc, N_split, isString=is_string,
                        )
                        dist_out["features"][key] = feats
                        dist_out["boundaries"][key] = bounds
                        print(f"Computed {kind_fast} features for {key} "
                              f"with {len(bounds)} bins")

                # ----- Column-statistics output -----
                if want_stats_col:
                    table_size = db_meta['tableAttr'][table]['table_size_ori']
                    col_meta = db_meta['colAttr'][f'{table}.{col_name}']
                    nan_ratio = col_meta['null_frac_ori']
                    n_distinct = col_meta['n_distinct_ori']
                    num_unique = round(n_distinct * table_size)
                    print(f"Processing table: {table}, column: {col_name}, "
                          f"num_unique: {num_unique}, n_distinct: {n_distinct}, "
                          f"table_size: {table_size}")

                    series = _build_sample_series(raw_rows, kind_probed)
                    stats = dict(nan_ratio=nan_ratio,
                                 n_distinct=n_distinct,
                                 num_unique=num_unique)
                    stats.update(_compute_column_stats(
                        series, num_unique, kind_probed,
                        N_split=N_split,
                        max_sample_size=max_sample_size,
                        categorical_threshold=categorical_threshold,
                    ))
                    stats_out_table[col_name] = stats

            if stats_out_table:
                stats_out[table] = stats_out_table
    finally:
        conn.close()

    if do_distribution:
        with open(distribution_path, "w") as f:
            json.dump(dist_out, f, indent=4)
        print(f"Column distribution data saved to {distribution_path}")

    if do_stats:
        with open(stats_path, 'w') as f:
            json.dump(stats_out, f, cls=CustomEncoder)
        print(f"Column statistics saved to {stats_path}")


# ============================================================
# Database meta-information
# ============================================================

def get_meta_info(database_names, accuracy_mode=True):
    """Build the cross-database metaInfo dict and normalise scalar fields."""
    if os.path.exists(GenConfig.meta_info_path):
        old_metaInfo = pickle.load(open(GenConfig.meta_info_path, 'rb'))
    else:
        old_metaInfo = {}
    pg_helper = PGHelper(GenConfig.db_config)
    metaInfo = {db_name: {} for db_name in database_names}

    for db_name in database_names:
        print(db_name, flush=True)
        schema = load_schema_json(db_name)
        pg_helper.reconnect(db_name)
        metaInfo[db_name] = pg_helper.get_statistics(
            old_metaInfo[db_name] if db_name in old_metaInfo else None,
            accuracy_mode=accuracy_mode,
        )
        columnType = pg_helper.get_column_type()
        for col_name, col_type in columnType.items():
            if col_type in {'smallint', 'integer', 'bigint',
                            'smallserial', 'serial', 'bigserial'}:
                metaInfo[db_name]['colAttr'][col_name]['colDtype'] = 1
            elif col_type in {'decimal', 'numeric', 'real', 'double precision'}:
                metaInfo[db_name]['colAttr'][col_name]['colDtype'] = 2
            else:
                metaInfo[db_name]['colAttr'][col_name]['colDtype'] = 3

        possible_joins = collections.defaultdict(list)
        for table_l, column_l, table_r, column_r in schema.relationships:
            if isinstance(column_l, list) and isinstance(column_r, list):
                for cl, cr in zip(column_l, column_r):
                    possible_joins[f'{table_l}.{cl}'].append(f'{table_r}.{cr}')
                    possible_joins[f'{table_r}.{cr}'].append(f'{table_l}.{cl}')
            else:
                possible_joins[f'{table_l}.{column_l}'].append(f'{table_r}.{column_r}')
                possible_joins[f'{table_r}.{column_r}'].append(f'{table_l}.{column_l}')
        for col_name in metaInfo[db_name]['colAttr']:
            metaInfo[db_name]['colAttr'][col_name]['join_num'] = len(
                possible_joins.get(col_name, [])
            )

    # post processing: collect maxima
    max_avg_width = 0
    max_table_size = 0
    max_num_columns = 0
    max_num_indexes = 0
    max_join_num_per_col = 0
    for db_name in database_names:
        for col_info in metaInfo[db_name]['colAttr'].values():
            max_avg_width = max(max_avg_width, math.log2(col_info['avg_width'] + 1))
            max_join_num_per_col = max(max_join_num_per_col, col_info['join_num'])
        for table_info in metaInfo[db_name]['tableAttr'].values():
            max_table_size = max(max_table_size, table_info['table_size_ori'])
            max_num_columns = max(max_num_columns, table_info['num_columns'])
            max_num_indexes = max(max_num_indexes, table_info['num_indexes'])

    log_max_table = math.log10(max_table_size + 1)
    for db_name in database_names:
        for col_info in metaInfo[db_name]['colAttr'].values():
            norm_avg_width = math.log2(col_info['avg_width'] + 1) / max_avg_width
            if norm_avg_width > 0.5:
                col_info['avg_width'] = 3
            elif norm_avg_width < 0.25:
                col_info['avg_width'] = 1
            else:
                col_info['avg_width'] = 2
            col_info['join_num'] = col_info['join_num'] / max_join_num_per_col
        for table_info in metaInfo[db_name]['tableAttr'].values():
            table_info['table_size'] = math.log10(table_info['table_size_ori'] + 1) / log_max_table
            table_info['num_columns'] = table_info['num_columns'] / max_num_columns
            table_info['num_indexes'] = table_info['num_indexes'] / max_num_indexes

    pg_helper.close()
    return metaInfo


# ============================================================
# Distribution clustering + final feature merge
# ============================================================

def classify_distribution(db_names):
    """Cluster per-column distribution feature vectors with KMeans (k=7)."""
    all_distribution = []
    for db_name in db_names:
        distribution_path = f'{GenConfig.distribution_dir}/{db_name}.json'
        if not os.path.exists(distribution_path):
            continue
        distribution = json.load(open(distribution_path, 'r'))
        if 'features' in distribution:
            for dist_feature in distribution['features'].values():
                all_distribution.append(dist_feature)

    if not all_distribution:
        print("No distribution data found.")
        return None

    flattened = np.array(all_distribution).reshape(len(all_distribution), -1)
    kmeans = KMeans(n_clusters=7, random_state=42, n_init=10)
    kmeans.fit(flattened)
    return kmeans


def get_additional_info(metaInfo):
    """Build assindex / column / table feature pickles from raw metaInfo."""
    distributionDir = GenConfig.distribution_dir
    kmeans = classify_distribution(GenConfig.databases)

    table = {'tableMeta': [[0, 0, 0]]}
    column = {'colDtype': [0], 'meta': [], 'distribution': [0]}
    assindex = {
        'column2idx':   {'NA': 0}, 'idx2column':   {'0': 'NA'},
        'table2idx':    {'NA': 0}, 'idx2table':    {'0': 'NA'},
        'database2idx': {'NA': 0}, 'idx2database': {'0': 'NA'},
    }

    for dbName in metaInfo.keys():
        if os.path.exists(f'{distributionDir}/{dbName}.json'):
            distribution = json.load(open(f'{distributionDir}/{dbName}.json', 'r'))
        else:
            print(f'{distributionDir}/{dbName}.json not found')
            distribution = {'features': {}}

        idx = len(assindex['database2idx'])
        assindex['database2idx'][dbName] = idx
        assindex['idx2database'][idx] = dbName

        table_attr = metaInfo[dbName]['tableAttr']
        col_attr = metaInfo[dbName]['colAttr']

        for tableName, tinfo in table_attr.items():
            idx = len(table['tableMeta'])
            table['tableMeta'].append([
                tinfo['table_size'],
                tinfo['num_columns'],
                tinfo['num_indexes'],
            ])
            assindex['table2idx'][f'{dbName}.{tableName}'] = idx
            assindex['idx2table'][idx] = f'{dbName}.{tableName}'

        for table_col, cinfo in col_attr.items():
            tableName, colName = table_col.split('.')
            tinfo = table_attr[tableName]
            idx = len(column['colDtype'])
            column['colDtype'].append(cinfo['colDtype'])
            column['meta'].append(np.concatenate([
                [tinfo['table_size'], tinfo['num_columns'], tinfo['num_indexes']],
                [cinfo['join_num']],
                one_hot_transform(cinfo['correlation'], 3),
                one_hot_transform(cinfo['avg_width'], 3),
                one_hot_transform(cinfo['n_distinct'], 3),
                one_hot_transform(cinfo['null_frac'], 3),
                one_hot_transform(cinfo['is_primary_key'], 2),
                one_hot_transform(cinfo['is_foreign_key'], 2),
                one_hot_transform(cinfo['has_index'], 2),
            ]))

            full_key = f'{dbName}.{tableName}.{colName}'
            if kmeans is not None and full_key in distribution['features']:
                feature_vec = np.array(distribution['features'][full_key]).reshape(1, -1)
                column['distribution'].append(int(kmeans.predict(feature_vec)[0]) + 1)
            else:
                column['distribution'].append(0)

            assindex['column2idx'][full_key] = idx
            assindex['idx2column'][idx] = full_key

    column['meta'] = np.array(
        [np.zeros(len(column['meta'][0]), dtype=np.int8)] + column['meta']
    )
    print(column['meta'][-1])
    print(len(column['meta']))

    pickle.dump(assindex, open(GenConfig.assindex_path, 'wb'))
    pickle.dump(column,   open(GenConfig.column_feature_path, 'wb'))
    pickle.dump(table,    open(GenConfig.table_feature_path,  'wb'))


# ============================================================
# Top-level orchestrators
# ============================================================

def run_meta_info():
    os.makedirs(os.path.dirname(GenConfig.meta_info_path), exist_ok=True)
    metaInfo = get_meta_info(GenConfig.databases, accuracy_mode=True)
    with open(GenConfig.meta_info_path, 'wb') as f:
        pickle.dump(metaInfo, f)
    return metaInfo


def run_per_db_processing(meta_info=None, *,
                          databases=None,
                          do_distribution=True,
                          do_stats=True,
                          sample_size=1_000_000):
    """One pass per column over the chosen databases, producing both outputs."""
    if not (do_distribution or do_stats):
        return
    if meta_info is None:
        meta_info = pickle.load(open(GenConfig.meta_info_path, 'rb'))
    if databases is None:
        databases = GenConfig.databases
    for dbname in databases:
        if dbname not in meta_info:
            print(f"[WARN] {dbname} missing from metaInfo; skipping.")
            continue
        process_database_features(
            dbname,
            meta_info[dbname],
            sample_size=sample_size,
            N_split=GenConfig.N_bins,
            do_distribution=do_distribution,
            do_stats=do_stats,
        )


def run_merge(meta_info=None):
    if meta_info is None:
        meta_info = pickle.load(open(GenConfig.meta_info_path, 'rb'))
    get_additional_info(meta_info)


# ============================================================
# CLI
# ============================================================

def _parse_cli(argv):
    parser = argparse.ArgumentParser(
        description="Single-file feature pipeline (replaces meta_info / "
                    "column_data_distribution / get_column_stats / merge).",
    )
    parser.add_argument(
        'stages', nargs='*', default=['all'],
        help="Stages to run (any of: all, meta, samples, distribution, "
             "stats, merge). Default: all.",
    )
    parser.add_argument(
        '--databases', nargs='+', default=None,
        help="Override GenConfig.databases for the samples/distribution/"
             "stats stages.",
    )
    parser.add_argument(
        '--sample-size', type=int, default=10_000_000,
        help="LIMIT for the per-column SELECT (default: 10,000,000).",
    )
    return parser.parse_args(argv)


def _dispatch(args):
    valid = {'all', 'meta', 'samples', 'distribution', 'stats', 'merge'}
    bad = [s for s in args.stages if s not in valid]
    if bad:
        raise SystemExit(f"Unknown stage(s) {bad}. Choose from {sorted(valid)}.")

    stages = set(args.stages)
    if 'all' in stages:
        stages = {'meta', 'samples', 'merge'}
    # Fuse split-output requests into one sampling pass when both are asked for.
    if {'distribution', 'stats'} <= stages:
        stages.discard('distribution')
        stages.discard('stats')
        stages.add('samples')

    meta = None
    if 'meta' in stages:
        meta = run_meta_info()
    if 'samples' in stages:
        run_per_db_processing(
            meta_info=meta,
            databases=args.databases,
            do_distribution=True,
            do_stats=True,
            sample_size=args.sample_size,
        )
    elif 'distribution' in stages:
        run_per_db_processing(
            meta_info=meta,
            databases=args.databases,
            do_distribution=True,
            do_stats=False,
            sample_size=args.sample_size,
        )
    elif 'stats' in stages:
        run_per_db_processing(
            meta_info=meta,
            databases=args.databases,
            do_distribution=False,
            do_stats=True,
            sample_size=args.sample_size,
        )
    if 'merge' in stages:
        run_merge(meta_info=meta)


if __name__ == "__main__":
    _dispatch(_parse_cli(sys.argv[1:]))
