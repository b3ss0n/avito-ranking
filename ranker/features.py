"""Per-query statistics, viewed listings and previous impressions."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd
import snowballstemmer
import torch

HISTORY = [
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_item_hours_since_view",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
RAW = ["pctr", "category", "price", "item_age_days", "location_id"] + HISTORY
TEXT = [
    "query_words",
    "title_words",
    "query_length",
    "title_length",
    "overlap_words",
    "query_coverage",
    "title_coverage",
    "prefix_coverage",
    "query_in_title",
    "numeric_matches",
    "numeric_unmatched",
    "title_redacted",
    "bigram_coverage",
]
WORDS = re.compile(r"[^\W_]+")


@lru_cache(maxsize=60000)
def tokenize(text):
    words = tuple(WORDS.findall(text.lower().replace("ё", "е").replace("[скрыто]", "")))
    return words, set(words), {word for word in words if any(c.isdigit() for c in word)}


def text_features(query, title):
    qw, qs, qn = tokenize(query)
    tw, ts, tn = tokenize(title)
    common = len(qs & ts)
    prefix = exact = np.nan
    if qw and tw:
        prefix = sum(
            word in ts
            or (
                len(word) >= 4
                and any(
                    len(other) >= 4
                    and other[: min(5, len(word), len(other))]
                    == word[: min(5, len(word), len(other))]
                    for other in ts
                )
            )
            for word in qs
        ) / len(qs)
        exact = " ".join(qw) in " ".join(tw)
    bigram = (
        len(set(zip(qw, qw[1:])) & set(zip(tw, tw[1:]))) / (len(qw) - 1)
        if len(qw) >= 2
        else np.nan
    )
    return (
        len(qw),
        len(tw),
        len(query),
        len(title),
        common,
        common / len(qs) if qs else np.nan,
        common / len(ts) if ts else np.nan,
        prefix,
        exact,
        len(qn & tn),
        len(qn - tn),
        "[скрыто]" in title,
        bigram,
    )


def build_features(path, labeled):
    parts, searches, items, titles = [], [], [], []
    columns = ["day", *RAW]
    dtypes = dict.fromkeys(RAW, "float32") | {
        "day": "int8",
        "search_id": str,
        "item_id": str,
    }
    if labeled:
        columns.append("target")
        dtypes["target"] = "int8"
    for batch in pd.read_csv(path, dtype=dtypes, chunksize=120000):
        if not all(
            batch[name].str.fullmatch(r"[0-9a-f]{24}").fillna(False).all()
            for name in ("search_id", "item_id")
        ):
            raise ValueError("Expected 24 lowercase hexadecimal digits per identifier")
        searches.append(batch.search_id.to_numpy(dtype="S24"))
        items.append(batch.item_id.to_numpy(dtype="S24"))
        title = batch.title.fillna("")
        titles.append(pd.util.hash_pandas_object(title, index=False).to_numpy())
        text = np.array(
            [text_features(q, t) for q, t in zip(batch["query"].fillna(""), title)],
            dtype=np.float32,
        )
        parts.append(
            pd.concat(
                [
                    batch[columns],
                    pd.DataFrame(text, columns=TEXT, index=batch.index),
                ],
                axis=1,
            )
        )
        if len(parts) % 4 == 0:
            print("prepared", batch.index[-1] + 1, flush=True)
    data = pd.concat(parts, ignore_index=True)
    del parts
    search, item, title = map(np.concatenate, (searches, items, titles))
    start = np.r_[True, search[1:] != search[:-1]]
    if len(np.unique(search[start])) != start.sum():
        raise ValueError("Rows for each search must be contiguous")
    if np.any(~start[1:] & (item[1:] <= item[:-1])):
        raise ValueError("Expected unique item IDs in lexical order within each search")
    group = start.cumsum(dtype=np.int32) - 1
    sizes = np.bincount(group)
    grouped = data.groupby(group, sort=False)
    if not (grouped.day.nunique() == 1).all():
        raise ValueError("Multiple days found in the same search")
    data["group_size"] = sizes[group].astype(np.float32)
    data["query_duplicate_title_fraction"] = (
        pd.Series(title).groupby([group, title], sort=False).transform("size")
        / sizes[group]
    ).astype(np.float32)
    for name in ("pctr", "price", "item_age_days", "query_coverage"):
        data[f"{name}_percentile"] = grouped[name].rank(pct=True).astype(np.float32)
    for name in ("pctr", "price"):
        median = grouped[name].transform("median")
        data[f"{name}_median"] = median
        data[f"{name}_vs_median"] = np.log(
            (data[name].clip(lower=0) + 1e-4) / (median.clip(lower=0) + 1e-4)
        )
    data["pctr_below_max"] = grouped.pctr.transform("max") - data.pctr
    data["location_share"] = (
        data.location_id.groupby([group, data.location_id], sort=False).transform(
            "size"
        )
        / sizes[group]
    ).astype(np.float32)
    data["group"] = group
    return data, search, item


def scaled(y, g):
    """Standardize predictions separately for each contiguous group ID."""
    mean = np.bincount(g, weights=y) / np.bincount(g)
    d = y - mean[g]
    return d / np.maximum(
        np.sqrt(np.bincount(g, weights=d * d) / np.bincount(g))[g], 1e-10
    )


STEMMER = snowballstemmer.stemmer("russian")
RUSSIAN = re.compile(r"[а-я]+")
ADDED = ["stem_query_coverage", "stem_bigram_coverage"]


@lru_cache(maxsize=60000)
def stem(token):
    return STEMMER.stemWord(token) if RUSSIAN.fullmatch(token) else token


@lru_cache(maxsize=60000)
def text_info(text):
    words = tokenize(text)[0]
    normalized = " ".join(words)
    stems = frozenset(map(stem, words))
    triples = frozenset(normalized[i : i + 3] for i in range(len(normalized) - 2))
    return normalized, stems, triples


def similarity(first, second):
    a, b = text_info(first), text_info(second)
    if not a[0] or not b[0]:
        return 0.0
    if a[0] == b[0]:
        return 1.0
    words = len(a[1] & b[1]) / len(a[1] | b[1])
    triples = 2 * len(a[2] & b[2]) / max(1, len(a[2]) + len(b[2]))

    return 0.65 * words + 0.35 * triples


def eligible_rows(frame):
    return frame.user_history_present.eq(1) & frame.user_item_views_7d.eq(0)


TITLE = ["title_similarity", "title_beyond_query"]
PRICE = ["price_similarity"]
COMBINED = TITLE + PRICE + ["same_card_title_price"]


def anchor_features(frame, source):
    seen = frame.user_item_views_7d.gt(0) & frame.user_history_present.eq(1)
    unseen = eligible_rows(frame)
    mixed = frame.group.isin(frame.loc[seen, "group"]) & frame.group.isin(
        frame.loc[unseen, "group"]
    )
    data = frame.loc[mixed, ["group", "price"]].copy()
    data["seen"] = seen.loc[mixed]
    data["unseen"] = unseen.loc[mixed]
    first = frame.drop_duplicates("group")
    needed = data.index.union(first.index)
    pieces = []
    for batch in pd.read_csv(source, usecols=["query", "title"], chunksize=180000):
        pieces.append(batch.loc[batch.index.intersection(needed)])
    raw = pd.concat(pieces).fillna("")
    np.testing.assert_array_equal(raw.index, needed)
    queries = (
        raw.loc[first.index, "query"]
        .str.lower()
        .str.replace("ё", "е")
        .str.split()
        .str.join(" ")
    )
    query_by_group = pd.Series(queries.to_numpy(), index=first.group)
    data["title"] = raw.loc[data.index, "title"]
    features = pd.DataFrame(np.nan, index=data.index[data.unseen], columns=COMBINED)
    for group, part in data.groupby("group", sort=False):
        anchors = list(
            part.loc[part.seen, ["title", "price"]].itertuples(index=False, name=None)
        )
        qwords = text_info(query_by_group.at[group])[1]
        for row in part.loc[part.unseen].itertuples():
            residual = text_info(row.title)[1] - qwords
            comparisons = []
            for title, price in anchors:
                sim = np.nan
                beyond = np.nan
                if text_info(row.title)[0] and text_info(title)[0]:
                    sim = similarity(row.title, title)
                    other = text_info(title)[1] - qwords
                    if residual or other:
                        beyond = len(residual & other) / len(residual | other)
                close = (
                    min(price, row.price) / max(price, row.price)
                    if price > 0 and row.price > 0
                    else np.nan
                )
                comparisons.append([sim, beyond, close, sim * close])
            features.loc[row.Index] = np.fmax.reduce(comparisons, axis=0)
    groups = frame.loc[features.index, "group"]
    coverage = (
        features.notna().groupby(frame.loc[features.index, "day"]).mean().T.to_dict()
    )
    # Centering first makes zero represent the average available candidate in the slate.
    features = (features - features.groupby(groups).transform("mean")).fillna(0)
    return features, mixed, query_by_group, coverage


def apply_adjustment(test, scores, weights, source):
    """Reorder only eligible unseen items, keeping the score at every other position."""
    features, mixed, _, _ = anchor_features(test, source)
    movable = (mixed & eligible_rows(test)).to_numpy()
    np.testing.assert_array_equal(np.flatnonzero(movable), features.index)
    updated = scores.copy()
    updated[movable] += features[COMBINED].to_numpy() @ weights[1:] / weights[0]
    assert np.isfinite(updated).all()
    group = test.group.to_numpy()
    row = np.arange(len(test))

    def order(values):
        return np.lexsort((row, -values, group))

    original, proposed = order(scores), order(updated)
    intended = original.copy()
    slots = movable[original]
    intended[slots] = proposed[movable[proposed]]
    np.testing.assert_array_equal(group[intended], group[original])
    np.testing.assert_array_equal(intended[~slots], original[~slots])
    # Keep the original score at each rank, assigning it to the new occupant.
    final = scores.copy()
    final[intended[slots]] = scores[original[slots]]
    actual = order(final)
    tied_groups = np.unique(group[actual[actual != intended]])
    counts = np.bincount(group)
    starts = np.r_[0, counts.cumsum()[:-1]]
    for g in tied_groups:
        assert mixed.iloc[starts[g]]
        block = intended[starts[g] : starts[g] + counts[g]]
        final[block] = -np.arange(counts[g], dtype=float)
    np.testing.assert_array_equal(order(final), intended)
    np.testing.assert_array_equal(final[~mixed], scores[~mixed])
    return final, intended, len(tied_groups)


@lru_cache(35000)
def shape(title):
    t = title.lower()
    return (
        len(re.findall("[A-ZА-ЯЁ]", title)),
        len(re.findall("[a-zа-яё]", title)),
        len(re.findall("[0-9]", title)),
        len(re.findall("[a-z]", t)),
        len(re.findall(r"[^\w\s]", t)),
        len(re.findall(r"[,/|+]", t)),
        int(
            bool(
                re.search(
                    r"\b(нов\w*|запечат\w*|гаранти\w*|достав\w*|наличи\w*|опт\w*|магазин\w*|рассроч\w*)\b",
                    t,
                )
            )
        ),
        int(
            bool(
                re.search(
                    r"\b(бу|б/у|идеальн\w*|состоян\w*|торг\w*|сво\w*|собствен\w*|хорош\w*|отличн\w*|продам|продаю)\b",
                    t,
                )
            )
        ),
        len(set(t)),
        int(title[:1].islower()),
        int(title[-1:].isdigit()),
    )


def add(a, x):
    g = a.group
    p = a.price
    log = np.log1p(p.clip(lower=0))
    u = a.price_vs_user_logcat_median_7d
    age = np.log1p(a.item_age_days)

    def norm(v):
        h = v.groupby(g, sort=False)
        return (v - h.transform("mean")) / (h.transform("std") + 0.00001)

    def ranks(v):
        return v.groupby(g, sort=False).rank(pct=True)

    for k in ["upper", "digits", "latin", "punct"]:
        x[k + "_frac"] = x[k] / (1 + a.title_length)
    x["round"] = sum(
        (p % m == 0).astype("f") for m in [5, 10, 50, 100, 500, 1000, 5000, 10000]
    )
    x["nines"] = ((p % 100 >= 90) | (p % 1000 >= 950) | (p % 10000 >= 9900)).astype("f")
    x["price_freq"] = p.groupby([g, p], sort=False).transform("size")
    x["price_dist"] = a.price_vs_median.abs()
    x["personal_dist"] = u.abs()
    x["personal_rank"] = ranks(u.abs())
    x["price_z"] = norm(log)
    x["age_z"] = norm(age)
    x["len_z"] = norm(a.title_length)
    x["pctr_z"] = norm(a.pctr)
    x["pctr_std"] = a.pctr.groupby(g, sort=False).transform("std")
    x["worst_gap"] = a.pctr - a.pctr.groupby(g, sort=False).transform("min")
    x["cat_share_rank"] = ranks(a.user_logcat_views_7d)
    x["cat_freq"] = p.groupby([g, a.user_logcat_views_7d], sort=False).transform("size")
    x["max_coverage_gap"] = (
        a.query_coverage.groupby(g, sort=False).transform("max") - a.query_coverage
    )
    x["prefix_rank"] = ranks(a.prefix_coverage)
    x["dup_price"] = p.groupby([g, p, a.title_length], sort=False).transform("size")
    return x.astype("f")


def inputs(a, x, r):
    z = pd.DataFrame(index=a.index)
    for k in [
        "pctr_percentile",
        "price_percentile",
        "item_age_days_percentile",
        "query_coverage_percentile",
        "query_coverage",
        "prefix_coverage",
        "query_in_title",
        "title_coverage",
        "bigram_coverage",
        "user_history_present",
        "user_logcat_view_share_7d",
    ]:
        z[k] = a[k].fillna(0) * 2 - 1
    for k in ["prefix_rank", "personal_rank", "cat_share_rank"]:
        z[k] = (x[k] - 0.5).fillna(0) * 2
    for k in ["pctr_z", "price_z", "age_z", "len_z"]:
        z[k] = x[k].fillna(0)
    z["pc"] = a.pctr * 8 - 1
    z["pmed"] = a.pctr_median * 8 - 1
    z["pratio"] = a.pctr_vs_median * 2
    z["pmx"] = a.pctr_below_max * 10
    z["pstd"] = x.pctr_std * 24
    z["p"] = np.log1p(a.price) / 2 - 4
    z["pr"] = a.price_vs_median
    z["ap"] = x.price_dist
    z["pu"] = a.price_vs_user_logcat_median_7d
    z["apu"] = x.personal_dist
    z["cp"] = np.exp(-2 * x.personal_dist) * 2
    z["age"] = np.log1p(a.item_age_days) / 2 - 2
    z["cnt"] = np.log1p(a.user_logcat_views_7d) / 2
    z["time"] = np.log1p(a.user_logcat_hours_since_view) / 2
    z["view"] = np.log1p(a.user_item_views_7d) * 3
    z["recent"] = np.exp(-a.user_item_hours_since_view / 48) * 2
    z["q"] = np.log1p(a.query_words)
    z["t"] = np.log1p(a.title_words)
    z["ql"] = a.query_length / 15
    z["tl"] = a.title_length / 25
    z["matched"] = a.numeric_matches
    z["unmatched"] = a.numeric_unmatched
    z["dup"] = np.log(a.query_duplicate_title_fraction * a.group_size)
    z["grp"] = a.group_size / 10 - 3.5
    z["rp"] = x["round"] / 2 - 1
    z["pf"] = np.log(x.price_freq)
    for k in [
        "first_equal",
        "nines",
        "store",
        "private",
        "upper_frac",
        "latin_frac",
        "digits_frac",
        "spare_num",
    ]:
        z[k] = x[k]
    z["punct"] = x.punct / 2
    z["digits"] = x.digits / 4
    z["unique"] = x.unique_chars / 15
    z["repeat"] = r.same_q * 2
    z["overlap"] = r.same_overlap / 20
    z["share"] = r.prior_share * 2
    z["seen"] = np.log1p(r.same_count)
    return a, torch.from_numpy(
        np.ascontiguousarray(z.fillna(0).clip(-4, 4).to_numpy("f"))
    )


def time_features(a, ids, query):
    """Infer prior impressions from age within day. Matching keys are only a proxy for identity."""
    df = a[
        ["day", "location_id", "user_views_7d", "group", "item_age_days", "pctr"]
    ].copy()
    df["item_id"] = ids
    df["q"] = query
    parts = []
    for _, z in df.groupby("day", sort=False):
        z = z.sort_values(["item_id", "item_age_days"])
        h = z.groupby(
            ["item_id", "location_id", "user_views_7d"], sort=False, dropna=False
        )
        prior = z.item_age_days > h.item_age_days.shift()
        f = pd.DataFrame(index=z.index)
        f["same_dt"] = ((z.item_age_days - h.item_age_days.shift()) * 86400).where(
            prior
        )
        item_dt = (
            z.item_age_days - z.groupby("item_id", sort=False).item_age_days.shift()
        ) * 86400
        f["item_dt"] = item_dt.where(item_dt > 0)
        f["same_diff"] = (z.pctr - h.pctr.shift()).where(prior)
        ranks = z.groupby("group", sort=False).pctr.rank(pct=True)
        f["same_past"] = (
            ranks.groupby(
                [z.item_id, z.location_id, z.user_views_7d], sort=False, dropna=False
            )
            .shift()
            .where(prior)
        )
        f["same_q"] = (prior & h.q.shift().eq(z.q)).astype("f")
        f["same_overlap"] = z.group.groupby(
            [z.group, h.group.shift().where(prior)]
        ).transform("size")
        f["same_count"] = h.item_age_days.rank(method="min") - 1
        f["prior_share"] = prior.groupby(z.group).transform("mean")
        parts.append(f.astype("f"))
    return pd.concat(parts).sort_index()


def neural_input(a, ids, source):
    parts = []
    qhash = []
    for sub in pd.read_csv(source, usecols=["query", "title"], chunksize=100000):
        qhash.append(
            pd.util.hash_pandas_object(
                sub["query"].fillna("").str.lower(), index=False
            ).values
        )
        X = []
        for q, t in zip(sub["query"].fillna(""), sub.title.fillna("")):
            qw, qs, qn = tokenize(q)
            tw, ts, tn = tokenize(t)
            X.append((*shape(t), len(tn - qn), int(qw[:1] == tw[:1])))
        parts.append(np.array(X, "f"))
    r = time_features(a, ids, np.concatenate(qhash))
    x = pd.DataFrame(
        np.vstack(parts),
        columns="upper lower digits latin punct separators store private unique_chars lowercase end_number spare_num first_equal".split(),
    )
    del parts
    x = add(a, x)
    return r, inputs(a, x, r)[1]
