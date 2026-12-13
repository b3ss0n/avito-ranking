"""Neighbour, price, graph and lexical features within a search."""

import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
import torch


@lru_cache(45000)
def info(s):
    t = s.lower().replace("ё", "е").replace("[скрыто]", "")
    words = tuple(re.findall(r"[^\W_]+", t))
    prefix = {w[:4] for w in words}
    flat = "".join(words)
    chars = {flat[i : i + 3] for i in range(len(flat) - 2)}
    nums = set(re.findall(r"\d+", flat))
    return words, prefix, flat, chars, nums


def slate(a, r, q, t):
    """Compare each item with the query, its peers and previously viewed items."""
    g = a.group.to_numpy()
    idx = np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]
    price = np.log1p(a.price.to_numpy())
    age = a.item_age_days.to_numpy()
    p = a.pctr.to_numpy()
    h = a.user_item_views_7d.to_numpy()
    repeat = r.same_q.to_numpy()
    dest = np.empty((len(a), 25), "f")
    for start, end in zip(idx[:-1], idx[1:]):
        sl = slice(start, end)
        qw, qs, qflat, qc, qn = info(q[start])
        titles = [info(s) for s in t[sl]]
        tokens = [z[1] for z in titles]
        freq = Counter(w for ts in tokens for w in ts)
        n = end - start
        inv = {w: np.log((n + 1) / (freq[w] + 0.5)) for w in qs}
        denom = sum(inv.values()) + 1.0e-6
        pr = price[sl]
        age_diff = np.abs(age[sl, None] - age[sl])
        price_diff = np.abs(pr[:, None] - pr)
        near = np.exp(-price_diff)
        eye = np.arange(n)
        age_diff[eye, eye] = np.inf
        price_diff[eye, eye] = np.inf
        near[eye, eye] = 0
        sim = np.zeros((n, n), "f")
        seen = np.flatnonzero(h[sl] > 0)
        use = repeat[sl] > 0
        for i, (w, ts, flat, chars, nums) in enumerate(titles):
            cm = len(qc & chars)
            jacc = cm / max(1, len(qc | chars))
            norm = cm / max(1, len(qc))
            f = sum(freq[k] for k in ts) / max(1, n * len(ts))
            head = float(bool(w and w[0][:4] in qs))
            cov = sum(inv[k] for k in qs & ts) / denom
            known = len(qn & nums) / max(1, len(qn))
            pop = sum(freq[k] for k in ts - qs) / max(1, n * len(ts - qs))
            coverage = len(ts & qs) / max(1, len(qs))
            smax = beyond = both = 0.0
            for j in seen:
                if i == j:
                    continue
                tw, us, _, cs, _ = titles[j]
                match = 0.65 * len(ts & us) / max(1, len(ts | us)) + 0.7 * len(
                    chars & cs
                ) / max(1, len(chars) + len(cs))
                more = len((ts & us) - qs) / max(1, len((ts | us) - qs))
                smax = max(smax, match)
                beyond = max(beyond, more)
                both = max(both, match * near[i, j])
            for j in range(i):
                us = tokens[j]
                sim[i, j] = sim[j, i] = len(ts & us) / max(1, len(ts | us))
            dest[start + i, :13] = (
                2 * jacc,
                2 * norm,
                2 * f,
                head,
                2 * cov,
                known,
                2 * pop,
                2 * coverage,
                min(3, len(nums - qn)),
                3 * smax,
                3 * beyond,
                3 * both,
                float(bool(qflat and qflat in flat)),
            )
        weights = sim**2
        w = weights.sum(1)
        rel = (weights @ (pr - pr.mean())) / (w + 0.5)
        seen_near = near[:, seen].max(1) if len(seen) else np.zeros(n)
        dest[sl, 13:] = np.column_stack(
            [
                np.exp(-age_diff.min(1) * 24),
                np.exp(-age_diff.min(1) * 1440),
                np.exp(-price_diff.min(1) * 10),
                near.mean(1) * 2,
                sim.max(1) * 2,
                sim.mean(1) * 3,
                np.abs(pr - pr.mean() - rel),
                pr - pr.mean() - rel,
                seen_near * 3,
                (sim[:, use].max(1) if use.any() else np.zeros(n)),
                weights @ (p[sl] - p[sl].mean()) / (w + 0.5) * 16,
                (age_diff < 0.002).sum(1),
            ]
        )
    return np.nan_to_num(dest).clip(-4, 4)


def kernel(a, raw):
    """Pool pCTR and rank over similar items. Zero diagonals exclude self-matches."""
    idx = np.r_[0, np.flatnonzero(np.diff(a.group)) + 1, len(a)]
    price = np.log1p(a.price.to_numpy())
    age = np.log1p(a.item_age_days.to_numpy())
    p = a.pctr.to_numpy()
    r = a.pctr_percentile.to_numpy()
    q = raw["query"].values
    t = raw.title.values
    dest = np.empty((len(a), 16), "f")
    for start, end in zip(idx[:-1], idx[1:]):
        sl = slice(start, end)
        qw, qs, qflat, qc, qn = info(q[start])
        titles = [info(s) for s in t[sl]]
        n = end - start
        pr = price[sl]
        near = np.exp(-np.abs(pr[:, None] - pr) * 2)
        agew = np.exp(-np.abs(age[sl, None] - age[sl]) * 0.6)
        np.fill_diagonal(near, 0)
        np.fill_diagonal(agew, 0)

        def mat(sets, n=n):
            names = {}
            X = np.zeros((n, sum(map(len, sets))), dtype="f")
            for i, words in enumerate(sets):
                for w in words:
                    X[i, names.setdefault(w, len(names))] = 1
            X = X[:, : len(names)]
            L = X.sum(1)
            M = X @ X.T
            np.fill_diagonal(M, 0)
            return 2 * M / (L[:, None] + L + 0.1)

        sim = mat([j[1] for j in titles])
        sim2 = mat([j[3] for j in titles])
        extra = mat([j[1] - qs for j in titles])
        rare = mat([j[3] - qc for j in titles])
        pz = (p[sl] - p[sl].mean()) / (p[sl].std() + 0.01)
        rel = (r[sl] - 0.5) * 3

        def pool(w, s=pz):
            return (w @ s) / (w.sum(1) + 0.7)

        dest[sl, :10] = np.column_stack(
            [
                pool(w)
                for w in [
                    sim**2,
                    sim2**2,
                    extra**2,
                    rare**2,
                    near,
                    near * sim2,
                    near * extra,
                    agew,
                    sim**4,
                    sim2**4,
                ]
            ]
        )
        dest[sl, 10:] = np.column_stack(
            [
                pool(sim2**2, rel),
                pool(near, rel),
                pool(extra, rel),
                pool(sim, rel),
                np.max(sim2 * pz, axis=1),
                np.max(extra * pz, axis=1),
            ]
        )
    return np.nan_to_num(dest).clip(-4, 4)


def expanded(a, r, x, ctx):
    g = a.group

    def rank(v):
        return 2 * v.groupby(g, sort=False).rank(pct=True) - 1

    def std(v):
        return v.groupby(g, sort=False).transform("std")

    u = a.price_vs_user_logcat_median_7d
    log_price = np.log1p(a.price)
    v = a.pctr
    age = np.log1p(a.item_age_days)
    q = pd.DataFrame(index=a.index)
    q["spread"] = std(log_price)
    q["age_spread"] = std(age)
    q["query_spread"] = std(a.query_coverage) * 4
    q["cat"] = np.log1p(a.user_logcat_median_view_price_7d) / 2 - 4
    q["tprice"] = a.price_vs_median - u
    q["close"] = np.exp(-5 * u.abs()) * 2
    q["price_edge"] = rank(a.price_vs_median.abs())
    q["relp"] = rank(a.title_coverage)
    q["matchrank"] = rank(pd.Series(ctx[:, 0], index=a.index))
    q["pctrtop"] = (v.groupby(g).transform("max") == v) * 1.0
    q["recent"] = rank(a.user_item_hours_since_view)
    q["seen_before"] = (
        a.user_item_views_7d.gt(0).groupby(g, sort=False).transform("max").astype("f")
    )
    q["prior_user"] = r.same_dt.notna().astype("f")
    q["other"] = r.item_dt.notna().astype("f") - q.prior_user
    q["prior_time"] = np.log1p(r.same_dt) / 4
    q["prior_pctr"] = r.same_diff * 50
    q["prior_rank"] = r.same_past - 0.5
    q["relative"] = r.same_overlap / a.group_size
    q["cat_size"] = np.log1p(a.user_views_7d) / 3
    q["price_round"] = (a.price % 100 == 0) * 1.0
    q["age_week"] = np.exp(-a.item_age_days / 7)
    q["price_tail"] = np.log1p((a.price % 1000)) / 4
    q["user_age_ratio"] = (
        (a.item_age_days * 24 - a.user_logcat_hours_since_view).lt(0).astype("f")
    )
    for cat in [27, 10, 20, 19, 29, 97, 101, 39, 30, 21, 36, 32, 5, 84, 88]:
        q[str(cat)] = a.category.eq(cat).astype("f")
    mats = [x, ctx, q.fillna(0).clip(-4, 4).to_numpy("f")]
    data = np.concatenate(mats, axis=1, dtype="f")
    return torch.from_numpy(data)


def affinity(sets):
    n = len(sets)
    names = {}
    X = np.zeros((n, sum(map(len, sets))), dtype="f")
    for i, words in enumerate(sets):
        for w in words:
            X[i, names.setdefault(w, len(names))] = 1
    X = X[:, : len(names)]
    L = X.sum(1)
    M = X @ X.T
    np.fill_diagonal(M, 0)
    return 2 * M / (L[:, None] + L + 0.1)


def graph(a, raw, ctx, r):
    """Aggregate first- and second-hop messages over four similarity matrices."""
    idx = np.r_[0, np.flatnonzero(np.diff(a.group)) + 1, len(a)]
    price = np.log1p(a.price.values)
    age = np.log1p(a.item_age_days.values)
    p = a.pctr.values
    seen = a.user_item_views_7d.gt(0).to_numpy()
    rep = r.same_q.values
    budget = np.exp(-a.price_vs_user_logcat_median_7d.abs().fillna(5).values)
    q = raw["query"].values
    t = raw.title.values
    dest = np.empty((len(a), 48), "f")
    for start, end in zip(idx[:-1], idx[1:]):
        sl = slice(start, end)
        qw, qs, qflat, qc, qn = info(q[start])
        titles = [info(s) for s in t[sl]]
        n = end - start
        pr = price[sl]
        ag = age[sl]
        sim = affinity([j[3] for j in titles])
        extra = affinity([j[3] - qc for j in titles])
        v = ctx[sl]
        dp = pr[:, None] - pr
        age_gap = np.abs(ag[:, None] - ag)
        near = np.exp(-np.abs(dp) * 2)
        np.fill_diagonal(near, 0)
        pz = (p[sl] - p[sl].mean()) / (p[sl].std() + 0.01)
        az = (ag - ag.mean()) / (ag.std() + 0.25)
        rz = (pr - pr.mean()) / (pr.std() + 0.25)
        h = seen[sl]
        s = rep[sl]
        # Fixed, label-free proxy for the local intent.
        proxy = (
            pz
            + 0.45 * v[:, 1]
            + 0.3 * v[:, 4]
            - 0.4 * np.abs(rz)
            + 0.5 * budget[sl]
            - 0.5 * s
            + 0.8 * h
        )
        prob = np.exp(proxy - proxy.max())
        prob /= prob.sum()
        pp = np.exp(pz - pz.max())
        pp /= pp.sum()
        metrics = []
        for w in [near, sim**2, extra**2, near * sim]:
            den = w.sum(1)
            norm = w / (den[:, None] + 0.5)
            msg = norm @ pz
            second = norm @ msg
            contrast = msg - (norm.sum(1) * pz)
            metrics.extend(
                [
                    msg,
                    second,
                    contrast,
                    norm @ az,
                    norm @ rz,
                    norm @ np.abs(rz),
                    norm @ s,
                    w @ prob,
                    w @ pp,
                    np.log1p(den),
                ]
            )
        metrics.extend(
            [
                np.tanh(dp * 4) @ (pp),
                np.tanh(dp * 4) @ prob,
                (np.tanh(dp * 5) * sim) @ prob,
                np.abs(dp) @ prob,
                np.abs(dp) @ pp,
                age_gap @ prob,
                age_gap @ pp,
                np.max(extra * (prob * n), axis=1),
            ]
        )
        dest[sl] = np.column_stack(metrics)
    return np.nan_to_num(dest).clip(-4, 4)


def terms(raw):
    """Use different vocabulary entries for words covered by the query and extra words."""
    for q, t in zip(raw["query"], raw.title):
        _, qs, _, _, _ = info(q)
        words, ts, *_ = info(t)
        yield " ".join(
            (("c" if w[:4] in qs else "u") + w[:5] for w in set(words) if len(w) > 1)
        )


def word_score(raw, weights):
    return np.fromiter(
        (
            sum(weights.get(w, 0.0) for w in sorted(set(row.split())))
            for row in terms(raw)
        ),
        float,
        count=len(raw),
    )


def gram(sets):
    n = len(sets)
    names = {}
    X = np.zeros((n, sum(map(len, sets))), dtype="f")
    for i, words in enumerate(sets):
        for w in words:
            X[i, names.setdefault(w, len(names))] = 1
    X = X[:, : len(names)]
    L = X.sum(1)
    return 2 * (X @ X.T) / (L[:, None] + L + 0.1)


def smooth(a, raw, ctx):
    """Estimate within-search trends with local regression for the V4 branch."""
    idx = np.r_[0, np.flatnonzero(np.diff(a.group)) + 1, len(a)]
    price = np.log1p(a.price.values)
    age = np.log1p(a.item_age_days.values)
    p = a.pctr.values
    rank = a.pctr_percentile.values
    q = raw["query"].values
    t = raw.title.values
    hist = np.exp(-np.abs(a.price_vs_user_logcat_median_7d.fillna(10).values))
    dest = np.empty((len(a), 36), "f")
    for start, end in zip(idx[:-1], idx[1:]):
        sl = slice(start, end)
        qw, qs, qflat, qc, qn = info(q[start])
        titles = [info(s) for s in t[sl]]
        n = end - start
        pr = price[sl]
        ag = age[sl]
        sim = gram([j[3] for j in titles])
        token = gram([j[1] for j in titles])
        extra = gram([j[1] - qs for j in titles])
        dt = np.abs(ag[:, None] - ag)
        dp = np.abs(pr[:, None] - pr)
        near = np.exp(-dp * 2)
        broad = np.exp(-0.5 * (dp / (np.std(pr) + 0.1)) ** 2)
        young = np.exp(-dt)
        pz = (p[sl] - p[sl].mean()) / (p[sl].std() + 0.01)
        rz = (pr - pr.mean()) / (pr.std() + 0.25)
        known = ctx[sl, 1] + ctx[sl, 4] + ctx[sl, 0]
        u = hist[sl]
        design = np.column_stack(
            [np.ones(n), rz, pz, rank[sl] * 3 - 1.5, known - known.mean(), u - u.mean()]
        )
        out = []
        for W, reg in [
            (near, 0.6),
            (sim, 0.6),
            (token + 0.5 * extra, 0.75),
            (broad, 0.35),
            (sim + near + 0.25 * young + 0.6 * near * sim, 0.75),
            (token * near + 0.5 * extra + near * 0.5, 0.35),
        ]:
            # Exact leave-one-item-out kernel ridge prediction via diagonal of inverse.
            M = np.linalg.inv(W + reg * np.eye(n) + 0.5)
            diag = M.diagonal()
            pred = design - (M @ design) / diag[:, None]
            out.extend(
                [
                    pred[:, 2],
                    pred[:, 3],
                    pred[:, 4],
                    pred[:, 5],
                    np.log(diag),
                    rz - pred[:, 1],
                ]
            )
        dest[sl] = np.column_stack(out)
    return np.nan_to_num(dest).clip(-5, 5)


aliases = {
    "айфон": "iphone",
    "айфона": "iphone",
    "айфоны": "iphone",
    "айфонов": "iphone",
    "эппл": "apple",
    "эпл": "apple",
    "апл": "apple",
    "самсунг": "samsung",
    "самсунга": "samsung",
    "про": "pro",
    "макс": "max",
    "мини": "mini",
    "плюс": "plus",
    "ультра": "ultra",
    "пс": "ps",
    "сони": "sony",
    "плейстейшен": "playstation",
    "плейстейшн": "playstation",
    "иксбокс": "xbox",
    "хуавей": "huawei",
    "хонор": "honor",
    "ксиоми": "xiaomi",
    "сяоми": "xiaomi",
    "редми": "redmi",
    "поко": "poco",
    "айпад": "ipad",
    "хбокс": "xbox",
    "бмв": "bmw",
    "лада": "lada",
    "ваз": "vaz",
    "тойота": "toyota",
    "тойоты": "toyota",
    "фольксваген": "volkswagen",
    "мерседес": "mercedes",
    "ауди": "audi",
    "хендай": "hyundai",
    "хундай": "hyundai",
    "киа": "kia",
    "форд": "ford",
    "рено": "renault",
    "логан": "logan",
    "найк": "nike",
    "найки": "nike",
    "адидас": "adidas",
    "пума": "puma",
    "рид": "read",
    "гб": "gb",
    "тб": "tb",
    "мл": "ml",
    "см": "cm",
    "мм": "mm",
    "кг": "kg",
    "гц": "hz",
    "вт": "w",
    "р": "r",
}
trans = str.maketrans(
    dict(
        zip(
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            "a b v g d e e zh z i y k l m n o p r s t u f h c ch sh sch _ y _ e yu ya".split(),
        )
    )
)
token_re = re.compile(r"[а-яa-z]+|\d+")
adwords = re.compile(
    r"\b(?:в наличии|новы[йех]|новая|новое|магазин|оптом|доставка|гаранти\w*|любы\w*|все размеры|на заказ|ассортимент|рассрочк\w*)\b"
)
parts_re = re.compile(
    r"\b(?:для|на запчасти|чех\w+|кабел\w*|коробк\w+|пульт\w*|адаптер\w*|запчаст\w+|ремонт\w*|запча\w+|аксессуар\w+|крышк\w*|запчасти|аренда|прокат|стекл\w*)\b"
)


@lru_cache(120000)
def normalize(w):
    return aliases.get(w, w.translate(trans).replace("_", ""))


@lru_cache(32000)
def norm_info(t):
    s = t.lower().replace("ё", "е").replace("[скрыто]", "")
    w = tuple(normalize(j) for j in token_re.findall(s))
    prefix = {j[:5] if len(j) > 5 and not j.isdigit() else j for j in w}
    numbers = {j for j in w if j.isdigit()}
    code = {w[i - 1] + j for i, j in enumerate(w) if i and j.isdigit()}
    flat = "".join(w)
    trigrams = {flat[i : i + 3] for i in range(len(flat) - 2)}
    return w, prefix, numbers, code, flat, trigrams


def lexpair(q, t):
    a, b, c, d, e, f = norm_info(q)
    h, i, j, k, flat_title, m = norm_info(t)
    first = next((x for x, w in enumerate(h) if w in a), 12)
    hit = len(b & i)
    parts = bool(parts_re.search(t.lower())) and not parts_re.search(q.lower())
    n_same = len(c & j)
    n_conflict = bool(c - j and j - c)
    common = len(f & m)
    extra = j - c
    return (
        hit / max(1, len(b)),
        hit / max(1, len(i)),
        common / max(1, len(f)),
        common / max(1, len(m)),
        float(bool(e and e in flat_title)),
        float(bool(e and flat_title.startswith(e))),
        float(bool(flat_title and flat_title in e)),
        n_same / max(1, len(c)),
        n_conflict,
        min(len(extra), 4) / 4,
        len(d & k) / max(1, len(d)),
        bool(d - k and k - d),
        first == 0,
        1 / (first + 1),
        bool(a and a[-1] in h),
        bool(a and a[0] in h),
        bool(i and b == i),
        float(parts),
        bool(adwords.search(t.lower())),
        min(4, len(i - b)) / 4,
        float(bool(c and (c <= j))),
        float(bool(c and not j)),
        min(len(c - j), 3) / 3,
        len(set(a) & set(h)) / max(1, len(set(a) | set(h))),
    )


def lexical(raw):
    x = np.empty((len(raw), 24), "f")
    for idx, (q, t) in enumerate(zip(raw["query"], raw.title)):
        x[idx] = lexpair(q, t)
    return x
