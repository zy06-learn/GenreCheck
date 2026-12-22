"""RQ4: does combining verifiers make efficiency transfer? (Figure 3; appendix)

  python -m genrecheck.analysis.rq4 --tables results/tables --out results/rq4

Leave one genre out: thresholds, models and settings are fit on the other seven genres; the held-out genre gives only
unlabeled text and measured latency. "own" trains the same models with labels of all genres by five source folds.

- Router: for each verifier, a gradient-boosted model predicts whether it judges a target correctly; a target goes to
  the verifier with the highest P(correct) - lambda * log10(latency). One setting per lambda.
- Cascade: two to four verifiers in order of latency; after each one, a model predicts from its confidence whether it is
  wrong, and the target moves on when that probability exceeds tau. Settings: the (chain, tau) pairs on the Pareto
  frontier of the training genres.
- Features: log source length, log target length, share of target words copied from the source, digits in the target,
  the same statistics of the genre's unlabeled text, the share of transcripts, and the genre family.
- Every setting is compared with the frontier of the single verifiers on the held-out genre. A combination transfers to
  a genre when no setting falls more than 2 BAcc points below that frontier; settings that send every target to one
  verifier are left out.

Outputs: frontier.csv, curves.csv (every setting), summary.csv (per genre), oracle.csv (fastest correct verifier)
"""
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from genrecheck.analysis.common import BINS, K, NAMES, SEED, TOL, Study, arguments, on_frontier, write
from genrecheck.common import GENRES, read_jsonl
from genrecheck.dimensions.distribution import coverage

FAMILIES = [("news", "papers", "reports", "web"), ("meetings", "interviews", "dialogue"), ("narrative",)]
LAMBDAS = np.r_[0.0, np.geomspace(0.002, 2.0, 29)]
FEATURE_MS = 0.5604719470720738  # ms per target for the features, measured by feature_time
TAUS = np.r_[np.linspace(0.1, 0.9, 19), 1.01]


def features(study, tables):
    """one row per target: four features of the target and the eight statistics of its genre"""
    tokens, digits, transcript = (study.d[k].values.astype(float) for k in ("target_tokens", "has_digit", "transcript"))
    copied = study.d[["id"]].merge(pd.read_csv(Path(tables) / "dimensions.csv.gz")[["id", "overlap_source"]], on="id", how="left").overlap_source
    copied = copied.fillna(copied.median()).values
    x = np.c_[np.log10(study.d.src_tokens.values.astype(float)), np.log10(np.maximum(tokens, 1)), copied, digits]
    genre = np.zeros((len(x), 8))
    for g, m in study.genre.items():
        genre[m] = [np.median(x[m, 0]), np.median(x[m, 1]), x[m, 2].mean(), x[m, 3].mean(), transcript[m].mean(),
                    *(float(g in f) for f in FAMILIES)]
    return np.c_[x, genre]


def feature_time(study, data, n=2000):
    """ms per target to compute the share of copied words, the only feature that takes noticeable time"""
    ids = set(np.random.default_rng(SEED).choice(study.d.id.values, n, replace=False))
    pairs = [(r["summary"], "\n\n".join(r["sources"])) for r in read_jsonl(data) if r["id"] in ids]
    start = time.perf_counter()
    for target, source in pairs:
        coverage(target, source)
    return 1000 * (time.perf_counter() - start) / n


def model():
    return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=1.0,
                                          random_state=SEED)


class Combiner:
    """Router and cascade over the local verifiers. Arrays are target x verifier."""

    def __init__(self, study, x, feature_ms):
        self.s, self.x, self.y, self.feature_ms = study, x, study.y, feature_ms
        cell = {(c, g, b): study.latency(c, [g], [b]) for c in study.local for g in GENRES for b in BINS}
        self.lat = np.array([[cell[c, g, b] for c in study.local] for g, b in zip(study.d.genre, study.d.src_bin)])
        self.fastest = int(self.lat.mean(0).argmin())
        order = np.argsort(self.lat.mean(0))
        self.chains = [ch for n in (2, 3, 4) for ch in itertools.combinations(order.tolist(), n)]

    def fit(self, train, apply):
        """decisions, P(correct) for the router and P(wrong) for the cascade, from models fit on the mask `train`"""
        n, k = len(self.y), len(self.s.local)
        decision, correct_p, wrong_p = (np.full((n, k), np.nan) for _ in range(3))
        share = self.y[train].mean()
        weight = np.where(self.y == 1, 0.5 / share, 0.5 / (1 - share))  # both classes count equally, as in BAcc
        for j, c in enumerate(self.s.local):
            score, ok = self.s.scores[c], ~np.isnan(self.s.scores[c])
            thr = self.s.threshold(c, train)
            decision[:, j] = self.s.decide(c, thr)
            correct = (decision[:, j] == self.y).astype(int)  # a failure counts as wrong
            router = model().fit(self.x[train], correct[train], sample_weight=weight[train])
            correct_p[apply, j] = router.predict_proba(self.x[apply])[:, 1]
            # confidence: distance between the score and the threshold in quantiles of the training scores, and the side
            ref = np.sort(score[train & ok])
            q = np.searchsorted(ref, np.where(ok, score, 0.0), side="right") / len(ref)
            q0 = np.searchsorted(ref, thr, side="right") / len(ref)
            x = np.c_[self.x, np.abs(q - q0), (q > q0).astype(float)]
            fit = train & ok
            defer = model().fit(x[fit], 1 - correct[fit], sample_weight=weight[fit])
            wrong_p[apply, j] = defer.predict_proba(x[apply])[:, 1]
            wrong_p[apply & ~ok, j] = 1.0  # a failed verifier always passes the target on
        return decision, correct_p, wrong_p

    def _full(self, pred, decision, m):
        """predictions on all targets; a target whose chosen verifier failed takes the fastest verifier's decision"""
        out = np.full(len(self.y), np.nan)
        out[m] = np.where(np.isnan(pred), decision[m][:, self.fastest], pred)
        return out

    def route(self, decision, correct_p, lam, m):
        """predictions, latency, and whether every target goes to one verifier"""
        pick = np.argmax(correct_p[m] - lam * np.log10(self.lat[m]), 1)
        rows = np.arange(m.sum())
        return (self._full(decision[m][rows, pick], decision, m), self.lat[m][rows, pick].mean() + self.feature_ms,
                len(np.unique(pick)) == 1)

    def cascade(self, decision, wrong_p, chain, tau, m):
        dec, p, lat = decision[m], wrong_p[m], self.lat[m]
        pred, spent, left = np.full(len(dec), np.nan), np.zeros(len(dec)), np.ones(len(dec), bool)
        for j in chain[:-1]:
            spent[left] += lat[left, j]
            stop = left & (p[:, j] <= tau) & ~np.isnan(dec[:, j])
            pred[stop] = dec[stop, j]
            left &= ~stop
        spent[left] += lat[left, chain[-1]]
        pred[left] = dec[left, chain[-1]]
        return self._full(pred, decision, m), spent.mean() + self.feature_ms, bool((spent == lat[:, chain[0]]).all())

    def bacc(self, pred, m):
        return 100 * self.s.point_bacc(pred, m)

    def pareto_settings(self, decision, wrong_p, m):
        """the (chain, tau) pairs that no other pair beats on m: at most as slow and more accurate"""
        settings = [(ch, tau) for ch in self.chains for tau in TAUS]
        points = []
        for ch, tau in settings:
            pred, latency, _ = self.cascade(decision, wrong_p, ch, tau, m)
            points.append((latency, -self.bacc(pred, m)))
        keep, best = [], np.inf
        for i in sorted(range(len(points)), key=points.__getitem__):
            if points[i][1] < best:
                keep.append(settings[i])
                best = points[i][1]
        return keep


def main():
    args = arguments(__doc__, data=(None, "natural.jsonl: measure the time of the features again instead of using FEATURE_MS"))
    study = Study(args.tables, n_boot=1)
    feature_ms = feature_time(study, args.data) if args.data else FEATURE_MS
    C = Combiner(study, features(study, args.tables), feature_ms)
    names = [NAMES[c] for c in study.local]

    own = [np.full((len(study.d), len(names)), np.nan) for _ in range(3)]
    for k in range(K):
        apply = study.fold == k
        for full, part in zip(own, C.fit(~apply, apply)):
            full[apply] = part[apply]
    own_settings = C.pareto_settings(own[0], own[2], study.all)

    frontiers, oracle, curves = [], [], []
    for g in GENRES:
        test = study.genre[g]
        other = C.fit(~test, study.all)
        single = pd.DataFrame({"held_out": g, "verifier": names, "latency_ms": C.lat[test].mean(0),
                               "bacc": [C.bacc(other[0][:, j], test) for j in range(len(names))]})
        single["on_frontier"] = on_frontier(single.bacc, single.latency_ms)
        frontiers.append(single)

        def compare(pred, latency):
            """difference to the best single verifier at most as slow, latency over the fastest one as accurate"""
            b = C.bacc(pred, test)
            faster, better = single[single.latency_ms <= latency], single[single.bacc >= b]
            return {"held_out": g, "bacc": b, "latency_ms": latency,
                    "vs_frontier": b - faster.bacc.max() if len(faster) else 0.0,
                    "latency_ratio": latency / better.latency_ms.min() if len(better) else np.nan}

        right = other[0] == study.y[:, None]
        solved = right.any(1)
        pick = np.where(solved, np.where(right, C.lat, np.inf).argmin(1), C.fastest)
        ideal = np.where(solved, study.y, 1 - study.y).astype(float)
        oracle.append({**compare(ideal, C.lat[test, pick[test]].mean()), "unsolved": 100 * (~solved[test]).mean()})

        for trained, (decision, correct_p, wrong_p), settings in (
                ("other", other, C.pareto_settings(other[0], other[2], ~test)), ("own", own, own_settings)):
            for lam in LAMBDAS:
                pred, latency, one = C.route(decision, correct_p, lam, test)
                curves.append({**compare(pred, latency), "method": "router", "trained_on": trained, "setting": lam,
                               "chain": "", "one_verifier": one})
            for chain, tau in settings:
                pred, latency, one = C.cascade(decision, wrong_p, chain, tau, test)
                curves.append({**compare(pred, latency), "method": "cascade", "trained_on": trained, "setting": tau,
                               "chain": " > ".join(names[j] for j in chain), "one_verifier": one})
        print(g, "done", flush=True)

    curves = pd.DataFrame(curves)
    used = curves[~curves.one_verifier]
    summary = used.groupby(["method", "trained_on", "held_out"]).agg(
        settings=("bacc", "size"), lowest=("vs_frontier", "min"), highest=("vs_frontier", "max"),
        within_tolerance=("vs_frontier", lambda v: 100 * (v >= -TOL).mean()), latency_ratio=("latency_ratio", "min")).reset_index()
    summary["transfers"] = summary.lowest >= -TOL
    write(args.out, "frontier", pd.concat(frontiers))
    write(args.out, "oracle", oracle)
    write(args.out, "curves", curves)
    write(args.out, "summary", summary)
    write(args.out, "meta", {"feature_ms": feature_ms})
    print(summary.groupby(["method", "trained_on"]).transfers.sum())


if __name__ == "__main__":
    main()
