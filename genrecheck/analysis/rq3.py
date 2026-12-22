"""RQ3: between which genres does efficiency transfer? (Table 5; appendix)

  python -m genrecheck.analysis.rq3 --tables results/tables --out results/rq3

Every genre sets its own thresholds (out of fold within the genre). Two genres are compared within the length bins they
share, weighted by their targets in each bin; without a shared bin, whole genres are compared. A pair transfers when
the mean change in BAcc over the local verifiers is within 2 points.

Outputs
  pairs.csv       mean change, decision at 1, 2, 3 and 5 points, loss by the choice of verifier and by the thresholds,
                  and per dimension the distance between the two genres and the change it implies
  dimensions.csv  mean distance of the pairs that transfer and of the others, with an exact permutation test
  deployment.csv  one verifier chosen within a latency budget on genre A and used on genre B with A's threshold
"""
import itertools

import numpy as np
import pandas as pd

from genrecheck.analysis.common import BINS, NAMES, TOL, Study, arguments, write
from genrecheck.analysis.dimensions import LEVELS, Dimensions
from genrecheck.common import GENRES

TOLERANCES = [1, 2, 3, 5]
BUDGETS_MS = [100, 500, 1500, None]


class Pairs:
    """Quality and latency of the local verifiers in a genre, averaged over the bins shared with another genre."""

    def __init__(self, study):
        self.s = study
        self.own = {c: np.full(len(study.d), np.nan) for c in study.local}
        for c in study.local:
            for g in GENRES:
                p = study.oof(study.scores[c], study.genre[g])
                self.own[c][study.genre[g]] = p[study.genre[g]]
        self.borrowed = {(c, g): study.decide(c, study.threshold(c, study.genre[g])) for c in study.local for g in GENRES}

    def weights(self, a, b, target_only=False):
        """{bin: weight} from the targets of both genres, or of b only; None when no bin is shared"""
        s = self.s
        bins = [x for x in BINS if (a, x) in s.eligible and (b, x) in s.eligible]
        n = [s.cell[b, x].sum() + (0 if target_only else s.cell[a, x].sum()) for x in bins]
        return {x: k / sum(n) for x, k in zip(bins, n)} or None

    def average(self, f, g, w):
        """f(mask, bins) averaged over the bins of w, or on the whole genre"""
        if w is None:
            return f(self.s.genre[g], None)
        return sum(v * f(self.s.cell[g, x], [x]) for x, v in w.items())

    def bacc(self, g, w, thresholds_of=None):
        pred = lambda c: self.own[c] if thresholds_of is None else self.borrowed[c, thresholds_of]
        return np.array([self.average(lambda m, _: 100 * self.s.point_bacc(pred(c), m), g, w) for c in self.s.local])

    def latency(self, g, w):
        return np.array([self.average(lambda _, bins: self.s.latency(c, [g], bins), g, w) for c in self.s.local])


def main():
    args = arguments(__doc__)
    study = Study(args.tables)
    dims = Dimensions(study, args.tables)
    P = Pairs(study)
    # mean BAcc of the local verifiers on each level, with the all-genre thresholds of RQ1 and RQ2
    level_bacc = {k: np.array([np.mean([100 * study.point_bacc(study.pred[c], dims.level[k] == v) for c in study.local])
                               for v in levels]) for k, levels in LEVELS.items()}

    deployment, loss = [], {}
    for a, b in itertools.permutations(GENRES, 2):
        w = P.weights(a, b, target_only=True)
        qa, qb, qt = P.bacc(a, w), P.bacc(b, w), P.bacc(b, w, thresholds_of=a)
        la, lb = P.latency(a, w), P.latency(b, w)
        loss[a, b] = qb.max() - qb[qa.argmax()], (qb - qt).mean()
        for budget in BUDGETS_MS:
            limit = budget or np.inf
            r = {"A": a, "B": b, "budget_ms": budget or "none"}
            if not (la <= limit).any():
                r["result"] = "no candidate"
            else:
                i = int(np.where(la <= limit, qa, -np.inf).argmax())
                r.update(chosen=NAMES[study.local[i]], latency_A=la[i], latency_B=lb[i])
                if lb[i] > limit:
                    r["result"] = "over budget"
                else:
                    r["loss"] = np.where(lb <= limit, qb, -np.inf).max() - qt[i]
                    r["result"] = "transfers" if r["loss"] <= TOL else "quality loss"
            deployment.append(r)
    write(args.out, "deployment", deployment)

    rows = []
    for a, b in itertools.combinations(GENRES, 2):
        w = P.weights(a, b)
        d = float((P.bacc(b, w) - P.bacc(a, w)).mean())
        r = {"A": a, "B": b, "shared_bins": " ".join(w) if w else "", "mean_change": d,
             **{f"transfers_{t}": abs(d) <= t for t in TOLERANCES},
             "choice_loss": max(loss[a, b][0], loss[b, a][0]), "threshold_loss": max(loss[a, b][1], loss[b, a][1])}
        for k in LEVELS:
            sa, sb = (P.average(lambda m, _: dims.shares(k, m), g, w) for g in (a, b))
            r[f"distance_{k}"] = 0.5 * np.abs(sa - sb).sum()
            r[f"implied_{k}"] = float((sb - sa) @ level_bacc[k])
        rows.append(r)
    pairs = pd.DataFrame(rows)
    for k in LEVELS:
        pairs[f"alike_{k}"] = pairs[f"distance_{k}"] <= pairs[f"distance_{k}"].median()
    pairs["alike"] = pairs[[f"alike_{k}" for k in LEVELS]].sum(axis=1)
    pairs["implied"] = pairs[[f"implied_{k}" for k in LEVELS]].sum(axis=1)
    write(args.out, "pairs", pairs)

    # exact test over all relabellings of the genres: are the pairs that transfer closer than the others?
    index = {g: i for i, g in enumerate(GENRES)}
    ia, ib = pairs.A.map(index).values, pairs.B.map(index).values
    transfers = pairs[f"transfers_{TOL:.0f}"].values.astype(bool)
    perms = np.array(list(itertools.permutations(range(len(GENRES)))))
    out = []
    for k in LEVELS:
        D = np.zeros((len(GENRES),) * 2)
        D[ia, ib] = D[ib, ia] = pairs[f"distance_{k}"]
        v = D[perms[:, ia], perms[:, ib]]
        diff = v[:, ~transfers].mean(1) - v[:, transfers].mean(1)
        observed = D[ia, ib][~transfers].mean() - D[ia, ib][transfers].mean()
        out.append({"dimension": k, "distance_transfer": D[ia, ib][transfers].mean(),
                    "distance_other": D[ia, ib][~transfers].mean(), "p": float((diff >= observed - 1e-12).mean())})
    write(args.out, "dimensions", out)


if __name__ == "__main__":
    main()
