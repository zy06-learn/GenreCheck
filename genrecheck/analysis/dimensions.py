"""Analysis dimensions of the targets, joined to the study, and their levels (paper, Section 4.2)."""
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = {"density": "source tokens taken by the source sentences, share of the source",
           "dispersion": "distance between the first and the last place, share of the source; 0 = one place",
           "overlap": "target words inside word sequences shared with the source sentences (1 - abstractiveness)",
           "overlap_source": "the same against the whole source",
           "context_target": "1 = the target needs context", "context_source": "share of source sentences that need context",
           "numbers": "none, copied or derived"}
LEVELS = {"density": ["d1", "d2", "d3", "d4", "d5"], "dispersion": ["s0", "s1", "s2", "s3", "s4"],
          "abstractiveness": ["low", "mid", "high"], "context_target": ["no", "yes"],
          "context_source": ["none", "some", "all"], "numerical": ["none", "copied", "derived"]}


class Dimensions:
    """x: one row per target of the study; traced: targets with located source sentences (all analyses of the
    dimensions use these); level: dimension -> array of levels (None where undefined)."""

    def __init__(self, study, tables):
        x = pd.read_csv(Path(tables) / "dimensions.csv.gz")  # written by genrecheck.dimensions.merge
        self.x = x = study.d[["id"]].merge(x[["id", *COLUMNS]], on="id", how="left")
        self.traced = t = x.density.notna().values
        dens, disp, over = x.density.values, x.dispersion.values, x.overlap.values
        # density in fifths, d1 = densest; dispersion: one place, then quarters of the distance; abstractiveness in thirds
        density = np.full(len(x), None, object)
        cuts = np.quantile(dens[t], [0.2, 0.4, 0.6, 0.8])
        density[t] = np.array(["d5", "d4", "d3", "d2", "d1"])[np.searchsorted(cuts, dens[t], side="left")]
        multi = t & (disp > 0)
        dispersion = np.full(len(x), None, object)
        dispersion[t & (disp == 0)] = "s0"
        cuts = np.quantile(disp[multi], [0.25, 0.5, 0.75])
        dispersion[multi] = np.array(["s1", "s2", "s3", "s4"])[np.searchsorted(cuts, disp[multi], side="left")]
        lo, hi = np.quantile(over[t], [1 / 3, 2 / 3])
        ct, cs, nu = x.context_target.values, x.context_source.values, x.numbers.values
        self.level = {
            "density": density, "dispersion": dispersion,
            "abstractiveness": np.where(~t, None, np.where(over <= lo, "high", np.where(over <= hi, "mid", "low"))),
            "context_target": np.where(~t | np.isnan(ct), None, np.where(ct == 1, "yes", "no")),
            "context_source": np.where(~t | np.isnan(cs), None,
                                       np.where(cs == 0, "none", np.where(cs < 1, "some", "all"))),
            "numerical": np.where(~t | pd.isna(nu), None, nu)}
        self.level = {k: v.astype(object) for k, v in self.level.items()}

    def shares(self, name, m):
        """distribution over the levels of a dimension of the targets in m"""
        lv = self.level[name]
        m = m & pd.notna(lv)
        return np.array([(lv[m] == v).mean() for v in LEVELS[name]])
