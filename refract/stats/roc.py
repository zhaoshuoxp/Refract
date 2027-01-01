"""ROC curve (Prism: ROC_CURVE) and area under the curve (AREA_UNDER_CURVE),
with Prism's result keys (verified: tools/roc_parity.py).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ._scipy import stats
from .contingency import clopper_pearson, wilson, wilson_brown
from .logistic import roc_area_groups


def _p(value: float, alpha: float = 0.05) -> dict:
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def _clean(col):
    return [float(v) for v in col if v is not None and v != "" and math.isfinite(float(v))]


def _prop_ci(method, x, n, z, alpha):
    if method == "CLOPPER_PEARSON":
        return clopper_pearson(x, n, alpha)
    if method == "WILSON":
        return wilson(x, n, z)
    return wilson_brown(x, n, z, alpha)


def roc_curve(params: dict, columns) -> dict:
    """columns[controlID idx] = controls, columns[patientID idx] = patients.
    Thresholds: the smallest value, the midpoints of consecutive distinct
    values, the largest value; sensitivity = patients above the threshold,
    specificity = controls below it (verified)."""
    data, opt = params.get("data", {}), params.get("options", {})
    ci_, pi_ = data.get("controlID", {}).get("col", {}).get("idx", 0), data.get("patientID", {}).get("col", {}).get("idx", 1)
    if ci_ == pi_ or not all(isinstance(i, int) and 0 <= i < len(columns) for i in (ci_, pi_)):
        raise ValueError("ROC requires distinct control and patient data sets")
    ctrl, pat = np.array(_clean(columns[ci_])), np.array(_clean(columns[pi_]))
    level = opt.get("confidenceLevel", 95.0)
    alpha = 1 - level / 100
    z = stats.norm.ppf(1 - alpha / 2)
    pct = 100.0 if opt.get("reportResultsAs", "PERCENTAGE") == "PERCENTAGE" else 1.0
    method = opt.get("confidenceMethod", "WILSON_BROWN")
    area, se = roc_area_groups(pat, ctrl)
    swapped = area < 0.5
    if swapped:  # patients lower than controls: Prism reports the swapped area (assumed)
        area = 1 - area
    n1, n0 = len(pat), len(ctrl)
    se0 = math.sqrt((n1 + n0 + 1) / (12 * n1 * n0))  # SE under the null hypothesis (area 0.5)
    auc = {"status": "VALID", "area": area, "se": se,
           "ci": {"lower": max(0.0, area - z * se), "upper": min(1.0, area + z * se), "level": level},
           "isSwapped": bool(swapped), "pValue": _p(2 * stats.norm.sf(abs(area - 0.5) / se0), alpha)}
    u = sorted(set(ctrl.tolist()) | set(pat.tolist()))
    # the first threshold lies just below the smallest value, the last just above the largest (verified)
    last = float(np.nextafter(np.nextafter(u[-1], math.inf), math.inf))
    ths = [u[0]] + [(a + b) / 2 for a, b in itertools.pairwise(u)] + [last]
    rows = []
    for k, th in enumerate(ths):
        th_cmp = float(np.nextafter(th, -math.inf)) if k == 0 else th
        if swapped:
            tp, tn = int((pat < th_cmp).sum()), int((ctrl > th_cmp).sum())
        else:
            tp, tn = int((pat > th_cmp).sum()), int((ctrl < th_cmp).sum())
        sl, sh = _prop_ci(method, tp, n1, z, alpha)
        pl, ph = _prop_ci(method, tn, n0, z, alpha)
        sens, spec = tp / n1, tn / n0
        lr = "undefined" if spec == 1 else sens / (1 - spec)
        rows.append({"threshold": float(th),
                     "sensitivity": {"value": pct * sens, "ci": {"lower": pct * sl, "upper": pct * sh}},
                     "specificity": {"value": pct * spec, "ci": {"lower": pct * pl, "upper": pct * ph}},
                     "likelihoodRatio": lr})

    def missing(col):  # blanks above the last value
        idx = [i for i, v in enumerate(col) if v is not None and v != ""]
        return sum(1 for v in col[: idx[-1] + 1] if v is None or v == "") if idx else 0

    summary = {"controlCount": n0, "patientCount": n1, "controlMissingCount": missing(columns[ci_]),
               "patientMissingCount": missing(columns[pi_])}
    return {"status": {"error": "VALID", "warning": []}, "aucTest": auc, "sensitivitySpecificity": rows,
            "dataSummary": summary}


# ------------------------------------------------------------- area under curve
def _segments(x, d):
    """Split the curve (x, d = y - baseline) at its baseline crossings (linear
    interpolation): [(sign, x_start, x_end, area, [point indices])]. A point on the baseline ends a
    peak; the next one starts at the last such point before it (Prism 11.1, E-scan4)."""
    segs = []
    cur = None
    for i in range(len(x)):
        s = 1 if d[i] > 0 else -1 if d[i] < 0 else 0
        if cur is None:
            cur = {"sign": s, "x0": x[i], "area": 0.0, "pts": [i]}
            continue
        j = i - 1
        sj = cur["sign"]
        if s == 0:
            if sj != 0:
                cur["area"] += (x[i] - x[j]) * d[j] / 2
                cur["pts"].append(i)
                cur["x1"] = x[i]
                segs.append(cur)
            cur = {"sign": 0, "x0": x[i], "area": 0.0, "pts": [i]}
            continue
        if s == sj or sj == 0:
            cur["area"] += (x[i] - x[j]) * (d[i] + d[j]) / 2
            cur["pts"].append(i)
            if sj == 0:
                cur["sign"] = s
            continue
        xc = x[j] + (x[i] - x[j]) * d[j] / (d[j] - d[i])  # crossing
        cur["area"] += (xc - x[j]) * d[j] / 2
        cur["x1"] = xc
        segs.append(cur)
        cur = {"sign": s, "x0": xc, "area": (x[i] - xc) * d[i] / 2, "pts": [i]}
    if cur is not None:
        cur["x1"] = x[-1]
        segs.append(cur)
    return segs


def _area_se(xs: np.ndarray, sd: np.ndarray, x0: float, x1: float) -> float:
    """Prism's SE of the area between x0 and x1 (verified, Prism 11.1, E-audit4, four tables with unequal
    SD, N and X steps): each trapezoid adds (width / 2)^2 (SD_a^2 + SD_b^2), with the SD of its two
    points (from the replicates, or the entered SD, or SEM x sqrt(N)), the trapezoids taken as
    independent."""
    var = 0.0
    for a in range(len(xs) - 1):
        w = min(xs[a + 1], x1) - max(xs[a], x0)
        if w > 0:
            var += (w / 2) ** 2 * (sd[a] ** 2 + sd[a + 1] ** 2)
    return math.sqrt(var)


def _area_ci(area: float, se: float) -> dict:
    """95 % (normal) interval of an area, its lower end not below 0 (verified)."""
    z = stats.norm.ppf(0.975)
    return {"lower": max(0.0, area - z * se), "upper": area + z * se, "level": 95.0}


def _curve_points(x, ys, sds) -> list[tuple]:
    """The complete records (X, Y, SD) of one data set, sorted by X (stable, so tied X keep their row
    order). Sorting the records together makes the areas, their SEs and the peak bounds independent of
    the row order: trapezoids between rows taken in table order have negative widths where X falls,
    which cancels terms of the SE. Prism does the same (verified, Prism 11.1, third external review
    probe: X = 2, 1, 0 gives the area, SE, interval and peak bounds of X = 0, 1, 2)."""
    pts = [((x[r] if x is not None else r + 1.0), float(v), sds[r] if sds is not None and r < len(sds) else None)
           for r, v in enumerate(ys)
           if v is not None and math.isfinite(v) and (x is None or (x[r] is not None and math.isfinite(x[r])))]
    return sorted(pts, key=lambda p: p[0])


def _merge_shared_x(pts: list[tuple]) -> tuple[list[tuple], bool]:
    """Records sorted by X with the ones sharing an X replaced by one record at that X with the mean of
    their Y values (Prism 11.1, E-audit6: X = 1, 2, 2, 3 with Y = 1, 2, 40, 5 has its peak at Y = 21, and
    two points at one X are TOO_FEW_POINTS, with the warning AVERAGE_Y_VALUES_OF_SHARED_X). The merged
    record has no SD (how Prism combines entered SDs at one X is not verified), so such a curve has no
    SE. Returns (records, whether any were merged)."""
    out: list[tuple] = []
    merged = False
    for xv, group in itertools.groupby(pts, key=lambda p: p[0]):
        g = list(group)
        if len(g) == 1:
            out.append(g[0])
        else:
            merged = True
            out.append((xv, float(np.mean([p[1] for p in g])), None))
    return out, merged


def area_under_curve(params: dict, x, sets, titles: list[str] | None = None) -> dict:
    """x: X values (None: row numbers 1, 2, ...); sets: Y columns; titles: their names (default A, B,
    ...); params["_sds"] (optional): each data set's SD per row (replicates or entered SD/SEM and N),
    for the SE of the areas. A data set without a complete (X, Y) record reports TOO_FEW_POINTS and
    the others are computed (verified, Prism 11.1, third external review probe: an empty second data
    set; a single point, fourth external review H23)."""
    calc = params.get("calc", {})
    base, peak = calc.get("baseline", {}), calc.get("peak", {})
    pos_only = peak.get("calcPositivePeaksOnly", True)
    amp = peak.get("height", {}).get("minimumAmplitudePercentage", 10.0) / 100 \
        if peak.get("height", {}).get("definePeakByAmplitudePercentage", True) else 0.0
    min_units = peak.get("height", {}).get("minimumYUnitCount", 0.0)
    narrow = peak.get("width", {}).get("ignoreNarrowPeak", False)
    adj = peak.get("width", {}).get("adjacentPointCount", 2)
    warn = []
    samples = {}
    all_sds = params.get("_sds")
    for si, ys in enumerate(sets):
        sds = all_sds[si] if all_sds is not None and si < len(all_sds) else None
        pts, merged = _merge_shared_x(_curve_points(x, ys, sds))
        if merged and "AVERAGE_Y_VALUES_OF_SHARED_X" not in warn:
            warn.append("AVERAGE_Y_VALUES_OF_SHARED_X")
        title = titles[si] if titles is not None and si < len(titles) else chr(65 + si)
        if len(pts) < 2:  # no curve without two points: one point is TOO_FEW_POINTS too (Prism 11.1, E-audit6)
            samples[f"col{si}"] = {"id": {"col": {"title": title, "idx": si}}, "value": {"status": "TOO_FEW_POINTS"}}
            continue
        xs = np.array([p[0] for p in pts])
        yv = np.array([p[1] for p in pts])
        # the SE of the areas: only when every point has an SD
        sd = np.array([p[2] for p in pts], float) if sds is not None and pts and \
            all(p[2] is not None and math.isfinite(p[2]) for p in pts) else None
        if base.get("useSpecificValue", True):
            b = float(base.get("value", 0.0))
        else:
            k1, k2 = base.get("firstRowsMeanCount", 1), base.get("lastRowsMeanCount", 0)
            b = float(np.mean(np.concatenate([yv[:k1], yv[len(yv) - k2:] if k2 else yv[:0]])))
        d = yv - b
        segs = _segments(xs, d)
        rng = float(yv.max() - yv.min())
        total = sum(abs(s["area"]) for s in segs)
        peaks = []
        for s in segs:
            if s["sign"] == 0 or (pos_only and s["sign"] < 0):
                continue
            h = max(abs(d[i]) for i in s["pts"])
            if h < amp * rng or h < min_units or (narrow and len(s["pts"]) < adj):
                continue
            ip = max(s["pts"], key=lambda i: abs(d[i]))
            peak = {"firstX": float(s["x0"]), "lastX": float(s["x1"]), "peakX": float(xs[ip]), "peakY": float(yv[ip]),
                    "area": abs(s["area"]), "_sign": s["sign"]}
            if sd is not None:
                se = _area_se(xs, sd, s["x0"], s["x1"])
                peak.update(areaStdError=se, areaConfidenceInterval=_area_ci(abs(s["area"]), se))
            peaks.append(peak)
        pos_area = sum(p["area"] for p in peaks if p["_sign"] > 0)
        neg_area = sum(p["area"] for p in peaks if p["_sign"] < 0)
        tpa = pos_area + neg_area
        summary = {"baseline": b, "peakCount": len(peaks)}
        if not pos_only:
            summary.update({"positivePeakArea": pos_area, "negativePeakArea": neg_area})
        summary["totalArea"] = total
        if sd is not None:
            se = _area_se(xs, sd, float(xs[0]), float(xs[-1]))
            summary.update(totalAreaStdError=se, totalAreaConfidenceInterval=_area_ci(total, se))
        if not pos_only:
            summary["netArea"] = pos_area - neg_area
        summary["totalPeakArea"] = tpa
        if sd is not None:
            se = math.sqrt(sum(p["areaStdError"] ** 2 for p in peaks))
            summary.update(totalPeakAreaStdError=se, totalPeakAreaConfidenceInterval=_area_ci(tpa, se))
        for p in peaks:
            p.pop("_sign")
            # peaks of no area at all (points at one X): no share of the total to report, never 0 / 0
            p["areaPercentage"] = 100 * p["area"] / tpa if tpa else "undefined"
        samples[f"col{si}"] = {"id": {"col": {"title": title, "idx": si}},
                               "value": {"status": "VALID", "summary": summary,
                                         "peaks": {f"Peak {k + 1}": p for k, p in enumerate(peaks)}}}
    if x is None:
        warn.append("ROW_NUMBERS_AS_X")
    return {"status": {"error": "VALID", "warning": warn}, "samples": samples}
