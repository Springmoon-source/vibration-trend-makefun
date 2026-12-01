"""Vibration trend classification and onset estimation (make.fun bounty).

Reads one JSON line {"timestamps": [...], "values": [...]} per case from
MAKEFUN_INPUT_DIR, writes {"label": ..., "onset_time": ...} per case to
MAKEFUN_OUTPUT_DIR. Python 3.13 standard library only, deterministic.

Method (all analysis in log space, multiplicative noise becomes additive):
  1. Separate inactive "floor" readings (tiny absolute values, far below the
     series' active level) from active readings.
  2. Rules A/B: <15 active readings, or active span <14 days -> insufficient.
  3. Bin active readings (~60 equal-count bins, bin medians) and search the
     split that best fits a constant+constant (step) or constant+linear
     (rise) model; classify the post-onset shape as sustained_rise /
     step_stable / spike_recovery, or no_change when no shift is real.
     The spike scan rejects windows spanning >20 days (an operating
     level, not a spike); before a rise fit, an operating-level block
     hugging the onset is stripped back to baseline and the fit rerun.
  4. Confirmation guardrails: a change needs >=6 readings spanning >=10d
     before onset and >=7 readings spanning >=14d after it; a clear
     departure only at the very tail (2-5 elevated readings) is rule C ->
     insufficient_data, while a lone glitch / decaying transient / return
     to an earlier high regime is not a departure at all.
  5. Onset = midpoint between the last reading consistent with the pre
     level and the first reading past half the (local) shift.
"""

import json
import math
import os
import sys

_RISE_BAND = 0.15

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- small numeric helpers (stdlib only, deterministic) ---------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mad_sigma(xs, centre):
    return 1.4826 * median([abs(x - centre) for x in xs])


# --- floor / active separation ----------------------------------------------

def active_mask(values):
    """True for active readings. Floor readings are tiny in absolute terms
    (< 0.25) and far below the series' active level (< 0.4x its median).
    Falls back to a log-space gap split when no reading reaches 0.25."""
    n = len(values)
    high = [v for v in values if v >= 0.25]
    if high:
        h = median(high)
        thr = 0.4 * h
        return [not (v < 0.25 and v < thr) for v in values]
    # all values tiny: split at the largest log gap in the lower half
    logs = sorted(math.log(v) for v in values)
    best_gap, best_i = 0.0, -1
    for i in range(len(logs) - 1):
        g = logs[i + 1] - logs[i]
        if g > best_gap and i < len(logs) // 2:
            best_gap, best_i = g, i
    if best_gap > 1.0 and best_i >= 0:
        cut = math.exp(0.5 * (logs[best_i] + logs[best_i + 1]))
        return [v >= cut for v in values]
    return [True] * n


# --- binning -----------------------------------------------------------------

def make_bins(t, y, v, nbins):
    """Equal-count bins of the active readings. Returns list of
    (t_med, y_med, v_med, count)."""
    n = len(t)
    nb = max(1, min(nbins, n))
    bins = []
    for b in range(nb):
        i0 = (b * n) // nb
        i1 = ((b + 1) * n) // nb
        if i1 <= i0:
            continue
        bins.append((median(t[i0:i1]), median(y[i0:i1]),
                     median(v[i0:i1]), i1 - i0))
    return bins


def prefix_sums(bins):
    """Prefix sums over bins for weighted SSE fits (weight = bin count)."""
    w, wt, wy, wyy, wtt, wty = [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]
    for (tb, yb, _vb, c) in bins:
        w.append(w[-1] + c)
        wt.append(wt[-1] + c * tb)
        wy.append(wy[-1] + c * yb)
        wyy.append(wyy[-1] + c * yb * yb)
        wtt.append(wtt[-1] + c * tb * tb)
        wty.append(wty[-1] + c * tb * yb)
    return w, wt, wy, wyy, wtt, wty


def seg_sse_const(ps, a, b):
    """SSE of a constant fit over bins [a, b)."""
    w, _, wy, wyy, _, _ = ps
    n = w[b] - w[a]
    if n <= 0:
        return 0.0
    s = wy[b] - wy[a]
    ss = wyy[b] - wyy[a]
    return max(0.0, ss - s * s / n)


def seg_sse_linear(ps, a, b):
    """SSE of a linear (in t) fit over bins [a, b); falls back to constant
    when the time spread is zero."""
    w, wt, wy, wyy, wtt, wty = ps
    n = w[b] - w[a]
    if n <= 0:
        return 0.0
    st = wt[b] - wt[a]
    sy = wy[b] - wy[a]
    stt = wtt[b] - wtt[a]
    sty = wty[b] - wty[a]
    ss = wyy[b] - wyy[a]
    den = n * stt - st * st
    if abs(den) < 1e-12:
        return max(0.0, ss - sy * sy / n)
    # SSE = Syy - (n*Sty^2 - 2*St*Sy*Sty + Stt*Sy^2) / (n*Stt - St^2)
    num = n * sty * sty - 2.0 * st * sy * sty + stt * sy * sy
    return max(0.0, ss - num / den)


def seg_mean(ps, a, b):
    w, _, wy, _, _, _ = ps
    n = w[b] - w[a]
    return (wy[b] - wy[a]) / n if n > 0 else 0.0


def seg_slope(ps, a, b):
    """Slope of the weighted linear fit over bins [a, b)."""
    w, wt, wy, _, wtt, wty = ps
    n = w[b] - w[a]
    if n <= 0:
        return 0.0
    st = wt[b] - wt[a]
    sy = wy[b] - wy[a]
    stt = wtt[b] - wtt[a]
    sty = wty[b] - wty[a]
    den = n * stt - st * st
    if abs(den) < 1e-12:
        return 0.0
    return (n * sty - st * sy) / den


def _clean_blocks_before_rise(bins, pre_r, last_r):
    """Detect an operating-level block hugging a rise's onset and replace
    its bins with the pre-block baseline level, then the caller re-fits
    the rise shape on the cleaned series. A block is an abrupt step up
    (>=0.20 log) from a stable baseline, then a flat plateau of >=3 bins
    spanning >=6 days, after which the level climbs further (the rise
    itself). Two guards keep genuine rises out: the block must start
    from the baseline (pre-block level within 0.20 of pre_r, so a block
    sitting mid-rise, on top of an already-climbing level, is not
    touched), and the plateau must span >=6 days (short flat stretches
    of 4-5 days on a slow rise or from a glitch cluster are noise, not
    blocks). Single pass only: cleaning iterates would eat the rise
    itself, since the bins after a cleaned block look like another
    block starting from the cleaned baseline."""
    yb = [b[1] for b in bins]
    nb = len(bins)
    if last_r - pre_r < 0.25:
        return None
    for j in range(2, nb - 2):
        pre3 = yb[max(0, j - 3):j]
        if len(pre3) < 2:
            continue
        if max(pre3) - min(pre3) > 0.25:
            continue  # pre-jump baseline not stable
        base = median(pre3)
        if abs(base - pre_r) > 0.20:
            continue  # must start from the baseline, not mid-rise
        if yb[j] - base < 0.20:
            continue
        k = j
        while k + 1 < nb and abs(yb[k + 1] - yb[j]) < 0.15:
            k += 1
        if k - j + 1 < 3:
            continue
        if max(yb[j:k + 1]) - min(yb[j:k + 1]) > 0.20:
            continue
        if bins[k][0] - bins[j][0] < 6.0:
            continue  # too short to be a block
        if k + 1 >= nb:
            continue
        if max(yb[k + 1:]) - yb[j] < 0.25:
            continue
        yb = list(yb)
        for i in range(j, k + 1):
            yb[i] = base
        return [(tb, yb[i], vb, c) for i, (tb, _y, vb, c) in enumerate(bins)]
    return None


def _rise_fit(bins):
    """Fit a sustained rise as y = a + b*g((t-tau)/D): the pre level is
    constant, then the level climbs along shape g to a plateau. Grid over
    onset tau, duration D and six shapes (linear, decelerating sqrt,
    accelerating square, exp, fast-then-slow, slow-then-fast kink); the
    remaining (a, b) come from least squares. Returns (tau, sse). A
    single-hinge fit is biased when the true shape is decelerating or
    two-stage, so model selection over shapes is what pins tau down."""
    tb = [b[0] for b in bins]
    yb = [b[1] for b in bins]
    nb = len(bins)

    def g(shape, u):
        if u <= 0.0:
            return 0.0
        if u >= 1.0:
            return 1.0
        if shape == 0:      # linear
            return u
        if shape == 1:      # decelerating
            return math.sqrt(u)
        if shape == 2:      # accelerating
            return u * u
        if shape == 3:      # exp
            return (math.exp(2.0 * u) - 1.0) / (math.exp(2.0) - 1.0)
        if shape == 4:      # fast then slow
            return 1.5 * u if u <= 0.5 else 0.75 + 0.5 * (u - 0.5)
        return 0.5 * u if u <= 0.5 else 0.25 + 1.5 * (u - 0.5)

    span = tb[-1] - tb[0]
    ds = [d for d in (3.0, 5.0, 8.0, 12.0, 18.0, 25.0, 35.0, 50.0, 75.0, 110.0)
          if d <= span * 1.5]
    if not ds:
        ds = [span]
    per_tau = {}
    for ti in range(2, nb - 2):
        tau = tb[ti]
        for d in ds:
            for shape in range(6):
                xs = [g(shape, (t - tau) / d) for t in tb]
                n = nb
                sx = sum(xs)
                sy = sum(yb)
                sxx = sum(x * x for x in xs)
                sxy = sum(x * y for x, y in zip(xs, yb))
                den = n * sxx - sx * sx
                if abs(den) < 1e-12:
                    continue
                b = (n * sxy - sx * sy) / den
                a = (sy - b * sx) / n
                if b <= 0:
                    continue
                sse = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, yb))
                if tau not in per_tau or sse < per_tau[tau]:
                    per_tau[tau] = sse
    if not per_tau:
        return None, None
    # The SSE curve is flat near the minimum when the rise starts slowly:
    # an earlier tau with a flat early segment fits almost as well. The
    # onset is the LATEST tau still within noise of the best fit.
    smin = min(per_tau.values())
    band = smin * (1.0 + _RISE_BAND)
    tau = max(t for t, s in per_tau.items() if s <= band)
    return tau, per_tau[tau]


def _step_onset(t, y, pre_med, post_bins, times, s, sigma):
    """Onset for a step/spike: midpoint between the last reading consistent
    with the pre level and the first reading past half the local shift,
    with the threshold floored at 3 sigma so noise cannot trigger it."""
    m = len(post_bins)
    post0 = median([yb for (_, yb, _, _) in post_bins[:max(1, m // 3)]])
    delta_local = post0 - pre_med
    thr = pre_med + max(0.5 * delta_local, 3.0 * sigma)
    split_time = 0.5 * (times[s - 1] + times[s]) if 0 < s < len(times) else times[0]
    start_i = 0
    while start_i < len(t) and t[start_i] < split_time:
        start_i += 1
    j = start_i
    while j < len(t) and y[j] <= thr:
        j += 1
    if j < len(t) and j > 0:
        return 0.5 * (t[j - 1] + t[j])
    if j == 0:
        return t[0]
    return split_time


def _hinge_tau(t, v, space):
    """Single-hinge fit y = a + b*max(0, t-tau) on the raw active readings;
    returns the tau minimising SSE (0.5-day grid)."""
    best = None
    for tau10 in range(int(t[0] * 10), int(t[-1] * 10) + 1, 5):
        tau = tau10 / 10.0
        xs = [max(0.0, x - tau) for x in t]
        ys = [math.log(y) if space == "log" else y for y in v]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys))
        b = sxy / sxx if sxx > 0 else 0.0
        a = my - b * mx
        sse = sum((yy - (a + b * x)) ** 2 for x, yy in zip(xs, ys))
        if best is None or sse < best[0]:
            best = (sse, tau)
    return best[1]


def _transition_width(bins, pre_med, last_med):
    """25%-75% transition width of the level shift, measured between bin
    centres: t75 is the first confirmed crossing of L75, t25 the last
    below-L25 bin before it. A step crosses within one bin interval, a
    rise takes several. Returns (width, t75, t25); width 0.0 when no
    below-L25 bin precedes t75."""
    if last_med <= pre_med + 0.05:
        return None, None, None
    l25 = pre_med + 0.25 * (last_med - pre_med)
    l75 = pre_med + 0.75 * (last_med - pre_med)
    yb = [b[1] for b in bins]
    tb = [b[0] for b in bins]
    j75 = None
    for j in range(len(bins) - 1):
        if yb[j] > l75 and yb[j + 1] > l75:
            j75 = j
            break
    if j75 is None:
        return None, None, None
    j25 = None
    for j in range(j75 - 1, -1, -1):
        if yb[j] <= l25:
            j25 = j
            break
    if j25 is None:
        return 0.0, tb[j75], tb[j75]
    return tb[j75] - tb[j25], tb[j75], tb[j25]


def _spike_scan(bins, cum, t):
    """Search a bump window [a, b) over bins: elevated inside, baseline on
    both sides, bump-shaped (rises then falls) inside. Returns the bin
    window (a, b) or None."""
    nb = len(bins)
    yb = [b[1] for b in bins]
    # prefix sums of bin medians (unweighted) for a fast mean scan
    pre = [0.0]
    for x in yb:
        pre.append(pre[-1] + x)
    cands = []
    for a in range(nb):
        if cum[a] < 6:
            continue
        for b in range(a + 1, nb + 1):
            if nb - b < 2:
                continue
            if cum[b] - cum[a] < 3:
                continue
            if bins[b - 1][0] - bins[a][0] < 2.0:
                continue
            # Width guardrail: a genuine spike is a multi-day elevation,
            # not a sustained regime. A window spanning more than 20 days
            # is an operating level, however high it sits.
            if bins[b - 1][0] - bins[a][0] > 20.0:
                continue
            # a one-bin window is a spike only if that bin spans >=2 days
            if b - a == 1 and t[cum[b] - 1] - t[cum[a]] < 2.0:
                continue
            n_in = b - a
            n_out = a + (nb - b)
            if n_out == 0:
                continue
            in_mean = (pre[b] - pre[a]) / n_in
            out_mean = (pre[a] + (pre[nb] - pre[b])) / n_out
            score = in_mean - out_mean
            if score > 0.30:
                cands.append((score, a, b))
    cands.sort(reverse=True)
    for (_score, a, b) in cands[:5]:
        in_med = median(yb[a:b])
        pre_med = median(yb[:a]) if a else in_med
        post_med = median(yb[b:]) if b < nb else in_med
        peak = max(yb[a:b])
        # A spike's level is new: if the same level already ran for >=3
        # consecutive bins anywhere else in the series (fully before or
        # fully after the window), it is a recurring operating level,
        # not a spike.
        novel = True
        for j in range(0, nb - 2):
            if not (j + 2 < a or j >= b):
                continue
            if abs(median(yb[j:j + 3]) - in_med) < 0.15:
                novel = False
                break
        if (in_med - pre_med > 0.35 and peak - pre_med > 0.40
                and abs(post_med - pre_med) < 0.35 and novel):
            return (a, b)
    return None


# --- classification ----------------------------------------------------------

def classify(t_all, v_all):
    n = len(t_all)
    if n == 0:
        return "insufficient_data", None
    act = active_mask(v_all)
    t = [t_all[i] for i in range(n) if act[i]]
    v = [v_all[i] for i in range(n) if act[i]]
    na = len(t)
    if na == 0:
        return "insufficient_data", None
    y = [math.log(x) for x in v]

    # Rule A / B (active readings only; glitches during active periods count
    # as active, floor readings do not).
    if na < 15:
        return "insufficient_data", None
    span = t[-1] - t[0]
    if span < 14.0:
        return "insufficient_data", None

    # Noise scale from successive differences of log values.
    diffs = [abs(y[i + 1] - y[i]) for i in range(na - 1)]
    sigma = max(0.02, 1.4826 * median(diffs) / math.sqrt(2.0)) if diffs else 0.05

    # Bin and search the best changepoint under a constant+constant (step)
    # model. A rise is tested afterwards by the post-onset slope, never by
    # letting an unconstrained linear model move the split: an unconstrained
    # line can start far too early on a slow rise.
    nb = max(8, min(60, na // 3))
    bins = make_bins(t, y, v, nb)
    nb = len(bins)
    ps = prefix_sums(bins)
    counts = [c for (_, _, _, c) in bins]
    cum = [0]
    for c in counts:
        cum.append(cum[-1] + c)
    times = [tb for (tb, _, _, _) in bins]

    best = None  # (sse, split)
    for s in range(1, nb):
        n_pre = cum[s]
        n_post = cum[nb] - cum[s]
        if n_pre < 6 or n_post < 7:
            continue
        sse_a = seg_sse_const(ps, 0, s) + seg_sse_const(ps, s, nb)
        if best is None or sse_a < best[0]:
            best = (sse_a, s)
    if best is None:
        return "no_change", None
    _, s = best

    pre_med = seg_mean(ps, 0, s)
    post_med = seg_mean(ps, s, nb)
    delta = post_med - pre_med

    # Post-onset shape (thirds of the post segment, in bins).
    post_bins = bins[s:]
    m = len(post_bins)
    third = max(1, m // 3)
    first_med = median([yb for (_, yb, _, _) in post_bins[:third]])
    last_med = median([yb for (_, yb, _, _) in post_bins[-third:]])
    peak = max(yb for (_, yb, _, _) in post_bins)
    post_iqr = quantile([yb for (_, yb, _, _) in post_bins], 0.75) - \
        quantile([yb for (_, yb, _, _) in post_bins], 0.25)

    # Post-onset slope and its standard error (weighted LS on bin medians,
    # log space), over the post-split segment.
    slope = seg_slope(ps, s, nb)
    slope_se = float("inf")
    if m >= 3:
        sse_lin = seg_sse_linear(ps, s, nb)
        w, wt, _, _, wtt, _ = ps
        n_w = w[nb] - w[s]
        st = wt[nb] - wt[s]
        stt = wtt[nb] - wtt[s]
        sxx = stt - st * st / n_w if n_w > 0 else 0.0
        dof = max(1, m - 2)
        if sxx > 1e-9:
            slope_se = math.sqrt(max(0.0, sse_lin) / dof / sxx)
    post_span = times[-1] - times[s] if m else 0.0

    # --- decide the shape ---------------------------------------------------
    # Rise test against a clean baseline: pre from the first 8% of the span,
    # end from the last 15% (the step split's "pre" is contaminated by the
    # rise itself when the split lands late).
    t0, t1 = times[0], times[-1]
    pre_early = [yb for (tb, yb, _vb, _) in bins
                 if tb < t0 + 0.08 * (t1 - t0)]
    end_late = [yb for (tb, yb, _vb, _) in bins
                if tb > t1 - 0.15 * (t1 - t0)]
    pre_r = median(pre_early) if len(pre_early) >= 2 else pre_med
    last_r = median(end_late) if len(end_late) >= 2 else last_med
    width, _t75, t25 = _transition_width(bins, pre_r, last_r)
    is_rise = False
    if width is not None and last_r - pre_r > 0.20:
        # A step crosses L25->L75 within about one bin interval; a rise
        # takes several. Compare against the local bin spacing. And after
        # the transition a step is flat while a rise keeps climbing: the
        # slope must be measured after t75, not across the transition.
        diffs = sorted(times[j + 1] - times[j] for j in range(nb - 1))
        spacing = diffs[len(diffs) // 2] if diffs else 0.0
        wide = width > max(5.0, 2.5 * spacing)
        j1 = 0
        while j1 < nb and times[j1] < _t75:
            j1 += 1
        if nb - j1 >= 3:
            sl = seg_slope(ps, j1, nb)
        else:
            j0 = 0
            while j0 < nb and times[j0] < t25:
                j0 += 1
            sl = seg_slope(ps, j0, nb) if nb - j0 >= 3 else 1.0
        is_rise = wide and sl > 0
    spike_win = _spike_scan(bins, cum, t)
    is_spike = spike_win is not None
    # Step: level shift significant against the within-segment scatter of
    # bin medians, end level still elevated, post segment consistent.
    sd_pre = mad_sigma([yb for (_, yb, _, _) in bins[:s]], pre_med) if s else sigma
    sd_post = mad_sigma([yb for (_, yb, _, _) in bins[s:]], post_med) if m else sigma
    se_step = math.sqrt(sd_pre * sd_pre / max(1, s)
                        + sd_post * sd_post / max(1, m))
    is_step = (delta > max(0.10, 3.0 * se_step)
               and last_med - pre_med > 0.5 * delta
               and post_iqr < 0.5 * delta + 0.25)

    label = "no_change"
    if is_spike:
        label = "spike_recovery"
    elif is_rise:
        label = "sustained_rise"
    elif is_step:
        label = "step_stable"

    if label == "no_change":
        return _tail_check(t, y, bins, sigma)

    # --- onset ---------------------------------------------------------------
    if label == "sustained_rise":
        tau, _sse = _rise_fit(bins)
        # An operating block hugging the true onset merges with the rise
        # in the shape fit; strip the block's bins back to baseline and
        # re-fit on the cleaned series, so tau lands on the climb.
        cleaned = _clean_blocks_before_rise(bins, pre_r, last_r)
        if cleaned is not None:
            tau2, _sse2 = _rise_fit(cleaned)
            if tau2 is not None:
                tau = tau2
        if tau is not None:
            onset = tau
        else:
            onset = 0.5 * (_hinge_tau(t, v, "value") + _hinge_tau(t, v, "log"))
    elif label == "spike_recovery":
        a, _b = spike_win
        onset = _step_onset(t, y, median([yb for (_, yb, _, _) in bins[:a]])
                            if a else pre_med,
                            bins[a:], times, a, sigma)
    else:
        onset = _step_onset(t, y, pre_med, post_bins, times, s, sigma)
    onset = min(max(onset, t_all[0]), t_all[-1])

    # --- confirmation guardrails --------------------------------------------
    # Counts/spans are judged from the split (or spike window / rise start),
    # not from the refined onset: a late onset estimate must not veto a
    # confirmed change. For a rise the split can land anywhere, so the
    # rise's own start (t25) is the boundary.
    if label == "spike_recovery":
        bound = bins[spike_win[0]][0]
    elif label == "sustained_rise":
        bound = onset
    else:
        bound = 0.5 * (times[s - 1] + times[s]) if 0 < s < nb else times[0]
    pre_idx = [i for i in range(na) if t[i] < bound]
    post_idx = [i for i in range(na) if t[i] >= bound]
    n_pre = len(pre_idx)
    n_post = len(post_idx)
    pre_span = (t[pre_idx[-1]] - t[pre_idx[0]]) if n_pre >= 2 else 0.0
    post_span_raw = (t[-1] - bound) if n_post else 0.0

    if n_pre < 6 or pre_span < 10.0 or n_post < 7 or post_span_raw < 14.0:
        # Not a confirmed change. Decide whether the tail is a real but
        # too-short departure (rule C -> insufficient) or a transient /
        # lone glitch / return to an earlier regime (no departure).
        tail = [y[i] for i in post_idx]
        if len(tail) <= 1:
            return "no_change", None
        tail_med = median(tail)
        tail_last = median(tail[len(tail) // 2:])
        if tail_last - pre_med < 0.15:
            return "no_change", None
        if tail_med - pre_med > 0.12 and len(tail) >= 2:
            earlier = [yb for (tb, yb, _vb, _) in bins[:max(0, s - 1)]]
            if earlier and abs(median(earlier) - tail_med) < 0.15:
                return "no_change", None
            return "insufficient_data", None
        return "no_change", None

    # A flat post level that merely repeats an earlier high regime is not a
    # new step (recurring operating levels).
    if label == "step_stable":
        earlier = [yb for (tb, yb, _vb, _) in bins[:max(0, s - 1)]]
        if earlier and abs(median(earlier) - post_med) < 0.15:
            return "no_change", None

    return label, onset


def _tail_check(t, y, bins, sigma):
    """Rule C detector, run when no change was found: a clear upward
    departure confined to the last 2-5 active readings, with the midpoint
    condition under 7 days, is insufficient_data -- unless it is a lone
    glitch, a decaying transient, or a return to an earlier high regime."""
    na = len(t)
    if na < 15:
        return "insufficient_data", None
    base_med = median(y[:max(6, na - 5)])
    for k in (2, 3, 4, 5):
        if na - k < 15:
            continue
        tail = y[na - k:]
        if median(tail) - base_med < 0.25:
            continue
        if tail[-1] - base_med < 0.15:
            continue  # decaying, not a sustained departure
        first_tail_t = t[na - k]
        last_pre_t = t[na - k - 1]
        if t[-1] - 0.5 * (last_pre_t + first_tail_t) >= 7.0:
            continue
        # return to an earlier high regime? (bins strictly before the tail)
        earlier = [yb for (tb, yb, _vb, _) in bins if tb < first_tail_t]
        if earlier and abs(median(earlier) - median(tail)) < 0.15:
            continue
        return "insufficient_data", None
    return "no_change", None


# --- entry point ---------------------------------------------------------------

def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main(argv):
    if len(argv) >= 3:
        process(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    ins = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in ins:
        stem = fn[:-3]
        process(os.path.join(in_dir, fn), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
