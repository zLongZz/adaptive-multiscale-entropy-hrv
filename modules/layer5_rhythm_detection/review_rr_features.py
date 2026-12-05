"""Window-level RR-only descriptors; inputs use seconds and recording-relative time.

No clinical, outcome or entropy inputs. With no P-wave information an RR label
is a screening decision. Cleaned descriptors exclude locally deviant intervals
for feature generation only; they never alter the project RR series.
"""
import numpy as np
from numba import njit

FEATURE_NAMES = [
    "pRR31", "cv", "mean_rr_s", "prr31_global", "prr80_global", "prr150_global",
    "rr_phys_outside", "turning_fraction", "tie_fraction", "corr_rr_lag1",
    "corr_rr_lag2", "corr_diff_lag1", "local_outlier_fraction",
    "short_long_fraction", "clean_pair_fraction", "clean_prr31", "clean_prr80",
    "clean_cv", "clean_turning_fraction", "minute_high_prr_fraction",
    "minute_low_prr_fraction", "minute_prr_iqr", "minute_cv_median",
    "minute_cv_iqr", "minute_high_cv_fraction", "relative_minute_mean_iqr",
    "delta_pattern_concentration", "delta_pattern_max_fraction",
    "minute_af_rule_fraction", "minute_sinus_rule_fraction",
    "clean_corr_rr_lag1", "clean_corr_rr_lag2"
]

@njit(cache=True)
def _correlation(sums):
    count, xsum, ysum, x2sum, y2sum, xysum = sums
    if count < 4:
        return 0.0
    variance_product = max(x2sum - xsum * xsum / count, 0.0) * max(y2sum - ysum * ysum / count, 0.0)
    return (xysum - xsum * ysum / count) / np.sqrt(variance_product) if variance_product > 1e-16 else 0.0

@njit(cache=True, inline="always")
def _update(sums, x, y):
    sums[0] += 1
    sums[1] += x
    sums[2] += y
    sums[3] += x*x
    sums[4] += y*y
    sums[5] += x*y

@njit(cache=True, inline="always")
def _middle_four(a, b, c, d):
    return (a+b+c+d - max(max(a,b),max(c,d)) - min(min(a,b),min(c,d))) * 0.5

@njit(cache=True)
def extract_window(rr_seconds, rr_timestamps_seconds):
    """Compute 32 features from 1-D RR and monotonically increasing RR timestamps."""
    rr, ts = rr_seconds, rr_timestamps_seconds
    n = len(rr)
    out = np.full(32, np.nan)
    if n < 10 or len(ts) != n:
        return out
    first_minute = int(np.floor(ts[0] / 60.0))
    last_minute = int(np.floor(ts[-1] / 60.0))
    minute_n = last_minute - first_minute + 1
    count = np.zeros(minute_n)
    minute_pairs31 = np.zeros(minute_n)
    msum = np.zeros(minute_n)
    msq = np.zeros(minute_n)
    totals = np.zeros(5)
    corr = np.zeros((5,6))
    bins = np.zeros((23,23))
    nturn = ntied = nout = npair = ntrip = nclean_turn = nclean = nshortlong = 0.
    global31 = global80 = global150 = clean31 = clean80 = 0.
    prev_clean = prev2_clean = False
    prev_minute = -1
    old_diff_bin = 0
    prev_diff = 0.
    for i in range(n):
        v = np.float64(rr[i])
        totals[0] += v
        totals[1] += v*v
        minute = int(np.floor(np.float64(ts[i]) / 60.0)) - first_minute
        count[minute] += 1
        msum[minute] += v
        msq[minute] += v*v
        inside = .25 <= v <= 2.5
        if not inside:
            nout += 1.
        baseline = v
        if 2 <= i < n-2:
            baseline = _middle_four(np.float64(rr[i-2]),np.float64(rr[i-1]),np.float64(rr[i+1]),np.float64(rr[i+2]))
        normal = inside and (.75 * baseline <= v <= 1.25 * baseline)
        if normal:
            nclean += 1.
            totals[2] += v
            totals[3] += v*v
        if i >= 2 and i < n-3:
            reference = _middle_four(np.float64(rr[i-2]),np.float64(rr[i-1]),np.float64(rr[i+2]),np.float64(rr[i+3]))
            following = np.float64(rr[i+1])
            if v < .80*reference and following > 1.18*reference and 1.70*reference <= v+following <= 2.30*reference:
                nshortlong += 1.
        if i >= 1:
            prev = np.float64(rr[i-1])
            delta = v-prev
            absolute = abs(delta)
            over31 = absolute*1000. >= 31.
            over80 = absolute*1000. >= 80.
            global31 += over31
            global80 += over80
            global150 += absolute*1000. >= 150.
            ntied += absolute < .0025
            _update(corr[0],v,prev)
            if minute == prev_minute:
                minute_pairs31[minute] += over31
            if normal and prev_clean:
                npair += 1.
                clean31 += over31
                clean80 += over80
                _update(corr[3],v,prev)
            delta_bin = int(np.rint(max(-.22,min(.22,delta))/.020)) + 11
            if i >= 2:
                bins[old_diff_bin,delta_bin] += 1.
                _update(corr[1],v,np.float64(rr[i-2]))
                _update(corr[2],delta,prev_diff)
                turn = delta*prev_diff < 0
                nturn += turn
                if normal and prev_clean and prev2_clean:
                    ntrip += 1.
                    nclean_turn += turn
                    _update(corr[4],v,np.float64(rr[i-2]))
            old_diff_bin = delta_bin
            prev_diff = delta
        prev_minute = minute
        prev2_clean, prev_clean = prev_clean, normal
    mean = totals[0]/n
    cv = np.sqrt(max(0.,totals[1]/n - mean*mean))/mean
    valid_minute = count >= 10
    if ts[-1] == last_minute*60:
        valid_minute[-1] = False
    if np.any(valid_minute):
        cnt = count[valid_minute]
        ps = minute_pairs31[valid_minute] / (cnt-1) * 100.
        means = msum[valid_minute]/cnt
        cvs = np.sqrt(np.maximum(msq[valid_minute]/cnt - means*means,0.))/means
    else:
        ps = np.array([100.*global31/(n-1)])
        means = np.array([mean])
        cvs = np.array([cv])
    p = np.median(ps) if n>300 else 100.*global31/(n-1)
    out[0:6] = np.array([p,cv,mean,100.*global31/(n-1),100.*global80/(n-1),100.*global150/(n-1)])
    out[6:15] = np.array([nout/n,nturn/(n-2),ntied/(n-1),_correlation(corr[0]),_correlation(corr[1]),_correlation(corr[2]),1.-nclean/n,nshortlong/max(n-5,1),npair/(n-1)])
    if npair > 0:
        out[15] = 100.*clean31/npair
        out[16] = 100.*clean80/npair
    if nclean > 0:
        cm = totals[2]/nclean
        out[17] = np.sqrt(max(0.,totals[3]/nclean - cm*cm))/cm
    if ntrip > 0:
        out[18] = nclean_turn/ntrip
    out[19:26] = np.array([np.mean(ps >= 68.79),np.mean(ps < 40.),np.quantile(ps,.75)-np.quantile(ps,.25),np.median(cvs),np.quantile(cvs,.75)-np.quantile(cvs,.25),np.mean(cvs>=.2),(np.quantile(means,.75)-np.quantile(means,.25))/mean])
    out[26] = np.sum(bins*(bins-1.))/((n-2)*(n-3))
    out[27] = np.max(bins)/(n-2)
    out[28] = np.mean(((ps >= 68.79) & (cvs >= .20)) | ((ps >= 40.) & (cvs >= .25)))
    out[29] = np.mean((ps < 68.79) & (cvs < .2))
    out[30] = _correlation(corr[3])
    out[31] = _correlation(corr[4])
    return out

@njit(cache=True,nogil=True)
def extract_windows(rr,ts,starts,ends):
    result = np.empty((len(starts),32))
    for i in range(len(starts)):
        left, right = np.searchsorted(ts,starts[i]), np.searchsorted(ts,ends[i],side="right")
        result[i] = extract_window(rr[left:right],ts[left:right])
    return result
