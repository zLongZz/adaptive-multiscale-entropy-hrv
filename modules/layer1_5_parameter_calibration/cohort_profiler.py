from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.append(str(Path(__file__).parents[2]))
from modules.core.logger import log_info, log_warning
from modules.layer2_rr_extraction.advanced_rr_detector import AdvancedRRExtractor
from .literature_priors import LiteraturePriors as LP

@dataclass
class CohortProfile:
    n_samples_requested: int = 0
    n_samples_detected: int = 0
    pilot_md_used: float = 0.0
    test_lead: str = 'II'
    hr_median: float = float('nan')
    hr_mean: float = float('nan')
    hr_iqr: float = float('nan')
    hr_p10: float = float('nan')
    hr_p25: float = float('nan')
    hr_p75: float = float('nan')
    hr_p90: float = float('nan')
    filter_rate_median: float = float('nan')
    filter_rate_p90: float = float('nan')
    cv_median: float = float('nan')
    cv_iqr: float = float('nan')
    recommended_md_center: float = float('nan')
    consistent_with_literature: bool = True
    quality_ok: bool = True
    warnings: List[str] = field(default_factory=list)
    per_sample: List[Dict[str, Any]] = field(default_factory=list)
    seed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary_lines(self) -> List[str]:
        return [f'Cohort Profile (n={self.n_samples_detected}/{self.n_samples_requested}, pilot_md={self.pilot_md_used:.3f}, lead={self.test_lead})', f'  HR:       median={self.hr_median:.1f} bpm  [P10={self.hr_p10:.1f}  P90={self.hr_p90:.1f}  IQR={self.hr_iqr:.1f}]', f'  Filter:   median={self.filter_rate_median:.3f}  P90={self.filter_rate_p90:.3f}', f'  RR CV:    median={self.cv_median:.3f}  IQR={self.cv_iqr:.3f}', f'  → recommended md_center = {self.recommended_md_center:.3f} s', f'  consistent_with_literature = {self.consistent_with_literature}, quality_ok = {self.quality_ok}'] + [f'  [WARN] {w}' for w in self.warnings]

def _select_pilot_samples(metadata: pd.DataFrame, nyha_col: str, total_n: int, seed: int=20260421) -> List[str]:
    from .pipeline_integration import select_calibration_samples
    return select_calibration_samples(metadata=metadata, nyha_col=nyha_col, total_n=total_n, seed=seed, exclude=None)

class CohortProfiler:

    def __init__(self, data_loader, config=None):
        self.data_loader = data_loader
        self.config = config
        self.metadata = data_loader.locator.metadata
        self.nyha_col = data_loader.locator._nyha_col

    def profile(self, pilot_samples: Optional[List[str]]=None, pilot_md: Optional[float]=None, test_lead: Optional[str]=None, total_n: Optional[int]=None, seed: int=20260421) -> CohortProfile:
        if pilot_md is None:
            pilot_md = LP.MIN_DISTANCE_PILOT_CONSERVATIVE
        if test_lead is None:
            test_lead = getattr(self.config, 'stage1_test_lead', 'II') if self.config is not None else 'II'
        if total_n is None:
            total_n = 6 * LP.PILOT_N_PER_GROUP
        log_info('\n' + '=' * 60)
        log_info('[Layer 1.5] Stage 0: Cohort Pilot Profiling')
        log_info('=' * 60)
        if pilot_samples is None:
            pilot_samples = _select_pilot_samples(self.metadata, self.nyha_col, total_n=total_n, seed=seed)
        log_info(f'[Layer 1.5] Pilot samples: {len(pilot_samples)} (pilot_md={pilot_md:.3f}, lead={test_lead})')
        per_sample = self._run_detections(pilot_samples, pilot_md, test_lead)
        if len(per_sample) == 0:
            log_warning('[Layer 1.5] Pilot 无任何有效检测结果，退回文献 fallback')
            profile = CohortProfile(n_samples_requested=len(pilot_samples), n_samples_detected=0, pilot_md_used=pilot_md, test_lead=test_lead, recommended_md_center=LP.MIN_DISTANCE_PRIOR_CENTER, consistent_with_literature=False, quality_ok=False, warnings=['No valid detections in pilot; falling back to literature center'], seed=int(seed))
            for line in profile.summary_lines():
                log_info(line)
            return profile
        profile = self._aggregate(per_sample, pilot_samples, pilot_md, test_lead, seed)
        for line in profile.summary_lines():
            log_info(line)
        return profile

    def _run_detections(self, pilot_samples: List[str], pilot_md: float, test_lead: str) -> List[Dict[str, Any]]:
        extractor = AdvancedRRExtractor(
            fs=200.0,
            detector_mode=getattr(self.config, 'rr_detector_mode', 'robust'),
            chunk_duration_sec=getattr(self.config, 'rr_chunk_sec', 3600.0),
            chunk_overlap_sec=getattr(self.config, 'rr_chunk_overlap_sec', 10.0),
            polarity_mode=getattr(self.config, 'rr_polarity_mode', 'auto'),
        )
        per_sample = []
        for sid in pilot_samples:
            nyha = self._safe_nyha(sid)
            try:
                sample_data = self.data_loader.load_single_sample(sid)
            except Exception as exc:
                log_warning(f'[Layer 1.5] sample {sid} load failed: {exc}')
                continue
            if sample_data is None:
                continue
            lead_signal = sample_data.get('lead_data', {}).get(test_lead)
            if lead_signal is None:
                continue
            r_peaks = extractor.find_r_peaks(lead_signal, min_distance=pilot_md)
            if len(r_peaks) < 2:
                continue
            r_times = r_peaks / extractor.fs
            rr_vals = np.diff(r_times)
            rr_min, rr_max = (0.3, 2.0)
            valid = (rr_vals >= rr_min) & (rr_vals <= rr_max)
            rr_filt = rr_vals[valid]
            n_filtered = len(rr_vals) - len(rr_filt)
            if len(rr_filt) == 0:
                continue
            mean_rr = float(np.mean(rr_filt))
            hr_mean = 60.0 / mean_rr if mean_rr > 0 else float('nan')
            hr_cv = float(np.std(rr_filt) / mean_rr) if mean_rr > 0 else float('nan')
            filter_rate = float(n_filtered / (len(rr_filt) + n_filtered)) if len(rr_filt) + n_filtered > 0 else 0.0
            per_sample.append({'sample_id': sid, 'nyha_grade': nyha, 'n_rr': int(len(rr_filt)), 'hr_mean': hr_mean, 'hr_cv': hr_cv, 'filter_rate': filter_rate})
        return per_sample

    def _safe_nyha(self, sid: str) -> str:
        try:
            if sid in self.metadata.index:
                return str(self.metadata.loc[sid, self.nyha_col])
        except Exception:
            pass
        return 'unknown'

    def _aggregate(self, per_sample: List[Dict[str, Any]], pilot_samples: List[str], pilot_md: float, test_lead: str, seed: int) -> CohortProfile:
        hrs = np.array([s['hr_mean'] for s in per_sample if np.isfinite(s['hr_mean'])])
        fils = np.array([s['filter_rate'] for s in per_sample if np.isfinite(s['filter_rate'])])
        cvs = np.array([s['hr_cv'] for s in per_sample if np.isfinite(s['hr_cv'])])
        hr_median = float(np.median(hrs)) if hrs.size else float('nan')
        hr_mean = float(np.mean(hrs)) if hrs.size else float('nan')
        hr_p10 = float(np.percentile(hrs, 10)) if hrs.size else float('nan')
        hr_p25 = float(np.percentile(hrs, 25)) if hrs.size else float('nan')
        hr_p75 = float(np.percentile(hrs, 75)) if hrs.size else float('nan')
        hr_p90 = float(np.percentile(hrs, 90)) if hrs.size else float('nan')
        hr_iqr = hr_p75 - hr_p25 if hrs.size else float('nan')
        fil_median = float(np.median(fils)) if fils.size else float('nan')
        fil_p90 = float(np.percentile(fils, 90)) if fils.size else float('nan')
        cv_median = float(np.median(cvs)) if cvs.size else float('nan')
        cv_q = float(np.percentile(cvs, 75) - np.percentile(cvs, 25)) if cvs.size else float('nan')
        md_center = self._derive_md_center(hr_median, hr_p90)
        warnings: List[str] = []
        consistent = LP.HR_ACCEPTABLE[0] <= hr_median <= LP.HR_ACCEPTABLE[1] if np.isfinite(hr_median) else False
        quality_ok = fil_median < LP.FILTER_WARNING if np.isfinite(fil_median) else False
        if not consistent:
            warnings.append(f'Cohort HR median {hr_median:.1f} bpm outside literature acceptable {LP.HR_ACCEPTABLE}; md_center may shift accordingly.')
        if not quality_ok:
            warnings.append(f'Cohort filter rate median {fil_median:.3f} exceeds FILTER_WARNING {LP.FILTER_WARNING}; signal quality suspect.')
        if np.isfinite(hr_median) and hr_median > LP.HR_WARNING_HIGH:
            warnings.append(f'Cohort HR median {hr_median:.1f} > WARNING_HIGH {LP.HR_WARNING_HIGH} bpm; possible T-wave over-detection even at pilot_md={pilot_md:.3f}.')
        return CohortProfile(n_samples_requested=len(pilot_samples), n_samples_detected=len(per_sample), pilot_md_used=float(pilot_md), test_lead=test_lead, hr_median=hr_median, hr_mean=hr_mean, hr_iqr=hr_iqr, hr_p10=hr_p10, hr_p25=hr_p25, hr_p75=hr_p75, hr_p90=hr_p90, filter_rate_median=fil_median, filter_rate_p90=fil_p90, cv_median=cv_median, cv_iqr=cv_q, recommended_md_center=md_center, consistent_with_literature=consistent, quality_ok=quality_ok, warnings=warnings, per_sample=per_sample, seed=int(seed))

    @staticmethod
    def _derive_md_center(hr_median: float, hr_p90: float) -> float:
        if not np.isfinite(hr_median) or not np.isfinite(hr_p90) or hr_median <= 0 or (hr_p90 <= 0):
            return LP.MIN_DISTANCE_PRIOR_CENTER
        standard_hr = 72.0
        md_adjustment = (60.0 / hr_median - 60.0 / standard_hr) * 0.5
        md_center = LP.MIN_DISTANCE_PRIOR_CENTER + md_adjustment
        safe_upper = 60.0 / hr_p90 * 0.85
        upper_bound = min(safe_upper, LP.MIN_DISTANCE_PHYSIOLOGICAL_MAX)
        lower_bound = LP.MIN_DISTANCE_PHYSIOLOGICAL_MIN
        md_center = max(lower_bound, min(md_center, upper_bound))
        return round(md_center, 3)
__all__ = ['CohortProfile', 'CohortProfiler']
