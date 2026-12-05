from typing import List, Optional, Tuple
import numpy as np

class LiteraturePriors:
    MIN_DISTANCE_PHYSIOLOGICAL_MIN: float = 0.28
    MIN_DISTANCE_PHYSIOLOGICAL_MAX: float = 0.55
    MIN_DISTANCE_PRIOR_CENTER: float = 0.55
    MIN_DISTANCE_PILOT_CONSERVATIVE: float = 0.5
    MIN_DISTANCE_GRID_STEP: float = 0.02
    HR_OPTIMAL_RESTING: Tuple[float, float] = (60.0, 85.0)
    HR_ACCEPTABLE: Tuple[float, float] = (50.0, 100.0)
    HR_WARNING_HIGH: float = 110.0
    HR_WARNING_LOW: float = 45.0
    HR_PHYSIOLOGICAL_MIN: float = 30.0
    HR_PHYSIOLOGICAL_MAX: float = 220.0
    CV_OPTIMAL_SINUS: Tuple[float, float] = (0.03, 0.15)
    CV_ACCEPTABLE: Tuple[float, float] = (0.02, 0.2)
    CV_AFIB_WARNING: float = 0.25
    FILTER_OPTIMAL: float = 0.1
    FILTER_ACCEPTABLE: float = 0.2
    FILTER_WARNING: float = 0.3
    PILOT_N_TOTAL: int = 15
    PILOT_N_PER_GROUP: int = 3

    @staticmethod
    def build_md_grid(center: float, n_points: int=5, step: Optional[float]=None, clip_to_physiological: bool=True) -> List[float]:
        if step is None:
            step = LiteraturePriors.MIN_DISTANCE_GRID_STEP
        half = n_points // 2
        raw = [round(center + (i - half) * step, 4) for i in range(n_points)]
        if clip_to_physiological:
            lo = LiteraturePriors.MIN_DISTANCE_PHYSIOLOGICAL_MIN
            hi = LiteraturePriors.MIN_DISTANCE_PHYSIOLOGICAL_MAX
            raw = [max(lo, min(hi, v)) for v in raw]
        seen = set()
        unique = []
        for v in sorted(raw):
            key = round(v, 4)
            if key not in seen:
                seen.add(key)
                unique.append(key)
        return unique

    @staticmethod
    def score_hr_literature_only(avg_hr: float) -> float:
        if not np.isfinite(avg_hr):
            return 0.0
        lo_opt, hi_opt = LiteraturePriors.HR_OPTIMAL_RESTING
        lo_acc, hi_acc = LiteraturePriors.HR_ACCEPTABLE
        lo_warn = LiteraturePriors.HR_WARNING_LOW
        hi_warn = LiteraturePriors.HR_WARNING_HIGH
        if lo_opt <= avg_hr <= hi_opt:
            return 1.0
        if lo_acc <= avg_hr <= hi_acc:
            return 0.7
        if lo_warn <= avg_hr <= hi_warn:
            return 0.4
        return 0.0

    @staticmethod
    def score_hr_adaptive(avg_hr: float, cohort_hr_median: Optional[float]=None, cohort_hr_iqr: Optional[float]=None) -> float:
        if not np.isfinite(avg_hr):
            return 0.0
        if cohort_hr_median is None or cohort_hr_iqr is None or (not np.isfinite(cohort_hr_median)) or (not np.isfinite(cohort_hr_iqr)):
            return LiteraturePriors.score_hr_literature_only(avg_hr)
        lo_lit, hi_lit = LiteraturePriors.HR_OPTIMAL_RESTING
        lo_emp = cohort_hr_median - cohort_hr_iqr / 2.0
        hi_emp = cohort_hr_median + cohort_hr_iqr / 2.0
        lo_best = max(lo_lit, lo_emp)
        hi_best = min(hi_lit, hi_emp)
        if lo_best >= hi_best:
            return LiteraturePriors.score_hr_literature_only(avg_hr)
        lo_acc_lit, hi_acc_lit = LiteraturePriors.HR_ACCEPTABLE
        lo_acc_emp = cohort_hr_median - 1.5 * cohort_hr_iqr
        hi_acc_emp = cohort_hr_median + 1.5 * cohort_hr_iqr
        lo_acc = max(lo_acc_lit, min(lo_acc_emp, lo_best))
        hi_acc = min(hi_acc_lit, max(hi_acc_emp, hi_best))
        lo_warn = LiteraturePriors.HR_WARNING_LOW
        hi_warn = LiteraturePriors.HR_WARNING_HIGH
        if lo_best <= avg_hr <= hi_best:
            return 1.0
        if lo_acc <= avg_hr <= hi_acc:
            return 0.7
        if lo_warn <= avg_hr <= hi_warn:
            return 0.4
        return 0.0

    @staticmethod
    def score_filter_rate(avg_filter_rate: float) -> float:
        if not np.isfinite(avg_filter_rate):
            return 0.0
        if avg_filter_rate < LiteraturePriors.FILTER_OPTIMAL:
            return 1.0
        if avg_filter_rate < LiteraturePriors.FILTER_ACCEPTABLE:
            return 0.7
        if avg_filter_rate < LiteraturePriors.FILTER_WARNING:
            return 0.4
        return 0.0

    @staticmethod
    def score_hr_cv(avg_cv: float) -> float:
        if not np.isfinite(avg_cv):
            return 0.0
        lo_opt, hi_opt = LiteraturePriors.CV_OPTIMAL_SINUS
        lo_acc, hi_acc = LiteraturePriors.CV_ACCEPTABLE
        if lo_opt <= avg_cv <= hi_opt:
            return 1.0
        if lo_acc <= avg_cv <= hi_acc:
            return 0.5
        return 0.0
REFERENCES = ['Pan J, Tompkins WJ (1985). A real-time QRS detection algorithm. IEEE Trans Biomed Eng, 32(3):230-6. → refractory period = 200 ms（MIN_DISTANCE_PHYSIOLOGICAL_MIN 下限依据）', 'Carreiras C et al. (2015). BioSPPy: Biosignal Processing in Python. → biosppy.signals.ecg.ecg_segmenter 默认 refractory 200 ms', 'Makowski D et al. (2021). NeuroKit2: a Python toolbox for neurophysiological signal processing. Behav Res Methods, 53:1689-1696. → ecg_peaks() 默认 min_distance ~300 ms', 'World Health Organization (2007). Prevention of cardiovascular disease: guidelines for assessment and management of cardiovascular risk. → 健康成人静息 HR 60-100 bpm', 'American Heart Association (2015). Target Heart Rates Chart. → 健康成人静息 HR 50-100 bpm', 'McDonagh TA et al. (2021). 2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure. Eur Heart J, 42(36):3599-3726. → HF + β-blocker 静息 HR 目标 55-70 bpm', 'Cohn JN et al. (1997). Effect of the angiotensin receptor blocker valsartan on mortality and morbidity. Circulation, 96(2):408-415. → HF NYHA II-IV 未服药静息 HR 80-110 bpm', 'Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996). Heart rate variability: standards of measurement, physiological interpretation, and clinical use. Circulation, 93(5):1043-1065. → 静息 SDNN 20-50 ms、频段 VLF/LF/HF 标准', 'Bigger JT et al. (1995). RR variability in healthy, middle-aged persons compared with patients with chronic coronary heart disease or recent acute myocardial infarction. Circulation, 91(7):1936-1943. → HF 患者 CV 下降到 0.02-0.05', 'Schmidt G et al. (1999). Heart-rate turbulence after ventricular premature beats as a predictor of mortality after acute myocardial infarction. Lancet, 353(9162):1390-1396. → 健康成人 RR CV 0.05-0.15', 'Efron B (1979). Bootstrap methods: another look at the jackknife. Ann Statist, 7(1):1-26. → n >= 10 估计中位数稳健性基础', 'Davison AC, Hinkley DV (1997). Bootstrap Methods and Their Application. Cambridge University Press. → Bootstrap 样本量建议 n >= 15 估计 IQR']
__all__ = ['LiteraturePriors', 'REFERENCES']
