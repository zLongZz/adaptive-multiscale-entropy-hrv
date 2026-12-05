from typing import Dict, List, Optional, Any, TYPE_CHECKING
import numpy as np
from .literature_priors import LiteraturePriors as LP
if TYPE_CHECKING:
    from .cohort_profiler import CohortProfile

class PerformanceEvaluator:

    def __init__(self, metric_weights: Dict[str, float]):
        self.weights = metric_weights

    def evaluate(self, results: List[Dict], cohort_profile: Optional['CohortProfile']=None) -> Dict[str, Any]:
        if len(results) == 0:
            return {'total': 0.0, 'subscores': {}, 'mode': 'empty'}
        mode = 'adaptive' if cohort_profile is not None else 'literature_only'
        scores = {'hr_range': self._score_hr_range(results, cohort_profile), 'filter_rate': self._score_filter_rate(results), 'hr_cv': self._score_hr_cv(results), 'quality': self._score_quality(results), 'lead_consistency': 0.5, 'group_gradient': 0.5}
        total = sum((scores[k] * self.weights[k] for k in scores.keys()))
        return {'total': float(total), 'subscores': scores, 'mode': mode}

    def evaluate_per_sample(self, results: List[Dict], cohort_profile: Optional['CohortProfile']=None) -> Dict[str, Any]:
        if len(results) == 0:
            return {'total': 0.0, 'subscores': {}, 'mode': 'empty', 'per_sample': []}
        cohort_hr_median = getattr(cohort_profile, 'hr_median', None) if cohort_profile is not None else None
        cohort_hr_iqr = getattr(cohort_profile, 'hr_iqr', None) if cohort_profile is not None else None
        per_sample: List[Dict[str, Any]] = []
        hr_scores = []
        for r in results:
            hr = r.get('hr_mean', float('nan'))
            score = LP.score_hr_adaptive(hr, cohort_hr_median, cohort_hr_iqr)
            hr_scores.append(score)
            per_sample.append({'sample_id': r.get('sample_id', 'unknown'), 'hr_mean': float(hr) if np.isfinite(hr) else float('nan'), 'hr_score': float(score), 'filter_rate': float(r.get('filter_rate', float('nan'))), 'hr_cv': float(r.get('hr_cv', float('nan')))})
        mode = 'adaptive' if cohort_profile is not None else 'literature_only'
        scores = {'hr_range': float(np.mean(hr_scores)) if hr_scores else 0.0, 'filter_rate': self._score_filter_rate(results), 'hr_cv': self._score_hr_cv(results), 'quality': self._score_quality(results), 'lead_consistency': 0.5, 'group_gradient': 0.5}
        total = sum((scores[k] * self.weights[k] for k in scores.keys()))
        return {'total': float(total), 'subscores': scores, 'mode': mode, 'per_sample': per_sample}

    def _score_hr_range(self, results: List[Dict], cohort_profile: Optional['CohortProfile']=None) -> float:
        hrs = [r.get('hr_mean', float('nan')) for r in results]
        hrs = [h for h in hrs if np.isfinite(h)]
        if not hrs:
            return 0.0
        avg_hr = float(np.mean(hrs))
        if cohort_profile is None:
            return LP.score_hr_literature_only(avg_hr)
        return LP.score_hr_adaptive(avg_hr, cohort_hr_median=getattr(cohort_profile, 'hr_median', None), cohort_hr_iqr=getattr(cohort_profile, 'hr_iqr', None))

    def _score_filter_rate(self, results: List[Dict]) -> float:
        rates = [r.get('filter_rate', float('nan')) for r in results]
        rates = [x for x in rates if np.isfinite(x)]
        if not rates:
            return 0.0
        return LP.score_filter_rate(float(np.mean(rates)))

    def _score_hr_cv(self, results: List[Dict]) -> float:
        cvs = [r.get('hr_cv', float('nan')) for r in results]
        cvs = [x for x in cvs if np.isfinite(x)]
        if not cvs:
            return 0.0
        return LP.score_hr_cv(float(np.mean(cvs)))

    def _score_quality(self, results: List[Dict]) -> float:
        qualities = [r.get('quality_score', float('nan')) for r in results]
        qualities = [x for x in qualities if np.isfinite(x)]
        if not qualities:
            return 0.2
        avg_quality = float(np.mean(qualities))
        if avg_quality > 0.65:
            return 1.0
        if avg_quality > 0.55:
            return 0.6
        return 0.2
