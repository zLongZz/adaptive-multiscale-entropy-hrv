from typing import Dict, List, Any, Optional
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[2]))
from modules.core.logger import log_info, log_warning
from modules.layer2_rr_extraction.advanced_rr_detector import AdvancedRRExtractor
from .literature_priors import LiteraturePriors as LP

class AdaptiveOptimizer:

    def __init__(self, data_loader, config):
        self.data_loader = data_loader
        self.config = config
        self.lead_quality_map = self._init_lead_quality_map()

    def _init_lead_quality_map(self) -> Dict:
        return {'high_quality': ['II', 'V5', 'V6'], 'medium_quality': ['I', 'III', 'V1', 'V2', 'V3', 'V4'], 'low_quality': ['aVR', 'aVL', 'aVF']}

    def _build_extractor(self) -> AdvancedRRExtractor:
        return AdvancedRRExtractor(
            fs=200.0,
            detector_mode=getattr(self.config, 'rr_detector_mode', 'robust'),
            chunk_duration_sec=getattr(self.config, 'rr_chunk_sec', 3600.0),
            chunk_overlap_sec=getattr(self.config, 'rr_chunk_overlap_sec', 10.0),
            polarity_mode=getattr(self.config, 'rr_polarity_mode', 'auto'),
        )

    def stage1_coarse_search(self, samples: List[str], cohort_profile: Optional[Any]=None) -> Dict:
        log_info('[Layer 1.5] ========== Stage 1: Coarse Search ==========')
        log_info(f'[Layer 1.5] Testing {len(samples)} samples')
        param_grid = self._define_param_grid(cohort_profile)
        md_values = [p['min_distance_base'] for p in param_grid]
        md_grid_bounds = (float(min(md_values)), float(max(md_values)))
        log_info(f'[Layer 1.5] Parameter grid: {len(param_grid)} sets  (md ∈ [{md_grid_bounds[0]:.3f}, {md_grid_bounds[1]:.3f}])')
        results = []
        for param_set in param_grid:
            log_info(f"\n[Layer 1.5] Testing '{param_set['name']}'...")
            score = self._evaluate_param_set(samples, param_set, cohort_profile)
            results.append({'params': param_set, 'score': score})
            log_info(f"[Layer 1.5]   Score: {score['total']:.3f}/1.0  (mode={score.get('mode', '?')})")
        best = max(results, key=lambda x: x['score']['total'])
        log_info(f'\n[Layer 1.5] Stage 1 Complete:')
        log_info(f"[Layer 1.5]   Best: '{best['params']['name']}'  md_base={best['params']['min_distance_base']:.3f}")
        log_info(f"[Layer 1.5]   Score: {best['score']['total']:.3f}")
        best_params = dict(best['params'])
        best_params['md_grid_bounds'] = md_grid_bounds
        return best_params

    def _define_param_grid(self, cohort_profile: Optional[Any]=None) -> List[Dict]:
        source = 'literature'
        center = LP.MIN_DISTANCE_PRIOR_CENTER
        if cohort_profile is not None:
            pilot_center = getattr(cohort_profile, 'recommended_md_center', None)
            if pilot_center is not None and np.isfinite(pilot_center):
                center = float(pilot_center)
                source = 'pilot'
        md_grid = LP.build_md_grid(center=center, n_points=5, step=LP.MIN_DISTANCE_GRID_STEP, clip_to_physiological=True)
        log_info(f'[Layer 1.5] Grid center={center:.3f} (source={source}), grid={md_grid}')
        param_sets = []
        lo = LP.MIN_DISTANCE_PHYSIOLOGICAL_MIN
        hi = LP.MIN_DISTANCE_PHYSIOLOGICAL_MAX
        for md in md_grid:
            param_sets.append({'name': f'md_{md:.3f}', 'min_distance_base': float(md), 'high_quality': max(lo, round(md - 0.02, 4)), 'medium_quality': float(md), 'low_quality': min(hi, round(md + 0.02, 4)), 'grid_source': source})
        return param_sets

    def _evaluate_param_set(self, samples: List[str], params: Dict, cohort_profile: Optional[Any]=None) -> Dict:
        from .performance_evaluator import PerformanceEvaluator
        detection_results = []
        for sample_id in samples:
            result = self._detect_with_params(sample_id, params)
            if result is not None:
                detection_results.append(result)
        evaluator = PerformanceEvaluator(self.config.metric_weights)
        return evaluator.evaluate(detection_results, cohort_profile=cohort_profile)

    def _detect_with_params(self, sample_id: str, params: Dict) -> Optional[Dict]:
        sample_data = self.data_loader.load_single_sample(sample_id)
        if sample_data is None:
            return None
        lead = self.config.stage1_test_lead
        ecg_signal = sample_data['lead_data'].get(lead)
        if ecg_signal is None:
            return None
        quality_level = self._get_lead_quality_level(lead)
        min_dist = params.get(quality_level, params['min_distance_base'])
        extractor = self._build_extractor()
        r_peaks = extractor.find_r_peaks(ecg_signal, min_distance=min_dist)
        if len(r_peaks) < 2:
            return None
        r_times = r_peaks / extractor.fs
        rr_vals = np.diff(r_times)
        rr_min, rr_max = (0.3, 2.0)
        valid_mask = (rr_vals >= rr_min) & (rr_vals <= rr_max)
        rr_filt = rr_vals[valid_mask]
        n_filtered = len(rr_vals) - len(rr_filt)
        if len(rr_filt) == 0:
            return None
        quality = extractor.assess_quality(r_peaks, ecg_signal)
        mean_rr = float(np.mean(rr_filt))
        std_rr = float(np.std(rr_filt))
        return {'sample_id': sample_id, 'lead': lead, 'n_rr': int(len(rr_filt)), 'hr_mean': 60.0 / mean_rr if mean_rr > 0 else float('nan'), 'hr_std': 60.0 * std_rr / mean_rr ** 2 if mean_rr > 0 else float('nan'), 'hr_cv': std_rr / mean_rr if mean_rr > 0 else float('nan'), 'filter_rate': n_filtered / (len(rr_filt) + n_filtered) if len(rr_filt) + n_filtered > 0 else 0.0, 'quality_score': quality['quality_score'], 'min_distance': float(min_dist)}

    def _get_lead_quality_level(self, lead: str) -> str:
        for level, leads in self.lead_quality_map.items():
            if lead in leads:
                return level
        return 'medium_quality'

    def stage2_fine_tuning(self, base_params: Dict, samples: List[str], cohort_profile: Optional[Any]=None) -> Dict:
        log_info('\n[Layer 1.5] ========== Stage 2: Fine Tuning ==========')
        log_info(f'[Layer 1.5] Testing {len(samples)} samples')
        variants = [{'name': 'Base', 'adjust': 0.0}, {'name': 'Conservative', 'adjust': +0.02}, {'name': 'Sensitive', 'adjust': -0.02}]
        results = []
        for variant in variants:
            adjusted = self._adjust_params(base_params, variant['adjust'])
            log_info(f"\n[Layer 1.5] Testing variant '{variant['name']}' (md_base={adjusted['min_distance_base']:.3f})...")
            score = self._evaluate_param_set(samples, adjusted, cohort_profile)
            results.append({'params': adjusted, 'variant': variant['name'], 'score': score})
            log_info(f"[Layer 1.5]   Score: {score['total']:.3f}  (mode={score.get('mode', '?')})")
        best = max(results, key=lambda x: x['score']['total'])
        log_info(f'\n[Layer 1.5] Stage 2 Complete:')
        log_info(f"[Layer 1.5]   Best: '{best['variant']}'  md_base={best['params']['min_distance_base']:.3f}")
        log_info(f"[Layer 1.5]   Score: {best['score']['total']:.3f}")
        best_params = dict(best['params'])
        if 'md_grid_bounds' in base_params:
            best_params['md_grid_bounds'] = base_params['md_grid_bounds']
        return best_params

    def _adjust_params(self, params: Dict, adjust_value: float) -> Dict:
        lo = LP.MIN_DISTANCE_PHYSIOLOGICAL_MIN
        hi = LP.MIN_DISTANCE_PHYSIOLOGICAL_MAX
        adjusted = params.copy()
        for key in ('min_distance_base', 'high_quality', 'medium_quality', 'low_quality'):
            if key in adjusted:
                adjusted[key] = round(max(lo, min(hi, adjusted[key] + adjust_value)), 4)
        return adjusted

    def stage3_validation_iteration(self, recommended_params: Dict, validation_samples: List[str], cohort_profile: Optional[Any]=None) -> Dict:
        log_info('\n[Layer 1.5] ========== Stage 3: Validation & Iteration ==========')
        log_info(f'[Layer 1.5] Validation samples: {len(validation_samples)}')
        log_info(f'[Layer 1.5] Max iterations: {self.config.stage3_max_iterations}')
        md_grid_bounds = recommended_params.get('md_grid_bounds')
        if md_grid_bounds:
            log_info(f'[Layer 1.5] Stage 1 grid bounds: [{md_grid_bounds[0]:.3f}, {md_grid_bounds[1]:.3f}] (boundary escape enabled)')
        iteration_results = []
        current_params = recommended_params
        for iter_num in range(1, self.config.stage3_max_iterations + 1):
            log_info(f"\n[Layer 1.5] Iteration {iter_num}/{self.config.stage3_max_iterations}  (md_base={current_params['min_distance_base']:.3f})")
            results = [self._detect_with_params(sid, current_params) for sid in validation_samples]
            results = [r for r in results if r is not None]
            perf = self._evaluate_validation(results, cohort_profile)
            iteration_results.append({'iteration': iter_num, 'params': current_params.copy(), 'performance': perf, 'per_sample': perf.pop('per_sample', [])})
            log_info(f"[Layer 1.5]   Pass rate: {perf['pass_rate']:.1%}  | Avg HR: {perf.get('avg_hr', float('nan')):.1f}  | Avg filter: {perf.get('avg_filter', float('nan')):.3f}")
            log_info(f"[Layer 1.5]   Composite score: {perf['composite_score']:.3f}")
            if perf['pass_rate'] >= self.config.stage3_early_stop_threshold:
                log_info(f'[Layer 1.5]   [TARGET] Achieved, early stop')
                break
            if iter_num < self.config.stage3_max_iterations:
                adjustment = self._analyze_and_adjust(results, perf, md_grid_bounds=md_grid_bounds, current_md=current_params.get('min_distance_base'))
                current_params = self._apply_adjustment(current_params, adjustment)
                if md_grid_bounds and 'md_grid_bounds' not in current_params:
                    current_params['md_grid_bounds'] = md_grid_bounds
                log_info(f"[Layer 1.5]   Adjusting: {adjustment} → new md_base={current_params['min_distance_base']:.3f}")
        best = max(iteration_results, key=lambda x: x['performance']['composite_score'])
        log_info(f'\n[Layer 1.5] Stage 3 Complete:')
        log_info(f"[Layer 1.5]   Best iteration: #{best['iteration']}  (md_base={best['params']['min_distance_base']:.3f})")
        log_info(f"[Layer 1.5]   Pass rate: {best['performance']['pass_rate']:.1%}")
        log_info(f"[Layer 1.5]   Composite score: {best['performance']['composite_score']:.3f}")
        if best['per_sample']:
            log_info(f'[Layer 1.5] Per-sample audit (best iter):')
            for s in best['per_sample']:
                log_info(f"[Layer 1.5]   {s['sample_id']}: hr={s.get('hr_mean', float('nan')):.1f}  hr_score={s.get('hr_score', 0):.2f}  filter={s.get('filter_rate', float('nan')):.3f}")
        return {'final_params': best['params'], 'best_iteration': best['iteration'], 'performance': best['performance'], 'per_sample': best['per_sample'], 'all_iterations': iteration_results, 'convergence': self._assess_convergence(iteration_results)}

    def _evaluate_validation(self, results: List[Dict], cohort_profile: Optional[Any]=None) -> Dict:
        n_total = len(results)
        if n_total == 0:
            return {'pass_rate': 0.0, 'excellent_rate': 0.0, 'extreme_rate': 1.0, 'composite_score': 0.0, 'avg_hr': float('nan'), 'avg_filter': float('nan'), 'per_sample': []}
        n_pass = sum((1 for r in results if r['filter_rate'] < 0.35))
        pass_rate = n_pass / n_total
        n_excellent = sum((1 for r in results if r['filter_rate'] < 0.25 and r['quality_score'] > 0.6))
        excellent_rate = n_excellent / n_total
        n_extreme = sum((1 for r in results if r['filter_rate'] > 0.5))
        extreme_rate = n_extreme / n_total
        composite_score = 0.5 * pass_rate + 0.3 * excellent_rate + 0.2 * (1.0 - extreme_rate)
        cohort_hr_median = getattr(cohort_profile, 'hr_median', None) if cohort_profile is not None else None
        cohort_hr_iqr = getattr(cohort_profile, 'hr_iqr', None) if cohort_profile is not None else None
        per_sample = []
        for r in results:
            hr = r.get('hr_mean', float('nan'))
            hr_score = LP.score_hr_adaptive(hr, cohort_hr_median, cohort_hr_iqr)
            per_sample.append({'sample_id': r.get('sample_id', '?'), 'hr_mean': hr, 'hr_score': hr_score, 'filter_rate': r.get('filter_rate', float('nan')), 'hr_cv': r.get('hr_cv', float('nan'))})
        return {'pass_rate': float(pass_rate), 'excellent_rate': float(excellent_rate), 'extreme_rate': float(extreme_rate), 'composite_score': float(composite_score), 'avg_hr': float(np.mean([r['hr_mean'] for r in results])), 'avg_filter': float(np.mean([r['filter_rate'] for r in results])), 'per_sample': per_sample}

    def _analyze_and_adjust(self, results: List[Dict], perf: Dict, md_grid_bounds: Optional[tuple]=None, current_md: Optional[float]=None) -> str:
        avg_hr = perf.get('avg_hr', float('nan'))
        avg_filter = perf.get('avg_filter', float('nan'))
        pass_rate = perf.get('pass_rate', 0.0)
        boundary_touched = False
        if md_grid_bounds is not None and current_md is not None:
            lo, hi = md_grid_bounds
            eps = 0.0001
            if current_md <= lo + eps:
                if np.isfinite(avg_hr) and avg_hr > 120:
                    return 'escape_upper'
                boundary_touched = True
            elif current_md >= hi - eps:
                if np.isfinite(avg_hr) and avg_hr < 55:
                    return 'escape_lower'
                boundary_touched = True
        if np.isfinite(avg_hr) and avg_hr > 140:
            return 'hr_too_high'
        if np.isfinite(avg_hr) and avg_hr < 50:
            return 'hr_too_low'
        if np.isfinite(avg_filter) and avg_filter > 0.45:
            return 'filter_too_high'
        if pass_rate < 0.5:
            return 'general_poor'
        if boundary_touched:
            return 'escape_upper' if current_md <= md_grid_bounds[0] + 0.0001 else 'escape_lower'
        return 'minor_adjust'

    def _apply_adjustment(self, params: Dict, adjustment_type: str) -> Dict:
        adjustments = {'hr_too_high': +0.03, 'hr_too_low': -0.03, 'filter_too_high': +0.05, 'general_poor': +0.04, 'minor_adjust': +0.02, 'escape_upper': +0.04, 'escape_lower': -0.04}
        adjust_value = adjustments.get(adjustment_type, +0.02)
        return self._adjust_params(params, adjust_value)

    def _assess_convergence(self, iterations: List[Dict]) -> str:
        if len(iterations) == 0:
            return 'no_data'
        best_pass_rate = max((i['performance']['pass_rate'] for i in iterations))
        if best_pass_rate >= 0.85:
            return 'achieved'
        if best_pass_rate >= 0.7:
            return 'partial'
        return 'failed'
if __name__ == '__main__':
    print('[TEST] Layer 1.5 adaptive optimizer module (B3 enhanced)')
    print('[TEST] This module requires full pipeline to test')
