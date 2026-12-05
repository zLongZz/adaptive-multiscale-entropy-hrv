import hashlib
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parents[2]))
from modules.core.logger import log_info, log_success, log_warning
from modules.core.utils import ensure_dir, save_json, load_json
from .adaptive_optimizer import AdaptiveOptimizer
from .cohort_profiler import CohortProfiler, CohortProfile
from .literature_priors import LiteraturePriors as LP

def _compute_dataset_fingerprint(metadata: pd.DataFrame) -> str:
    try:
        n_samples = len(metadata)
        ids_sorted = sorted((str(i) for i in metadata.index))
        id_digest = hashlib.sha1('|'.join(ids_sorted).encode('utf-8')).hexdigest()[:16]
        fingerprint = f'n{n_samples}_ids{id_digest}'
        return fingerprint
    except Exception as exc:
        log_warning(f'[Layer 1.5] Dataset fingerprint 计算失败: {exc}')
        return 'unknown'

def _detector_config(config) -> Dict:
    return {
        'mode': str(getattr(config, 'rr_detector_mode', 'robust')),
        'chunk_sec': float(getattr(config, 'rr_chunk_sec', 3600.0)),
        'chunk_overlap_sec': float(getattr(config, 'rr_chunk_overlap_sec', 10.0)),
        'polarity_mode': str(getattr(config, 'rr_polarity_mode', 'auto')),
    }

def _run_stage0_profile(data_loader, config, total_n: int) -> Optional[CohortProfile]:
    try:
        profiler = CohortProfiler(data_loader, config)
        pilot_md = getattr(config, 'stage0_pilot_md', None) or LP.MIN_DISTANCE_PILOT_CONSERVATIVE
        lead = getattr(config, 'stage1_test_lead', 'II')
        seed = getattr(config, 'random_seed', 20260421)
        profile = profiler.profile(pilot_samples=None, pilot_md=pilot_md, test_lead=lead, total_n=total_n, seed=seed)
        if profile.n_samples_detected == 0:
            log_warning('[Layer 1.5] Stage 0 failed to detect any sample; Stage 1-3 will fall back to literature priors')
            return None
        return profile
    except Exception as exc:
        log_warning(f'[Layer 1.5] Stage 0 aborted due to error: {exc}; continuing with literature priors')
        return None

def run_calibration(data_loader, config):
    log_info('\n' + '=' * 60)
    log_info('Layer 1.5: Parameter Calibration Pipeline (B3 · 比例制)')
    log_info('=' * 60)
    metadata = data_loader.locator.metadata
    nyha_col = data_loader.locator._nyha_col
    total_cohort = len(metadata)
    dataset_fingerprint = _compute_dataset_fingerprint(metadata)
    detector_config = _detector_config(config)
    log_info(f'[Layer 1.5] Dataset fingerprint: {dataset_fingerprint}  (cohort size: {total_cohort})')
    log_info(f'[Layer 1.5] RR detector config: {detector_config}')
    n_stage0 = resolve_sample_count(total_cohort, config.stage0_pilot_ratio, config.stage0_pilot_n_min, config.stage0_pilot_n_max)
    n_stage1 = resolve_sample_count(total_cohort, config.stage1_sample_ratio, config.stage1_n_min, config.stage1_n_max)
    n_stage2 = resolve_sample_count(total_cohort, config.stage2_sample_ratio, config.stage2_n_min, config.stage2_n_max)
    n_stage3 = resolve_sample_count(total_cohort, config.stage3_sample_ratio, config.stage3_n_min, config.stage3_n_max)
    log_info(f'[Layer 1.5] Sample plan (cohort={total_cohort}): Stage0={n_stage0} ({config.stage0_pilot_ratio:.1%}) | Stage1={n_stage1} ({config.stage1_sample_ratio:.1%}) | Stage2={n_stage2} ({config.stage2_sample_ratio:.1%}) | Stage3={n_stage3} ({config.stage3_sample_ratio:.1%}) × max {config.stage3_max_iterations} iters')
    small_threshold = getattr(config, 'small_cohort_threshold', 100)
    small_cohort_mode = total_cohort < small_threshold
    if small_cohort_mode:
        log_info(f'[Layer 1.5] Sampling mode: SMALL_COHORT (exclude protection ON)  [cohort={total_cohort} < threshold={small_threshold}]')
        log_info('[Layer 1.5]   4 stages will use mutually exclusive sample pools to prevent self-validation bias under small n.')
    else:
        log_info(f'[Layer 1.5] Sampling mode: LARGE_COHORT (independent random sampling)  [cohort={total_cohort} >= threshold={small_threshold}]')
        log_info('[Layer 1.5]   4 stages will sample independently from the full cohort; partial overlap is tolerated.')

    def _maybe_exclude(*sample_lists) -> Optional[List[str]]:
        if not small_cohort_mode:
            return None
        acc: List[str] = []
        for sl in sample_lists:
            if sl:
                acc.extend(sl)
        return acc
    cohort_profile = _run_stage0_profile(data_loader, config, total_n=n_stage0)
    pilot_samples: List[str] = []
    if cohort_profile is not None:
        pilot_samples = [s['sample_id'] for s in cohort_profile.per_sample]
    optimizer = AdaptiveOptimizer(data_loader, config)
    stage1_samples = select_calibration_samples(metadata=metadata, nyha_col=nyha_col, total_n=n_stage1, seed=config.random_seed + 10, exclude=_maybe_exclude(pilot_samples))
    if small_cohort_mode:
        log_info(f'[Layer 1.5] Stage 1 samples: {len(stage1_samples)}  (excluded {len(pilot_samples)} pilot samples)')
    else:
        overlap_s0 = len(set(stage1_samples) & set(pilot_samples))
        log_info(f'[Layer 1.5] Stage 1 samples: {len(stage1_samples)}  (independent; overlap with Stage 0: {overlap_s0})')
    best_params_stage1 = optimizer.stage1_coarse_search(stage1_samples, cohort_profile=cohort_profile)
    stage2_samples = select_calibration_samples(metadata=metadata, nyha_col=nyha_col, total_n=n_stage2, seed=config.random_seed + 1, exclude=_maybe_exclude(pilot_samples, stage1_samples))
    if small_cohort_mode:
        log_info(f'[Layer 1.5] Stage 2 samples: {len(stage2_samples)}')
    else:
        overlap_prev = len(set(stage2_samples) & (set(pilot_samples) | set(stage1_samples)))
        log_info(f'[Layer 1.5] Stage 2 samples: {len(stage2_samples)}  (independent; overlap with Stage 0/1: {overlap_prev})')
    best_params_stage2 = optimizer.stage2_fine_tuning(best_params_stage1, stage2_samples, cohort_profile=cohort_profile)
    validation_samples = select_calibration_samples(metadata=metadata, nyha_col=nyha_col, total_n=n_stage3, seed=config.random_seed + 2, exclude=_maybe_exclude(pilot_samples, stage1_samples, stage2_samples))
    if small_cohort_mode:
        log_info(f'[Layer 1.5] Validation samples: {len(validation_samples)}')
    else:
        prev = set(pilot_samples) | set(stage1_samples) | set(stage2_samples)
        overlap_prev = len(set(validation_samples) & prev)
        log_info(f'[Layer 1.5] Validation samples: {len(validation_samples)}  (independent; overlap with Stage 0-2: {overlap_prev})')
    calibration_result = optimizer.stage3_validation_iteration(best_params_stage2, validation_samples, cohort_profile=cohort_profile)
    manifest = {'timestamp': datetime.now().isoformat(timespec='seconds'), 'dataset_fingerprint': dataset_fingerprint, 'rr_detector_config': detector_config, 'n_total_records': int(total_cohort), 'calibration_seed': int(config.random_seed), 'sampling_mode': 'small_cohort_exclude' if small_cohort_mode else 'large_cohort_random', 'small_cohort_threshold': int(small_threshold), 'sample_plan': {'stage0': {'ratio': config.stage0_pilot_ratio, 'n_min': config.stage0_pilot_n_min, 'n_max': config.stage0_pilot_n_max, 'resolved': n_stage0}, 'stage1': {'ratio': config.stage1_sample_ratio, 'n_min': config.stage1_n_min, 'n_max': config.stage1_n_max, 'resolved': n_stage1}, 'stage2': {'ratio': config.stage2_sample_ratio, 'n_min': config.stage2_n_min, 'n_max': config.stage2_n_max, 'resolved': n_stage2}, 'stage3': {'ratio': config.stage3_sample_ratio, 'n_min': config.stage3_n_min, 'n_max': config.stage3_n_max, 'resolved': n_stage3, 'max_iterations': config.stage3_max_iterations}}, 'stage1_n': len(stage1_samples), 'stage2_n': len(stage2_samples), 'validation_n': len(validation_samples), 'stage1_samples': list(stage1_samples), 'stage2_samples': list(stage2_samples), 'validation_samples': list(validation_samples)}
    if cohort_profile is not None:
        manifest['stage0'] = {'enabled': True, 'pilot_md': float(cohort_profile.pilot_md_used), 'n_requested': int(cohort_profile.n_samples_requested), 'n_detected': int(cohort_profile.n_samples_detected), 'hr_median': float(cohort_profile.hr_median), 'hr_iqr': float(cohort_profile.hr_iqr), 'hr_p10': float(cohort_profile.hr_p10), 'hr_p90': float(cohort_profile.hr_p90), 'filter_rate_median': float(cohort_profile.filter_rate_median), 'recommended_md_center': float(cohort_profile.recommended_md_center), 'consistent_with_literature': bool(cohort_profile.consistent_with_literature), 'quality_ok': bool(cohort_profile.quality_ok), 'warnings': list(cohort_profile.warnings), 'pilot_samples': list(pilot_samples)}
    else:
        manifest['stage0'] = {'enabled': False, 'fallback': 'literature_priors', 'notes': 'Stage 0 failed or produced no valid samples; Stage 1-3 used literature center 0.45'}
    calibration_result['manifest'] = manifest
    log_success('\n[Layer 1.5] Calibration Complete!')
    log_info(f"[Layer 1.5] Convergence: {calibration_result['convergence']}")
    log_info(f"[Layer 1.5] Final md_base: {calibration_result['final_params']['min_distance_base']:.3f}")
    return calibration_result

def load_calibration_cache(cache_path: str, current_metadata: Optional[pd.DataFrame]=None, expected_detector_config: Optional[Dict]=None):
    cache_file = Path(cache_path)
    if not cache_file.exists():
        return None
    try:
        result = load_json(cache_path)
    except Exception:
        log_warning(f'[Layer 1.5] Failed to load cache: {cache_path}')
        return None
    manifest = result.get('manifest') or {}
    if expected_detector_config is not None:
        cached_detector_config = manifest.get('rr_detector_config')
        if cached_detector_config != expected_detector_config:
            log_warning(
                '[Layer 1.5] 缓存 RR 检测器配置不匹配或缺失 '
                f'(cached={cached_detector_config}, expected={expected_detector_config})，拒绝复用。'
            )
            return None
    if current_metadata is not None:
        cached_fp = manifest.get('dataset_fingerprint')
        current_fp = _compute_dataset_fingerprint(current_metadata)
        if cached_fp is None:
            log_warning(f"[Layer 1.5] 缓存缺少 manifest.dataset_fingerprint (timestamp={manifest.get('timestamp', 'unknown')})，将视为可复用但无法验证数据集一致性")
        elif cached_fp != current_fp:
            log_warning(f'[Layer 1.5] 缓存数据集指纹不匹配 (cached={cached_fp}, current={current_fp})，拒绝复用。→ 将重新执行校准以保证与当前数据集一致。')
            return None
        else:
            log_info(f"[Layer 1.5] 缓存 manifest 校验通过 (fingerprint={cached_fp}, ts={manifest.get('timestamp')}, stage1_n={manifest.get('stage1_n')}, stage2_n={manifest.get('stage2_n')})")
    log_info(f'[Layer 1.5] Loaded calibration cache: {cache_path}')
    return result

def save_calibration(result: Dict, cache_path: str):
    ensure_dir(Path(cache_path).parent)
    save_json(result, cache_path)
    log_info(f'[Layer 1.5] Saved calibration: {cache_path}')

def resolve_sample_count(total: int, ratio: float, n_min: int, n_max: int) -> int:
    if total <= 0 or ratio <= 0:
        return 0
    count = int(round(total * ratio))
    count = max(n_min, min(n_max, count))
    count = min(count, total)
    return int(count)

def select_calibration_samples(metadata: pd.DataFrame, nyha_col: str, total_n: int, seed: int, exclude: Optional[List[str]]=None) -> List[str]:
    pass                                        
    if total_n <= 0:
        return []
    exclude_set = set(exclude) if exclude else set()
    rng = np.random.RandomState(seed)
    group_pools: Dict[str, pd.DataFrame] = {}
    for grade in ['NYHA_0', 'NYHA_I', 'NYHA_II', 'NYHA_III', 'NYHA_IV']:
        pool = metadata[metadata[nyha_col] == grade]
        group_pools[grade] = pool[~pool.index.isin(exclude_set)]
    group_names = list(group_pools.keys())
    base_per_group = total_n // len(group_names)
    remainder = total_n - base_per_group * len(group_names)
    target = {g: base_per_group for g in group_names}
    if remainder > 0:
        shuffled = list(group_names)
        rng.shuffle(shuffled)
        for i in range(remainder):
            target[shuffled[i % len(shuffled)]] += 1
    selected: List[str] = []
    shortfall = 0
    for g in group_names:
        pool = group_pools[g]
        n_take = min(target[g], len(pool))
        if n_take > 0:
            chosen = pool.sample(n=n_take, random_state=rng)
            selected.extend(chosen.index.tolist())
            exclude_set.update(chosen.index.tolist())
            group_pools[g] = pool[~pool.index.isin(exclude_set)]
        shortfall += target[g] - n_take
    if shortfall > 0:
        for _ in range(shortfall):
            donors = [g for g in group_names if len(group_pools[g]) > 0]
            if not donors:
                break
            rng.shuffle(donors)
            donor = donors[0]
            chosen = group_pools[donor].sample(n=1, random_state=rng)
            selected.extend(chosen.index.tolist())
            exclude_set.update(chosen.index.tolist())
            group_pools[donor] = group_pools[donor][~group_pools[donor].index.isin(exclude_set)]
    return selected
if __name__ == '__main__':
    print('[TEST] Layer 1.5 pipeline integration module (B3)')
