import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parents[2]))
from modules.core.logger import log_info
from modules.core.utils import ensure_dir

class CalibrationReporter:

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

    def generate_reports(self, calibration_result: dict):
        log_info('[Layer 1.5] Generating calibration reports...')
        self._save_final_config(calibration_result)
        self._save_iteration_history(calibration_result)
        log_info(f'[Layer 1.5] Reports saved to: {self.output_dir}')

    def _save_final_config(self, result):
        import json
        from datetime import datetime
        final_config = {'timestamp': datetime.now().isoformat(), 'version': '1.0', 'final_parameters': result['final_params'], 'best_iteration': result['best_iteration'], 'performance': result['performance'], 'convergence': result['convergence']}
        output_path = self.output_dir / 'calibrated_params.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_config, f, indent=2, ensure_ascii=False)

    def _save_iteration_history(self, result):
        if 'all_iterations' not in result:
            return
        iterations = result['all_iterations']
        df = pd.DataFrame([{'iteration': it['iteration'], 'pass_rate': it['performance']['pass_rate'], 'excellent_rate': it['performance'].get('excellent_rate', 0), 'composite_score': it['performance']['composite_score'], 'avg_hr': it['performance'].get('avg_hr', 0), 'avg_filter': it['performance'].get('avg_filter', 0)} for it in iterations])
        output_path = self.output_dir / 'iteration_history.xlsx'
        df.to_excel(output_path, index=False)
