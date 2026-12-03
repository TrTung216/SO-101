"""Create a learning curve and evidence report for a completed Demo 1 run."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run_dir', type=Path)
parser.add_argument('--evaluation', default='eval_best.json')
args = parser.parse_args()
run = args.run_dir
summary = json.loads((run / 'demo1_ppo_summary.json').read_text(encoding='utf-8'))
evaluation = json.loads((run / args.evaluation).read_text(encoding='utf-8'))
with (run / 'demo1_ppo_metrics.csv').open(encoding='utf-8', newline='') as stream:
    rows = list(csv.DictReader(stream))
steps = [int(row['env_steps']) for row in rows]
fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
axes[0].plot(steps, [float(row['mean_return']) for row in rows])
axes[0].set_ylabel('Training return')
axes[0].set_title('Demo 1: one cube / one tray (Sim only)')
axes[1].plot(steps, [100 * float(row['success_rate']) for row in rows], label='Training recent episodes')
axes[1].axhline(100 * evaluation['success_rate'], color='tab:orange', linestyle='--', label='Independent evaluation')
axes[1].set(ylabel='Success (%)', xlabel='Environment steps', ylim=(-2, 102))
axes[1].legend()
for axis in axes:
    axis.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(run / 'learning_curve.png', dpi=160)
plt.close(fig)
episodes = evaluation['episodes_evaluated']
successes = sum(bool(ep['success']) for ep in evaluation['episodes'])
complete = evaluation.get('evaluation_complete', False)
text = (
    'DEMO 1 - SIM EVIDENCE REPORT\n'
    'Scope: one cube, one tray; simulation state; no vision or real servo commands.\n'
    f"Training: {summary['iterations']} iterations; {summary['total_env_steps']} steps.\n"
    f"Training final recent success: {summary['final_success_rate']:.1%}.\n"
    f'Evaluation: {successes}/{episodes} success; complete={complete}.\n'
    f"Evaluation seed: {evaluation['eval_seed']}; checkpoint: {evaluation['checkpoint']}.\n"
    f"Failure modes: {evaluation['failure_modes']}.\n"
    'Before the first finished episode, training return is a partial rollout return.\n'
    'Returns from 8-second and 24-second episodes are not directly comparable.\n'
    'never_grasped is a lift-height proxy, not measured finger contacts.\n'
    'One training seed and one evaluation seed do not establish robust convergence.\n'
    'Hardware coordinate alignment and stable 30 Hz servo loop remain unverified.\n'
    'Demo 1 overall status: NOT COMPLETE.\n'
)
(run / 'assessment.txt').write_text(text, encoding='utf-8')
print(text)
