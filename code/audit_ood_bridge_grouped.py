"""Resource-reviewed grouped implementation; preserve the original failed audit."""
from pathlib import Path
import audit_ood_bridge_effects as audit

if __name__=='__main__':
    audit.OUT=Path('experiments/results/2026-12-12/ood_bridge_grouped')
    audit.RUN=Path('runs/ood_bridge_grouped')
    audit.PLAN=Path('experiments/2026-12-12_ood_bridge_grouped_plan.md')
    audit.main(grouped=True)
