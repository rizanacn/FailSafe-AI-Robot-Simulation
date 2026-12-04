"""Baseline (plain A*) vs FailSafe (A* + AI detection + recovery) on identical unseen maps."""
import pandas as pd
from core import *

def main(n=30):
    model, rows = load_model(), []
    for sc in SCENARIOS:
        for mode in ("baseline", "failsafe"):
            for i in range(n):
                s = run_episode(10000 + i, sc, mode == "failsafe", model)
                rows.append(dict(scenario=sc, mode=mode, completed=s.status == "done", faulted=s.fault_step is not None,
                                 detect_steps=(s.detect_step - s.fault_step) if s.detect_step and s.fault_step else None,
                                 collisions=s.collisions, steps=s.step_n))
    df = pd.DataFrame(rows)
    out = df.groupby(["scenario", "mode"]).agg(task_completion=("completed", "mean"), collisions=("collisions", "mean"),
                                               steps=("steps", "mean"), recovery_time=("detect_steps", "mean")).round(2)
    out["recovery_success"] = df[df.faulted].groupby(["scenario", "mode"]).completed.mean().round(2)
    out.to_csv("results/evaluation.csv"); print(out); return out

if __name__ == "__main__": main()
