# FailSafe – AI-Based Self-Recovering Autonomous Robot (Python)
Stack: Python · Pygame · scikit-learn · NumPy/Pandas · Streamlit

## Run (in this order)
    pip install -r requirements.txt
    python train.py          # simulate episodes -> data/dataset.csv -> Random Forest -> models/ + results/
    python evaluate.py       # baseline A* vs FailSafe -> results/evaluation.csv
    python app_pygame.py     # Section A live simulation (keys shown in the file header)
    streamlit run dashboard.py   # Sections A+B dashboard with SIMULATE FAILURE button

## Files <-> project plan
core.py       grid world, A* navigation, 12 movement features, recovery decision engine (rule-constrained scoring),
              safety layer, failure injection (block / dynamic / dead end / slip / loop)
train.py      dataset generation, Random Forest, split by whole episodes, confusion matrix
evaluate.py   task completion, recovery success, recovery time, collision rate (baseline vs FailSafe)

## Honest notes for the report
- Labels come from the simulator's ground truth, so accuracy is high; report that and test on other maps/failures.
- Demonstrates navigation/behavioural failures, not motor or sensor hardware faults.
- Report baseline results as measured (e.g. the temporary "dynamic" obstacle clears by itself, so baseline can pass).
