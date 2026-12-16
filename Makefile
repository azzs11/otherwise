# One-command reproduction. `make all` regenerates every result and figure (several hours on a
# 16 GB laptop CPU); `make quick` runs the whole pipeline on small samples in minutes.
PY := uv run python

.PHONY: all quick data test p0 p1 p2 p3 conversion report clean

all: data test p0 p1 p2 p3 conversion report

data:
	$(PY) scripts/download_data.py

test:
	uv run pyright
	uv run pytest -q --cov=counterfact --cov-fail-under=90

p0: data
	CF_SAMPLE_SIZE=200000 $(PY) scripts/p0_baselines.py

p1: data
	CF_SAMPLE_SIZE=1000000 CF_MEMBERS=5 $(PY) scripts/p1_system.py

p2: data
	CF_SAMPLE_SIZE=300000 CF_SEEDS=0,1,2 $(PY) scripts/p2_known_truth.py

p3: data
	CF_SAMPLE_SIZE=300000 $(PY) scripts/p3a_signals.py
	CF_SAMPLE_SIZE=1000000 $(PY) scripts/p3a_followup.py
	CF_SAMPLE_SIZE=200000 CF_SEEDS=0,1,2,3 $(PY) scripts/p3c_signal_robustness.py
	$(PY) scripts/p4_costs.py outputs/p3a_real_preds_visit.npz
	CF_SAMPLE_SIZE=200000 CF_SEEDS=0,1 $(PY) scripts/p3b_bias.py
	CF_SAMPLE_SIZE=200000 CF_SEEDS=2,3,4 $(PY) scripts/p3b_bias.py

conversion: data
	CF_OUTCOME=conversion CF_SAMPLE_SIZE=3000000 CF_NSUB=1 $(PY) scripts/p3a_followup.py
	$(PY) scripts/p4_costs.py outputs/p3a_real_preds_conversion.npz

report:
	$(PY) scripts/p3_report.py outputs/p3a_signals_n300000.json outputs/p3b_bias_n200000_s*.json
	$(PY) scripts/p3c_report.py outputs/p3c_signal_robustness_n200000_s0-1-2-3.json

quick: data
	CF_OUT_DIR=outputs/quick CF_SAMPLE_SIZE=20000 $(PY) scripts/p0_baselines.py
	CF_OUT_DIR=outputs/quick CF_SAMPLE_SIZE=20000 CF_MEMBERS=2 $(PY) scripts/p1_system.py
	CF_OUT_DIR=outputs/quick CF_SAMPLE_SIZE=20000 CF_SEEDS=0 $(PY) scripts/p2_known_truth.py
	CF_OUT_DIR=outputs/quick CF_SAMPLE_SIZE=20000 CF_SEEDS=0 CF_SCENARIOS=heterogeneous $(PY) scripts/p3a_signals.py
	CF_OUT_DIR=outputs/quick CF_SAMPLE_SIZE=20000 CF_SEEDS=0 $(PY) scripts/p3b_bias.py

clean:
	rm -rf outputs/quick
