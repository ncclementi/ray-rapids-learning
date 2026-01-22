Playground repo to learn usage of ray and rapids

## Ray + cuML Random Forest Hyperparameter Tuning Example

This repository contains a simple example demonstrating distributed hyperparameter tuning using Ray Tune with cuML's GPU-accelerated Random Forest classifier.

The example follows the [cuML documentation pattern](https://docs.rapids.ai/api/cuml/stable/estimator_intro/#Random-Forest-Classification-and-Accuracy-metrics) using cuML's native utilities for data generation, splitting, and evaluation.

### Setup

1. Create the conda environment:
```bash
conda env create -f env.yaml
conda activate ray-cuml
```

2. Ensure you have GPUs available:
```bash
nvidia-smi
```

### Running the Example

The `rf_tune_example.py` script performs grid search hyperparameter tuning for a Random Forest classifier:

```bash
python rf_tune_example.py
```

**Resource Configuration:**
- Uses 2 GPUs and 4 CPUs (configurable in the script)
- Each trial uses 1 GPU and 2 CPUs
- Up to 2 trials run in parallel
