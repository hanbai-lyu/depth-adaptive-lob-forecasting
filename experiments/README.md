# Experiment entry points

See the repository [README](../README.md) for environment setup, data
attribution, preprocessing, protocol limitations, and reproduction commands.

- `prepare_data.py`: archive verification/download and training-cache creation.
- `pilot.py`: model, dataset windows, masks, metrics, checks, and original pilot.
- `final_experiment.py`: validation selection and held-out three-seed evaluation.

Run these scripts from the repository root. Data and generated results are local
and ignored by Git.
