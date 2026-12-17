# CauASD

Official implementation of **Causal Action Speed Disentanglement for Zero-Shot Skeleton-Based Action Recognition**.

## Requirements

```bash
pip install -r requirements.txt
```

## Data

Place the processed skeleton data for NTU-60, NTU-120, and PKU-MMD, together with the language embeddings, under:

```text
data/zeroshot/<dataset>/split_<split>/
data/language/
```

The dataset and pretrained checkpoints are not included in this repository.
For NTU-RGB+D and PKU-MMD data download and preprocessing, please refer to the
[SMIE Data Preparation instructions](https://github.com/YujieOuO/SMIE#data-preparation).

## Training

Run the main training file from the project root:

```bash
mkdir -p output/log output/model
python main.py
```

The default configuration is defined in `config.py`. Training checkpoints and logs are saved under `output/`.
To run another dataset or split, change `dataset` and `split` in `config.py` before training.

## Held-out class validation

This CauASD experiment selects checkpoints on held-out classes from each split's
original seen classes. Prepare the split from the processed data and run the
validation track from the project root. For the default NTU-60 split 1:

```bash
python experiments/held_out_validation/make_pseudo_val.py --split 1
python main.py with track=independent_val
```

Use `dataset=ntu60` for splits 1–3, `dataset=ntu120` for splits 4–6, and
`dataset=pku` for splits 7–9. For example, for NTU-120 split 4:

```bash
python experiments/held_out_validation/make_pseudo_val.py --split 4
python main.py with track=independent_val dataset=ntu120 split=4
```

The script uses fixed validation class IDs and writes the prepared data and
`split_info.json` under `data/zeroshot/<dataset>/split_<split>_pseudo_val/`.
Set the training hyperparameters for your run in `config.py` or pass Sacred
overrides on the command line.

The training track selects the checkpoint with the highest validation accuracy
and keeps the earliest epoch on ties. It then evaluates that checkpoint on the
original unseen test set using cosine similarity to the candidate class text
embeddings. Use `test_at_best_val_pct` in `summary.json` as the test result.
The summary, epoch history, and `best_by_val.pt` are saved under
`output/independent_val/<dataset>/split_<split>/<run_id>/`.

## Other experiments

The Shift-GCN setting uses the `sota` branch in `main.py`. Build the CUDA extension first if needed:

```bash
cd module/Temporal_shift
bash run.sh
cd ../..
python main.py with track="sota"
```

The temporal speed evaluations are provided in `experiments/`:

- `test_speed_warps.py`: uniformly warped and nonlinear temporally perturbed samples;
- `test_variable_length_speed.py`: variable-length speed evaluation;
- `natural_speed/`: natural-speed stratification and duration-aware sensitivity analysis.

Evaluation protocols, commands, and available split-level results are documented in
[Reproducibility](experiments/REPRODUCIBILITY.md).

## Author

Author: Dianlong Y and Anqi Wang  
Coder: Anqi Wang  
Email: [waq@stumail.ysu.edu.cn](mailto:waq@stumail.ysu.edu.cn)

This package was developed by Anqi Wang. For questions concerning the code, please contact Anqi Wang by email.
