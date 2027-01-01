# Reproducing Experiments

## Environment Requirements

The experiments in this repository were run with the following environment:

- Python 3.11.7
- PyTorch 2.5.1+cu124
- Torch Geometric 2.7.0
- Scikit-learn 1.7.1
- NumPy 1.26.4

## Running Main Experiments

To reproduce the reported results, run:

```bash
python main.py --fed_algorithm CDRA --dataset cora --cdra_min_upload_support 10 --cdra_margin_normalization median_abs --seed 0 --dirichlet_alpha 0.01
```

The `--fed_algorithm` argument can be changed to run other baseline methods. The available algorithms are implemented in the `algorithm/` folder.

The `--dataset` argument can also be changed depending on the dataset. For example, the command above runs CDRA on the Cora dataset.

The reported results in the paper are obtained using three random seeds:

```bash
--seed 0
--seed 1
--seed 2
```

For example, to run CDRA on Cora with all three seeds:

```bash
python main.py --fed_algorithm CDRA --dataset cora --cdra_min_upload_support 10 --cdra_margin_normalization median_abs --seed 0 --dirichlet_alpha 0.01
python main.py --fed_algorithm CDRA --dataset cora --cdra_min_upload_support 10 --cdra_margin_normalization median_abs --seed 1 --dirichlet_alpha 0.01
python main.py --fed_algorithm CDRA --dataset cora --cdra_min_upload_support 10 --cdra_margin_normalization median_abs --seed 2 --dirichlet_alpha 0.01
```

## Running Baselines

### OASIS

To run the OASIS baseline, please refer to the official GitHub repository: [OASIS](https://github.com/JiaruQian/OASIS)

For OASIS, the following dataset-specific hyperparameter values were used:

```python
# ----------------- Cora -----------------
parser.add_argument("--lambda_d", type=float, default=0.1)
parser.add_argument("--lambda_f", type=float, default=0.2)

# ----------------- Citeseer -----------------
parser.add_argument("--lambda_d", type=float, default=0.5)
parser.add_argument("--lambda_f", type=float, default=0.1)

# ----------------- Chameleon -----------------
parser.add_argument("--lambda_d", type=float, default=0.01)
parser.add_argument("--lambda_f", type=float, default=0.1)

# ----------------- Actor -----------------
parser.add_argument("--lambda_d", type=float, default=0.5)
parser.add_argument("--lambda_f", type=float, default=0.2)

# ----------------- Roman-Empire -----------------
parser.add_argument("--lambda_d", type=float, default=0.5)
parser.add_argument("--lambda_f", type=float, default=0.2)

# ----------------- OGBN-Arxiv -----------------
parser.add_argument("--lambda_d", type=float, default=0.5)
parser.add_argument("--lambda_f", type=float, default=0.1)

# ----------------- Coauthor CS -----------------
parser.add_argument("--lambda_d", type=float, default=0.03)
parser.add_argument("--lambda_f", type=float, default=0.1)
```

Please comment or uncomment the corresponding values according to the dataset being used.

For the OASIS baseline, we follow the settings reported in the official OASIS paper. In particular, the `--f_scale` argument is changed only for the OGBN-Arxiv dataset.

```bash

# OGBN-Arxiv
python main.py --fed_algorithm OASIS --dataset ogbn-arxiv --seed 0 --f_scale 1e-7 --dirichlet_alpha 0.01
```

For all other datasets, the default `f_scale` value is used.

### GHOST

For the GHOST baseline, dataset-specific arguments can be configured in the `args.py` file. Please comment or uncomment the relevant settings according to the dataset being used.

We follow the hyperparameter settings reported in the official GHOST paper. Specifically, the `--f_scale` argument is changed only for the OGBN-Arxiv dataset:

```bash

# OGBN-Arxiv
python main.py --fed_algorithm GHOST --dataset ogbn-arxiv --seed 0 --f_scale 1e-7 --dirichlet_alpha 0.01
```

## Running Ablation Studies

To run the CDRA ablation study, use:

```bash
python main.py --fed_algorithm CDRA --dataset cora --cdra_min_upload_support 10 --cdra_margin_normalization median_abs --cdra_ablation full --seed 0 --dirichlet_alpha 0.01
```

The following ablation options are available.
```python
parser.add_argument(
    "--cdra_ablation",
    type=str,
    default="full",
    choices=[
        "uniform",
        "size_only",
        "support_only",
        "diffusion_only",
        "global_cdra",
        "cdra_without_loo",
        "full",
    ],
)
```

## Notes

- Change `--dataset cora` to run experiments on another dataset.
- Change `--fed_algorithm CDRA` to run another baseline implemented in the `algorithm/` folder.
- All reported results should be reproduced using seeds `0, 1, 2`.
- For OASIS and GHOST, dataset-specific hyperparameters should be selected by commenting or uncommenting the corresponding settings in their configuration files.
