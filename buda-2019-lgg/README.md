# U-Net segmentation of FLAIR abnormalities in lower-grade glioma

**UT Arlington · Medical Imaging · Fall 2026**

This course project adapts the [authors' PyTorch code](https://github.com/mateuszbuda/brain-segmentation-pytorch) for the segmentation component of [Buda, Saha & Mazurowski (2019)](https://doi.org/10.1016/j.compbiomed.2019.05.002). It does not replicate the downstream tumor shape or genomics analyses.

## Dataset and method

The [public TCGA-LGG release](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) contains registered MR image slices and binary FLAIR abnormality annotations. The project split 110 patients into 77 training, 16 validation, and 17 test patients before training. It crops and pads each volume, resizes slices to 256 × 256, and normalizes intensities. Spatial augmentation is applied only to training data.

The 2D U-Net was trained with Dice loss and Adam (learning rate 0.0001, batch size 2, seed 42). The checkpoint was selected on validation Dice. Evaluation thresholds pixel probabilities at >0.5 and aggregates the overlap counts across each patient's slices before averaging patient scores. There is no connected-component postprocessing in this evaluation.

## Final course run

The best checkpoint was at epoch 23, with mean validation Dice **0.836**. The following test results are from the saved run, not a new training run.

| Metric | Mean on 17 held-out patients | 95% patient bootstrap CI |
| --- | ---: | ---: |
| Dice | 0.791 | 0.688–0.870 |
| IoU | 0.686 | 0.579–0.778 |
| Precision | 0.798 | 0.676–0.893 |
| Recall | 0.829 | 0.759–0.889 |

![Training and validation learning curves](results/learning_curves.png)

[Aggregate metrics](results/test_summary.json) · [Selected checkpoint metadata](results/best_epoch.json)

Buda et al. evaluated with patient-level cross-validation. This project's single held-out split is a different evaluation and should not be treated as an equivalent benchmark.

## Run locally

Use Python 3.10 and download the linked dataset separately. Put the 110 patient folders under `kaggle_3m/` beside these scripts. The original training run used PyTorch 2.5.1 with CUDA 11.8; for GPU use, install the matching [PyTorch GPU build](https://pytorch.org/get-started/previous-versions/) first. The dependency file is a setup guide, not an exact lockfile.

From this project directory:

```bash
python -m pip install -r requirements.txt
python create_splits.py
python run_project.py train --images ./kaggle_3m --out ./outputs/course_repeat
python run_project.py evaluate --images ./kaggle_3m --out ./outputs/course_repeat
```

The split generator recreates the archived patient assignments from the original folder names. Training and evaluation must point to the same output directory. The evaluation creates per-patient results and overlays locally; do not add them to the repository.

The upstream code is distributed under the [MIT license](LICENSE). Cite the paper and dataset when using either.

## Contributors

- [KimiyaCeballos](https://github.com/KimiyaCeballos) contributed to this Buda 2019 replication.
