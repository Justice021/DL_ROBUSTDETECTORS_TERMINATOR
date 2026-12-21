# Assignment 1 · Leakage-free intrusion detection

This project compares logistic regression, histogram gradient boosting and a PyTorch multilayer perceptron (MLP) on CIC-IDS2017. The target is binary. Benign flows are 0 and attacks are 1. PR-AUC is reported as average precision.

## Reproduce the experiment in Google Colab

1. Download the machine learning CSV archive and its checksum from the [University of New Brunswick CIC-IDS2017 dataset page](https://www.unb.ca/cic/datasets/ids-2017.html). Keep the ZIP intact.
2. Put `MachineLearningCSV.zip` and `MachineLearningCSV.md5` in **My Drive → DLC_A1 → data**. The notebooks use `/content/drive/MyDrive/DLC_A1`. The recorded ZIP digest is `4f83860afbf29cac8163854095bf6cf7`.
3. Open the files in [Notebooks](Notebooks/) in the order below. Start each notebook in a fresh runtime, connect the same Drive folder and run its cells from top to bottom. Generated files persist in Drive between runtimes. A new experiment needs a clean project folder so old test predictions cannot be mixed with newly trained models.
4. In a new Colab runtime for Tasks 3–6, check the scikit-learn version before training or loading the models. To match the recorded tree runs, use `%pip install -q scikit-learn==1.6.1` if necessary and restart the runtime before importing the package. Load only checkpoints created by your team.

| Order | Notebook | Main output or checkpoint |
| --- | --- | --- |
| 1 | [Data audit](Notebooks/01_Data_Audit.ipynb) | Eight sessions, 2,830,743 raw flows and 78 numeric features |
| 2 | [Data preprocessing](Notebooks/02_Data_Preprocessing.ipynb) | Clean arrays, aligned labels, row IDs and three pairwise overlap checks |
| 3 | [Classical models](Notebooks/03_Classical_Models.ipynb) | Validation search, two full-training fits and saved validation probabilities |
| 4 | [PyTorch MLP](Notebooks/04_PyTorch_MLP.ipynb) | Three checkpoints, learning curves and validation results |
| 5 | [Model evaluation](Notebooks/05_Model_Evaluation.ipynb) | Validation thresholds, one test evaluation per model, error analysis and private tree scores |
| 6 | [Leakage experiment](Notebooks/06_Leakage_Experiment.ipynb) | Clean versus naive scores using the same tree settings and locked threshold |

## Split and model selection

The fixed split seed is 42. Task 2 removes copied columns and Destination Port, resolves conflicting groups and removes exact duplicates before the stratified split. It fits imputation, the variance mask and the scale factors on training data only. The resulting arrays have 66 features. The original labels and row IDs stay separate.

| Split | Rows | Benign | Attack |
| --- | ---: | ---: | ---: |
| Train | 1,539,412 | 1,304,087 | 235,325 |
| Validation | 329,874 | 279,447 | 50,427 |
| Test | 329,874 | 279,447 | 50,427 |

The [manifest](Results/02_Data_Preprocessing/split_manifest.npz) stores ordered row IDs for each split. The [overlap checks](Results/02_Data_Preprocessing/overlap_check.csv) found zero shared feature vectors in all three pairwise comparisons, both before and after fitting preprocessing. This does not establish independence across hosts or capture sessions.

Tasks 3 and 4 use validation average precision to choose settings. The baseline search uses a stratified 200,000-row training sample and refits the chosen models on the full training split. The MLP uses seeds 42, 123 and 456. The recorded run selected seed 456. Verify the selection in [mlp_results.csv](Results/mlp_results.csv) before loading a checkpoint from any new training run.

Task 5 selects thresholds by maximum validation F1. Keep the test arrays in their original order. For repeated analysis of the same trained models use the saved predictions. If models are retrained, do not mix previous test caches with the new run. Task 6 reads the private tree predictions from Task 5 and trains only the deliberately leaky branch.

## Recorded environments and runtime

| Stage | Recorded hardware and versions | Approximate recorded time |
| --- | --- | --- |
| 1–2 | Windows CPU, Python 3.12.16, scikit-learn 1.9.1 | About 2 minutes combined |
| 3 | Colab CPU, scikit-learn 1.6.1 | 8.5 minutes across tuning and final fits |
| 4 | Colab Tesla T4, PyTorch 2.14.1+cu130 | 27.4 minutes across the three training runs |
| 5 | Colab CPU for the baselines and CUDA for the MLP, scikit-learn 1.6.1, PyTorch 2.14.1+cu130 | About 8 seconds for the three test prediction calls |
| 6 | Windows CPU, Python 3.12.16, scikit-learn 1.6.1 | About 3 minutes including data preparation |

Allow roughly 40–60 minutes for a comparable run plus any download or runtime setup time. This estimate combines different machines. Training and prediction times depend on hardware and thread settings.

The [preprocessing versions](Results/02_Data_Preprocessing/versions.txt) and [leakage experiment versions](Results/06_Leakage_Experiment/versions.txt) describe separate runs. The saved Colab outputs record only some package versions. To preserve the exact versions from a Colab environment, run this cell in the same runtime as the experiment. Change the stage number for each notebook. The cell records package versions only.

```python
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform

stage = "03"
packages = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
            "joblib", "threadpoolctl", "torch", "seaborn")
lines = ["# Python " + platform.python_version()]
for name in packages:
    try:
        lines.append(f"{name}=={version(name)}")
    except PackageNotFoundError:
        pass
target = Path("/content/drive/MyDrive/DLC_A1/results") / f"requirements-{stage}.txt"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(target)
```

## Results and storage

- [Baseline search](Results/baseline_results.csv) · [MLP runs](Results/mlp_results.csv) · [Clean test metrics](Results/05_Model_Evaluation/model_comparison.csv) · [Leakage comparison](Results/06_Leakage_Experiment/leakage_comparison.csv)
- The repository uses `Notebooks/`, `Results/` and `Figures/`. The working directory in Drive uses lowercase `data/`, `processed_data/`, `models/`, `results/` and `figures/`. Keep these names distinct when copying selected outputs.
- Keep the source data, processed arrays, trained models, test probabilities and per-flow exports in private storage. Task 5 creates `results/05_Model_Evaluation/clean_tree.npz` for Task 6. Recreate that file by running Task 5 in the established sequence. Do not commit it.
- Use the clean test metrics for performance claims. The naive experiment changes test membership and class balance as well as duplicate handling and preprocessing scope.

## Dataset credit

Iman Sharafaldin, Arash Habibi Lashkari and Ali A. Ghorbani (2018). “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.” ICISSP. [Dataset and citation details](https://www.unb.ca/cic/datasets/ids-2017.html).
