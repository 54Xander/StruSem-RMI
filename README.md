# StruSem-RMI

**StruSem-RMI** is a knowledge-enhanced multimodal framework for RNA-small molecule interaction prediction built on the **RSID** benchmark. The model integrates RNA sequence, RNA secondary structure, RNA semantic information, small-molecule structure, and small-molecule semantic information within a dual-branch architecture.

The accompanying RSID benchmark contains **1,665 RNA-small molecule interaction records**, covering **211 RNAs**, **857 small molecules**, and **105 peer-reviewed publications**.

![StruSem-RMI framework](figures/framework.jpg)

## Overview

StruSem-RMI combines five input modalities:

- **RNA sequence** encoded by RNABERT
- **RNA secondary structure** represented as a relation-aware graph and encoded by RGCN
- **RNA semantic information** encoded by BioBERT
- **Small-molecule structure** encoded from SMILES by ChemBERTa
- **Small-molecule semantic information** encoded by BioBERT

The modality-specific representations are projected into a shared latent space, fused with mask-aware adaptive weighting, processed through direction-specific branch transformations and interaction-level representation learning, and optimized using weighted binary cross-entropy with an auxiliary interaction contrastive loss.

In the five-fold warm-start evaluation, StruSem-RMI achieved:

| Metric | Performance |
|---|---:|
| AUC | 88.65 ± 0.50% |
| AUPR | 92.79 ± 0.59% |

## Repository Structure

```text
.
├── data/
│   ├── RSID/
│   │   ├── Molecule.xlsx
│   │   ├── RNA.xlsx
│   │   └── RNA-Molecule.xlsx
│   └── processed.zip
├── figures/
├── model/
├── prediction/
├── README.md
├── create_data.py
├── environment.yml
├── model.py
├── predict.py
├── requirements.txt
├── training.py
└── utils.py
```

Download the pretrained encoders into `pretrained_models/` as described below.
The `data/processed/` and `result/` directories are generated during data preparation and training.

## Installation

The original experimental environment used Python 3.11, PyTorch 2.5.1
(CUDA 12.1), PyTorch Geometric 2.6.1 and Transformers 4.46.3.

From the repository root, create and activate the environment:

```bash
conda env create -f environment.yml
conda activate StruSem-RMI
```

Install PyTorch 2.5.1 for your hardware. For example, to use the original CUDA 12.1 build:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only systems or other CUDA builds, follow the
[official PyTorch 2.5.1 installation instructions](https://pytorch.org/get-started/previous-versions/#v251)
instead. End-to-end compatibility on other platforms has not been verified.

Install the remaining dependencies and verify package compatibility:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

## Pretrained Models

Download the following checkpoints into their corresponding local directories:

| Encoder | Download | Local directory |
|---|---|---|
| ChemBERTa | [ChemBERTa-77M-MTR](https://huggingface.co/DeepChem/ChemBERTa-77M-MTR) | `pretrained_models/ChemBERTa-77M-MTR/` |
| BioBERT | [biobert-base-cased-v1.2](https://huggingface.co/dmis-lab/biobert-base-cased-v1.2) | `pretrained_models/biobert-base-cased-v1.2/` |
| RNABERT | [RNABERT-StruSem-RMI](https://huggingface.co/zxliu54/RNABERT-StruSem-RMI) | `pretrained_models/rnabert/` |

### RNABERT installation

No separate RNABERT package is required. After installing the dependencies, run:

```bash
hf download zxliu54/RNABERT-StruSem-RMI config.json model.safetensors vocab.txt special_tokens_map.json tokenizer_config.json --local-dir pretrained_models/rnabert
```

Alternatively, download the files manually from the
[RNABERT-StruSem-RMI repository](https://huggingface.co/zxliu54/RNABERT-StruSem-RMI/tree/main).

```text
pretrained_models/
├── ChemBERTa-77M-MTR/
├── biobert-base-cased-v1.2/
└── rnabert/
    ├── config.json
    ├── model.safetensors
    ├── vocab.txt
    ├── special_tokens_map.json
    └── tokenizer_config.json
```

The supplied checkpoint is loaded by `create_data.py` using:

```python
from transformers import AutoModel
from create_data import SimpleRnaTokenizer

path = "pretrained_models/rnabert"
tokenizer = SimpleRnaTokenizer.from_pretrained(path)
model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
```

Use the original tokenizer and vocabulary to reproduce the 120-dimensional
RNA sequence features (`pooler_output`, maximum input length of 267 tokens).

### Checkpoint verification

| File | SHA-256 |
|---|---|
| `model.safetensors` | `eb3a6d402126a5f5bf1972e9679a1f22484e73e920b28901618aed4767d31082` |
| `config.json` | `e67e6e33fa63d178e3b7b3921c1a8efa5e10a1db3cee8b017c38c83c87f3fb8f` |
| `vocab.txt` | `686c991af8379cbb812ada930086ad17f820327a99097eb7857ae38ef2da2572` |

```bash
python -c "import hashlib; from pathlib import Path; p=Path('pretrained_models/rnabert'); [print(n, hashlib.sha256((p/n).read_bytes()).hexdigest()) for n in ('model.safetensors','config.json','vocab.txt')]"
```

Compare the hashes with the table above. For detailed preprocessing settings,
model attribution and licensing, see the [model card](https://huggingface.co/zxliu54/RNABERT-StruSem-RMI)
and Supplementary Method S6. RNABERT is credited to its
[original authors](https://doi.org/10.1093/nargab/lqac012).

## Dataset Preparation

Place the RSID input files in:

```text
data/RSID/
├── Molecule.xlsx
├── RNA.xlsx
└── RNA-Molecule.xlsx
```

The training pipeline expects the following core fields.

### `Molecule.xlsx`

| Column | Description |
|---|---|
| `Small molecule_ID` | Unique small-molecule identifier |
| `SMILES` | Standardized molecular representation |
| `Small molecule information` | Small-molecule semantic description |

### `RNA.xlsx`

| Column | Description |
|---|---|
| `RNA_ID` | Unique RNA identifier |
| `1D Sequence` | RNA nucleotide sequence |
| `Dot bracket` | Sequence-aligned secondary structure |
| `RNA information` | RNA semantic description |

### `RNA-Molecule.xlsx`

| Column | Description |
|---|---|
| `RNA_ID` | RNA identifier |
| `Small molecule_ID` | Small-molecule identifier |
| `label` | Binary interaction label (`0` or `1`) |

## Training

Run:

```bash
python training.py
```

The training script automatically:

1. performs stratified five-fold splitting,
2. extracts and caches pretrained multimodal features when necessary,
3. trains the full StruSem-RMI model,
4. selects checkpoints according to validation AUC,
5. applies early stopping, and
6. saves fold-level evaluation results.

Offline features are cached under:

```text
data/processed/
```

Preprocessed data for Fold 1 of the warm-start evaluation are provided in `data/processed.zip`. Extract the archive into `data/` before training.

Trained checkpoints are saved as:

```text
model/RSID_fold1.pt
model/RSID_fold2.pt
...
model/RSID_fold5.pt
```

Training metrics are written to:

```text
result/
```

Common training options can be changed from the command line, for example:

```bash
python training.py --epochs 100 --batch_size 32 --lr 5e-4 --n_splits 5
```

## Prediction

Prediction supports both XLSX (`.xlsx`) and CSV (`.csv`) input files.

By default, prediction reads:

```text
prediction/example.xlsx
```

Both input formats use the same column names:

| Column | Description |
|---|---|
| `SMILES` | Small-molecule SMILES |
| `Small molecule information` | Small-molecule semantic description |
| `1D Sequence` | RNA sequence |
| `RNA information` | RNA semantic description |
| `Dot bracket` | RNA secondary structure |

The semantic annotation fields and the dot-bracket secondary-structure field may be left empty when the corresponding information is unavailable. All five column headers must be retained.

**Note:** The SMILES string must contain more than five characters for the molecular structure modality to be considered available. Otherwise, this modality is masked during multimodal fusion, rather than excluding the entire RNA–small molecule interaction pair.

Before prediction, make sure the checkpoint path in `predict.py` points to the desired trained model. The default is:

```text
model/RSID_fold1.pt
```

### Run prediction

From the repository root, run the default XLSX example:

```bash
python predict.py
```

The default output is `prediction/prediction_results.xlsx`.

To use CSV input, specify the input file:

```bash
python predict.py --input prediction/example.csv
```

If `example.csv` is not already available, convert the existing XLSX example without changing its column names:

```bash
python -c "import pandas as pd; pd.read_excel('prediction/example.xlsx').to_csv('prediction/example.csv', index=False, encoding='utf-8-sig')"
```

To save the predictions in CSV format:

```bash
python predict.py --input prediction/example.csv --output prediction/prediction_results.csv
```

Both `--input` and `--output` accept `.xlsx` or `.csv` paths. The file format is selected automatically from the filename extension. If `--output` is omitted, predictions are saved to `prediction/prediction_results.xlsx`, regardless of the input format.

To display the available command-line options:

```bash
python predict.py --help
```

All commands use the same default checkpoint, `model/RSID_fold1.pt`.

The output retains the original input columns and includes the following prediction columns:

| Column | Description |
|---|---|
| `Interaction_Score` | Continuous positive-class prediction score (0–1), obtained by applying the sigmoid function to the model output. Higher scores indicate a stronger model prediction of interaction and can be used to rank candidate ligands in descending order. |
| `Prediction` | Binary prediction: `1` (predicted interaction) when `Interaction_Score` is greater than or equal to 0.5; `0` (predicted non-interaction) otherwise. |

The `Interaction_Score` is a model-derived score, not a calibrated probability of interaction. Use continuous scores rather than binary predictions when calculating ROC-AUC or AUPR.

## RSID

RSID is a manually curated, literature-traceable benchmark for RNA-small molecule interaction prediction. It integrates RNA sequences, sequence-aligned secondary structures, standardized molecular representations, quantitative interaction evidence, and entity-indexed semantic annotations.

RSID web platform: [https://rsid.hzau.edu.cn](https://rsid.hzau.edu.cn)
