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
├── training.py
├── create_data.py
├── model.py
├── predict.py
├── utils.py
├── requirements.txt
├── environment.yml
├── legacy/
│   ├── requirements-original-cu121.txt
│   ├── environment-original-cu121.yml
│   └── README-original.md
├── figures/
│   └── framework.jpg
├── data/
│   └── RSID/
│       ├── Molecule.xlsx
│       ├── RNA.xlsx
│       └── RNA-Molecule.xlsx
├── pretrained_models/
│   ├── ChemBERTa-77M-MTR/
│   ├── biobert-base-cased-v1.2/
│   └── rnabert/
├── model/
├── result/
└── prediction/
    └── example.xlsx
```

## Requirements and installation

StruSem-RMI was originally developed with Python 3.11, PyTorch 2.5.1
(CUDA 12.1 build), PyTorch Geometric 2.6.1 and Transformers 4.46.3.
**The public installation procedure is no longer tied to CUDA 12.1.**
Install PyTorch for your operating system and hardware *before* the
remaining Python dependencies.

The original machine-exported configuration has been retained under
`legacy/` for provenance and comparison:
- `legacy/requirements-original-cu121.txt`
- `legacy/environment-original-cu121.yml`

The historical exports include absolute local build paths, Linux-specific
package builds, and CUDA-specific dependencies. They document the original
machine but are **not** recommended for direct installation on other systems.

### Step 1: Create a clean Python environment

From the repository root, using Conda or Miniconda:

```bash
conda env create -f environment.yml
conda activate StruSem-RMI
python -m pip install --upgrade pip
```

The new `environment.yml` deliberately installs only Python 3.11 and pip.
It does **not** install a CPU or CUDA variant of PyTorch. Users without Conda
may create a Python 3.11 virtual environment instead and then follow Steps 2–4.

### Step 2: Install PyTorch for your hardware

**Choose exactly ONE option below.** The examples preserve the original
PyTorch major/minor version (2.5.1) for comparison with the published setup.

**Option A — CPU-only (Linux / Windows):**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

**Option B — NVIDIA GPU with the CUDA 11.8 PyTorch build (Linux / Windows):**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
```

**Option C — NVIDIA GPU with the CUDA 12.1 PyTorch build (original build):**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

**Option D — NVIDIA GPU with the CUDA 12.4 PyTorch build (Linux / Windows):**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

**Option E — macOS (PyTorch's standard macOS wheels):**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
```

For an NVIDIA GPU, first verify the driver with `nvidia-smi`, then choose a
compatible PyTorch build. The CUDA version reported by `torch.version.cuda`
is the CUDA runtime used by that PyTorch build; it does not need to equal
the locally installed CUDA toolkit version in every setup.

Official version-specific commands:
https://pytorch.org/get-started/previous-versions/

### Step 3: Install the remaining Python requirements

```bash
python -m pip install -r requirements.txt
python -m pip check
```

`requirements.txt` contains the portable Python-level dependencies, including
PyTorch Geometric 2.6.1, but intentionally excludes `torch`, `torchvision`,
`torchaudio`, `triton`, all `nvidia-*` packages, and any `file:///...` build paths.
This prevents it from forcing the wrong PyTorch/CUDA build.

PyTorch Geometric 2.6.1 supports a minimal installation without optional
compiled extension packages. If a specific model operation needs an extension
(e.g., `torch_scatter` or `torch_sparse`), install the wheel matching your
**actual** PyTorch and CUDA build by following its official instructions:
https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html

### Step 4: Verify imports and selected device

```bash
python -c "import torch; import torch_geometric; import transformers; from rdkit import Chem; print('torch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('PyG:', torch_geometric.__version__); print('Transformers:', transformers.__version__); print('RDKit:', Chem.MolFromSmiles('CCO') is not None)"
python -m pip check
```

On a CPU-only installation, `torch.cuda.is_available()` is expected to be
`False`. On an NVIDIA GPU installation with a supported driver and hardware,
it is ordinarily expected to be `True`.

**Runtime validation:** Import checks do not establish that the whole training
or prediction workflow works on every operating system or CPU-only setup.
After installing pretrained weights and the example input, verify
`python predict.py` with the intended checkpoint and device. If a checkpoint
was saved on GPU, loading on CPU may require `map_location="cpu"` in the
model-loading code. Check any hard-coded CUDA device selections in training
and prediction scripts before claiming CPU compatibility. Different PyTorch
builds and hardware may produce slightly different numerical results.

### Compatibility snapshot

| Component | Reference version | Portable approach |
|---|---|---|
| Python | 3.11.11 originally | 3.11 |
| PyTorch | 2.5.1+cu121 originally | 2.5.1, CPU or compatible CUDA build |
| PyTorch Geometric | 2.6.1 | Pinned in requirements.txt |
| Transformers | 4.46.3 | Pinned in requirements.txt |
| RDKit | 2024.09.6 | Public PyPI package, pinned |
| scikit-learn | 1.5.1 | Pinned in requirements.txt |
| pandas | 2.0.3 | Pinned in requirements.txt |
| NumPy | 1.26.4 | Pinned in requirements.txt |

The portable installation commands have been documented from upstream
installation guidance; successful end-to-end training and prediction should
be recorded separately for each platform that is claimed to be tested.

## Pretrained Models

Download the following pretrained models and place them under `pretrained_models/`:

- [ChemBERTa-77M-MTR](https://huggingface.co/DeepChem/ChemBERTa-77M-MTR)
- [BioBERT base cased v1.2](https://huggingface.co/dmis-lab/biobert-base-cased-v1.2)
- [RNABERT-StruSem-RMI](https://huggingface.co/zxliu54/RNABERT-StruSem-RMI) (the adapted RNABERT checkpoint used in StruSem-RMI)

The expected local directory layout is:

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

Keep the configuration, weights, and tokenizer files for each pretrained
encoder in its corresponding directory. The scripts load the encoders from
local directories, so the pretrained files must be available before generating
offline features, training from scratch, or running prediction on new inputs.

### RNABERT download and installation

RNABERT is used as an RNA sequence feature encoder in StruSem-RMI, not as
a separately installed Python package. The adapted checkpoint and its
configuration and vocabulary files are hosted in the
[RNABERT-StruSem-RMI model repository](https://huggingface.co/zxliu54/RNABERT-StruSem-RMI).

After completing the Python environment setup above, run the following command
from the root of StruSem-RMI:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='zxliu54/RNABERT-StruSem-RMI', local_dir='pretrained_models/rnabert', allow_patterns=['config.json','model.safetensors','vocab.txt','special_tokens_map.json','tokenizer_config.json'])"
```

The `huggingface_hub` library is a dependency of Transformers. Alternatively,
download the files manually from the
[Files and versions](https://huggingface.co/zxliu54/RNABERT-StruSem-RMI/tree/main)
page and place them in `pretrained_models/rnabert/` as shown above.

Use `model.safetensors` for checksum-based reproducibility. The model
repository also contains `pytorch_model.bin`; downloading both weight
serializations is not necessary for the procedure above. For version-pinned
downloads, record the full commit SHA of the selected Hugging Face revision
and pass it as the `revision` argument to `snapshot_download`.

### RNABERT configuration and checkpoint integrity

The checkpoint uses a Transformers-compatible `BertModel` architecture.
Its configuration specifies six Transformer layers, a hidden size of 120,
12 attention heads, a vocabulary size of 26, and a maximum positional
capacity of 440 tokens.

The following SHA-256 checksums identify the checkpoint files documented
for StruSem-RMI:

| File | SHA-256 |
|---|---|
| `model.safetensors` | `eb3a6d402126a5f5bf1972e9679a1f22484e73e920b28901618aed4767d31082` |
| `config.json` | `e67e6e33fa63d178e3b7b3921c1a8efa5e10a1db3cee8b017c38c83c87f3fb8f` |
| `vocab.txt` | `686c991af8379cbb812ada930086ad17f820327a99097eb7857ae38ef2da2572` |

The weight checksum identifies the RNABERT checkpoint used in the original StruSem-RMI experiments.
To check the downloaded files on Linux, run:

```bash
sha256sum pretrained_models/rnabert/model.safetensors pretrained_models/rnabert/config.json pretrained_models/rnabert/vocab.txt
```

On Windows, macOS, or Linux, the same checksums can also be obtained using Python:

```bash
python -c "import hashlib; from pathlib import Path; p=Path('pretrained_models/rnabert'); [print(n, hashlib.sha256((p/n).read_bytes()).hexdigest()) for n in ('model.safetensors','config.json','vocab.txt')]"
```

Compare the resulting hashes against the table before extracting features.
The upstream checkpoint revision was not recorded in the available local
checkpoint inventory. The checksums identify the files documented for
reproduction, rather than establishing their original upstream revision.

### RNABERT feature extraction

The original feature-extraction pipeline in `create_data.py` loads the
local RNABERT checkpoint using Transformers `AutoModel` and reads the
matching `vocab.txt` through the custom `SimpleRnaTokenizer` implemented
in the same script. Use that tokenizer rather than substituting
`AutoTokenizer` or another RNABERT implementation.

| Setting | Value |
|---|---|
| Model directory | `pretrained_models/rnabert/` |
| Architecture | `BertModel` |
| Tokenizer | `SimpleRnaTokenizer` |
| Maximum RNA input length | 267 tokens |
| Feature representation | `pooler_output` |
| Embedding dimension | 120 |
| Encoder mode | Evaluation mode |
| Feature extraction | Offline, without gradient computation |

The original tokenizer behavior is preserved for reproducibility. The
supplied vocabulary declares `<pad>`, `<cls>`, `<eos>` and `<unk>` at IDs
0, 1, 2 and 3, respectively. The project's `SimpleRnaTokenizer` looks up
`[PAD]`, `[CLS]`, `[SEP]` and `[UNK]`, using fallback values when those
strings are absent. With the supplied vocabulary, its effective padding,
initial-boundary, final-boundary and unknown-token IDs are 0, 2, 3 and 1,
respectively. Changing this mapping would change the input encoding and
would require regenerating the cached RNA features and re-evaluating the
downstream model.

For the feature-extraction example, original RNABERT citation and model
attribution, see the
[RNABERT-StruSem-RMI model card](https://huggingface.co/zxliu54/RNABERT-StruSem-RMI).
The RNABERT checkpoint is an RNA sequence encoder, not a standalone
RNA-small molecule interaction predictor.

### Optional local loading check

To check that the local RNABERT weights can be loaded without creating
an additional script, run the following command from the repository root:

```bash
python -c "import torch; from transformers import AutoModel; m=AutoModel.from_pretrained('pretrained_models/rnabert', local_files_only=True, use_safetensors=True).eval(); x=torch.tensor([[2,6,9,8,7,3]]); y=m(input_ids=x, attention_mask=torch.ones_like(x)).pooler_output; assert y.shape == (1,120) and torch.isfinite(y).all().item(); print('RNABERT pooler output:', y.shape)"
```

The expected output is `RNABERT pooler output: torch.Size([1, 120])`.
This is a local model-loading and forward-pass check with example token IDs,
not a complete test of the original preprocessing or downstream workflow.

The checkpoint configuration records Transformers 4.49.0, whereas the
original StruSem-RMI environment specifies Transformers 4.46.3. This
configuration metadata does not, by itself, establish a minimum software
version. Use the documented project environment and verify loading and
feature extraction before reproducing the downstream experiments.

RNABERT was originally developed by Manato Akiyama and Yasubumi Sakakibara
([original publication](https://doi.org/10.1093/nargab/lqac012);
[original implementation](https://github.com/mana438/RNABERT)).
See the model card for additional upstream attribution and licensing
information. Reuse and redistribution remain subject to the applicable
upstream license conditions.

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
