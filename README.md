# Iberian ASR Bench — data compilation

Code to download the public corpora and build the Hugging Face evaluation dataset used in
[*Benchmarking Automatic Speech Recognition Tools for Iberian Languages*](https://arxiv.org/abs/2609.36920).
This repo contains **data preparation only**.

## Datasets (85.37 h total)

| Dataset | Language | Hours | Samples | Split used | License |
|---|---|---|---|---|---|
| [OpenSLR 69](https://openslr.org/69/) | Catalan | 9.42 | 4240 | all | CC BY-SA 4.0 |
| [OpenSLR 76](https://openslr.org/76/) | Basque | 13.86 | 7136 | all | CC BY-SA 4.0 |
| [OpenSLR 77](https://openslr.org/77/) | Galician | 10.32 | 5587 | all | CC BY-SA 4.0 |
| [OpenSLR 108](https://openslr.org/108/) (MediaSpeech) | Spanish | 10 | 2507 | all | CC BY 4.0 |
| [OpenSLR 108](https://openslr.org/108/) (MediaSpeech) | Turkish | 10 | 2513 | all | CC BY 4.0 |
| OpenSLR 94 (MLS) | Portuguese | 3.74 | 871 | test | CC BY 4.0 |
| Common Voice cv-corpus-24.0 | German | 28.03 | 16202 | test | CC0 |

## Usage

```bash
pip install -r requirements.txt

# 1. OpenSLR 69/76/77/108 + MLS Portuguese
python src/download_datasets.py --all

# 2. German Common Voice (needs a Mozilla Data Collective API key and jq)
MDC_API_KEY=... bash scripts/download_german_data.sh

# 3. Convert to per-language HF datasets and merge
bash scripts/prepare_hf_datasets.sh      # -> data/merged_hf_dataset
```

Merged schema: `audio`, `text`, `language`, `source`, `original_split`, `duration`, `sample_id`, `sex`.
Portuguese train/validation splits are dropped at merge time.

## Citation

```bibtex
@misc{lópez2026benchmarkingautomaticspeechrecognition,
      title={Benchmarking Automatic Speech Recognition Tools for Iberian Languages},
      author={Fernando López and Pablo Gómez and David Solans and Paulo Villegas and Jordi Luque},
      year={2026},
      eprint={2609.36920},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2609.36920},
}
```
