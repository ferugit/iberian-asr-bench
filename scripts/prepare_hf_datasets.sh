#!/bin/bash
# Convert every downloaded corpus to a HF dataset and merge them into one evaluation set.
set -e
python -u src/create_all_hf_datasets.py --input asr_datasets --output data
python -u src/merge_hf_datasets.py --data_dir data --output_name merged_hf_dataset
