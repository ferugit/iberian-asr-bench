"""
This script merges multiple HuggingFace datasets into a single dataset.
Maintains common columns across datasets.
It assumes that the datasets are already created and stored on disk.
I will merge all data splits (train/test/validation) from each dataset as I am only evaluating ASR for languages. 
The most important information to preserve is the of course, audio and text columns, but also language and dataset source.
"""


import os
import argparse
from tqdm import tqdm
from collections import Counter

from datasets import load_from_disk, concatenate_datasets, Audio

def main(args):
    # Define the path to the datasets directory
    data_dir = args.data_dir
    output_name = args.output_name

    # List of dataset directories to merge
    dataset_dirs = [
        "basque_hf_dataset",
        "catalan_hf_dataset",
        "galician_hf_dataset",
        "german_hf_dataset",
        "portuguese_hf_dataset",
        "spanish_hf_dataset",
        "turkish_hf_dataset",
    ]

    # Initialize a list to hold all datasets
    merged_dataset = []

    # Common columns to preserve
    common_columns = ['audio', 'text', 'language', 'source', 'original_split', 'duration', 'sample_id', 'sex']

    # Iterate over each dataset directory
    for dataset_dir in dataset_dirs:
        dataset_path = os.path.join(data_dir, dataset_dir)
        try:
            dataset = load_from_disk(dataset_path)
        except Exception as e:
            print(f"Error loading dataset from {dataset_path}: {e}")
            continue

        # Add source and language columns to each split
        for split in tqdm(dataset.keys(), desc=f"Processing {dataset_dir}"):
            split_dataset = dataset[split]

            # if portuguese, skip train and dev splits
            if dataset_dir == "portuguese_hf_dataset" and split in ['train', 'validation']:
                print(f"Skipping {dataset_dir} split {split}")
                continue

            source_name = dataset_dir.replace("_hf_dataset", "")
            language_code = source_name.split('_')[0]  # e.g., 'spanish' from 'spanish_hf_dataset'

            if 'source' not in split_dataset.column_names:
                split_dataset = split_dataset.add_column('source', [source_name] * len(split_dataset))
            if 'language' not in split_dataset.column_names:
                split_dataset = split_dataset.add_column('language', [language_code] * len(split_dataset))

            # Add original_split column
            split_dataset = split_dataset.add_column('original_split', [split] * len(split_dataset))

            # Keep only common columns
            columns_to_remove = [col for col in split_dataset.column_names if col not in common_columns]
            split_dataset = split_dataset.remove_columns(columns_to_remove)

            # Ensure audio sample rate consistency: 16kHz
            if 'audio' in split_dataset.column_names:
                # Use Audio(sampling_rate=16000) when casting the column. The Audio feature
                # does not provide a `cast_sample_rate` method; instead provide a new
                # Audio(...) instance to `cast_column` so audio will be decoded/resampled
                # to the requested sampling rate when accessed.
                split_dataset = split_dataset.cast_column("audio", Audio(sampling_rate=16000))

            # Check that 'sample_id' column exists
            if 'sample_id' not in split_dataset.column_names:
                print(f"Warning: 'sample_id' column not found in {dataset_dir} split {split}. Skipping this split.")
                continue

            # Force sample_id to string
            split_dataset = split_dataset.map(lambda x: {"sample_id": [str(i) for i in x["sample_id"]]},batched=True)

            # Append to the merged dataset
            merged_dataset.append(split_dataset)

    # Concatenate all datasets into a single test set
    if merged_dataset:
        final_dataset = concatenate_datasets(merged_dataset)
    else:
        print("No datasets to merge. Exiting.")
        return

    # Make sure that there is no duplicate sample_ids: if duplicated, print duplicated ids
    sample_ids = final_dataset['sample_id']
    id_counts = Counter(sample_ids)
    duplicated_ids = [sid for sid, count in id_counts.items() if count > 1]
    if len(duplicated_ids) > 0:
        print("Warning: Duplicate sample_ids found in the merged dataset:")
        # Print number of duplicates
        print(f"Number of duplicated sample_ids: {len(duplicated_ids)}")
        for dup in duplicated_ids:
            print(dup)
        
        # Remove duplicates based on sample_id
        final_dataset = final_dataset.filter(lambda example, idx: id_counts[example['sample_id']] == 1 or idx == sample_ids.index(example['sample_id']), with_indices=True)

    # count final number of samples
    print(f"Final number of samples in merged dataset: {len(final_dataset)}")

    # Count unique ids
    unique_ids = set(final_dataset['sample_id'])
    print(f"Number of unique sample_ids in merged dataset: {len(unique_ids)}")

    # Save the merged dataset to disk
    output_dir = os.path.join(data_dir, output_name)
    os.makedirs(output_dir, exist_ok=True)
    final_dataset.save_to_disk(output_dir)

    print(f"Merged dataset saved to {output_dir}")

    # Save a tsv too with all metadata except audio
    df_metadata = final_dataset.to_pandas()
    df_metadata = df_metadata.drop(columns=['audio'])
    tsv_path = os.path.join(output_dir, "merged_dataset_metadata.tsv")
    df_metadata.to_csv(tsv_path, sep='\t', index=False)
    print(f"Merged dataset metadata saved to {tsv_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Merge multiple HuggingFace datasets into a single dataset')
    parser.add_argument(
        '--data_dir',
        default='data',
        help='Path to the directory containing the datasets'
    )
    parser.add_argument(
        '--output_name',
        default='merged_hf_dataset',
        help='Name of the directory to save the merged HuggingFace dataset'
    )
    args = parser.parse_args()

    main(args)
