#!/usr/bin/env python3
"""
Convert Mozilla Common Voice German Standard Scripted Speech dataset to HuggingFace Dataset format.

This script processes the standard Common Voice German test split (cv-corpus-24.0),
which contains scripted/read speech recordings.
"""

import os
import pandas as pd
from pathlib import Path

from datasets import Dataset, Audio, DatasetDict


def get_duration(batch):
    try:
        audio_data = batch["audio"]["array"]
        sampling_rate = batch["audio"]["sampling_rate"]
        duration = len(audio_data) / sampling_rate
        return {"duration": duration}
    except Exception as e:
        print(f"Error calculating duration for audio: {e}")
        return {"duration": 0}


def create_german_dataset(dataset_path: str, output_path: str):
    """
    Create HuggingFace dataset from German Common Voice standard scripted speech (test split).

    Args:
        dataset_path: Path to the Common Voice German dataset directory (e.g. .../cv-corpus-24.0-2025-12-05/de)
        output_path: Path to save the HF dataset
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)

    print(f"Loading German Common Voice dataset from: {dataset_path}")

    clips_dir = dataset_path / 'clips'
    if not clips_dir.exists():
        raise ValueError(f"Clips directory not found: {clips_dir}")

    # Read test.tsv for metadata
    tsv_file = dataset_path / 'test.tsv'
    if not tsv_file.exists():
        raise ValueError(f"TSV file not found: {tsv_file}")

    print("Reading metadata from test.tsv...")
    df_metadata = pd.read_csv(tsv_file, sep='\t')
    print(f"Total entries in test.tsv: {len(df_metadata)}")

    # Read clip_durations.tsv if available
    clip_durations_file = dataset_path / 'clip_durations.tsv'
    if clip_durations_file.exists():
        print("Reading clip durations...")
        df_durations = pd.read_csv(clip_durations_file, sep='\t')
        df_durations.columns = ['clip', 'duration_ms']
        # Merge durations into metadata
        df_metadata = df_metadata.merge(df_durations, left_on='path', right_on='clip', how='left')
        if 'duration_ms' in df_metadata.columns:
            df_metadata['duration'] = df_metadata['duration_ms'] / 1000.0
            print(f"  Clips with duration info: {df_metadata['duration'].notna().sum()}")

    # Rename columns to match the standard format
    df_metadata.rename(columns={
        'path': 'audio',
        'sentence': 'text',
        'gender': 'sex',
        'client_id': 'speaker_id',
        'sentence_id': 'sample_id',
    }, inplace=True)

    # Build full audio file paths
    df_metadata['audio'] = df_metadata['audio'].apply(
        lambda x: str(clips_dir / x) if pd.notna(x) else None
    )

    # Remove rows with missing audio paths
    df_metadata = df_metadata[df_metadata['audio'].notna()]

    # Remove non-existing audio files
    print("Checking audio file existence...")
    df_metadata = df_metadata[df_metadata['audio'].apply(os.path.exists)]

    # Keep only .mp3 files
    df_metadata = df_metadata[df_metadata['audio'].str.endswith('.mp3')]

    # Remove rows with missing text
    df_metadata = df_metadata[df_metadata['text'].notna()]

    # Add language column
    df_metadata['language'] = 'de'

    # Fill missing sex values with 'unknown'
    if 'sex' in df_metadata.columns:
        df_metadata['sex'] = df_metadata['sex'].fillna('unknown')
    else:
        df_metadata['sex'] = 'unknown'

    # Standardize gender annotations to biological sex
    # Maps gender annotations to biological sex categories:
    # - male_masculine -> male (biological male)
    # - female_feminine -> female (biological female)
    # - male -> male
    # - female -> female
    # - transgender -> unknown (not biological sex)
    # - unknown -> unknown
    sex_mapping = {
        'male_masculine': 'male',
        'female_feminine': 'female',
        'male': 'male',
        'female': 'female',
        'transgender': 'unknown',
        'unknown': 'unknown',
    }
    df_metadata['sex'] = df_metadata['sex'].map(sex_mapping).fillna('unknown')

    # Select only the columns we need in the standard format
    columns_to_keep = ['audio', 'text', 'speaker_id', 'sex', 'language', 'sample_id']

    # Add optional columns if they exist
    if 'duration' in df_metadata.columns:
        columns_to_keep.append('duration')

    df_final = df_metadata[columns_to_keep].copy()

    # Make sample_id as string
    df_final['sample_id'] = df_final['sample_id'].astype(str)

    # Append "cv_de_" prefix to sample_id to avoid conflicts with other datasets
    df_final['sample_id'] = df_final['sample_id'].apply(lambda x: f"cv_de_{x}")

    print(f"Total valid samples: {len(df_final)}")
    if 'duration' in df_final.columns:
        total_hours = df_final['duration'].sum() / 3600.0
        print(f"Total duration: {total_hours:.2f} hours")

    # Create Dataset from DataFrame
    dataset = Dataset.from_pandas(df_final, preserve_index=False)

    # Cast audio column to Audio feature
    dataset = dataset.cast_column("audio", Audio())

    # Calculate duration for each audio file
    dataset = dataset.map(get_duration)

    # Put all data in test split
    dataset_dict = DatasetDict({
        'test': dataset,
    })

    # Save to disk
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving dataset to: {output_path}")
    dataset_dict.save_to_disk(output_path)

    print(f"\nGerman Common Voice Dataset statistics:")
    print(f"  Test samples: {len(dataset_dict['test'])}")
    print(f"  Features: {dataset_dict['test'].features}")

    # Print sex distribution
    df = dataset_dict['test'].to_pandas()
    print(f"\n  Test sex distribution:")
    print(df['sex'].value_counts().to_string())

    # Print duration stats
    if 'duration' in df.columns:
        print(f"\n  Total duration: {df['duration'].sum() / 3600:.2f} hours")
        print(f"  Mean duration: {df['duration'].mean():.2f} seconds")
        print(f"  Median duration: {df['duration'].median():.2f} seconds")

    return dataset_dict


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Convert German Common Voice standard scripted speech (test split) to HuggingFace format'
    )
    parser.add_argument(
        '--input',
        default='asr_datasets/german_common_voice/cv-corpus-24.0-2025-12-05/de',
        help='Path to German Common Voice dataset directory'
    )
    parser.add_argument(
        '--output',
        default='data/german_hf_dataset',
        help='Path to save HuggingFace dataset'
    )

    args = parser.parse_args()

    create_german_dataset(args.input, args.output)
    print("\n✓ German Common Voice HuggingFace dataset created successfully!")
