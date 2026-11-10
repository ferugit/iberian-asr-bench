"""
Convert OpenSLR 69 Catalan dataset to HuggingFace Dataset format.
"""

from pathlib import Path
from datasets import Dataset, Audio, DatasetDict
import pandas as pd
from tqdm import tqdm


def get_duration(batch):
        try:
            audio_data = batch["audio"]["array"]
            sampling_rate = batch["audio"]["sampling_rate"]
            duration = len(audio_data) / sampling_rate
            return {"duration": duration}
        except Exception as e:
            print(f"Error calculating duration for audio: {e}")
            return {"duration": 0}

def create_catalan_dataset(dataset_path: str, output_path: str):
    """
    Create HuggingFace dataset from Catalan audio files.
    
    Args:
        dataset_path: Path to openslr_69_catalan directory
        output_path: Path to save the HF dataset
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    
    print(f"Loading Catalan dataset from: {dataset_path}")
    
    # Read TSV files
    male_tsv = dataset_path / "line_index_male.tsv"
    female_tsv = dataset_path / "line_index_female.tsv"
    
    data = []
    
    # Process male speakers
    if male_tsv.exists():
        print("Processing male speakers...")
        with open(male_tsv, 'r', encoding='utf-8') as f:
            for line in tqdm(f):
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    audio_id, text = parts
                    audio_file = dataset_path / f"{audio_id}.wav"
                    if audio_file.exists():
                        data.append({
                            'audio': str(audio_file),
                            'text': text,
                            'speaker_id': audio_id.split('_')[1],  # Extract speaker ID
                            'sample_id': audio_id,  # Full audio ID as sample ID
                            'sex': 'male',
                            'language': 'ca',
                        })
    
    # Process female speakers
    if female_tsv.exists():
        print("Processing female speakers...")
        with open(female_tsv, 'r', encoding='utf-8') as f:
            for line in tqdm(f):
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    audio_id, text = parts
                    audio_file = dataset_path / f"{audio_id}.wav"
                    if audio_file.exists():
                        data.append({
                            'audio': str(audio_file),
                            'text': text,
                            'speaker_id': audio_id.split('_')[1],  # Extract speaker ID
                            'sample_id': audio_id,  # Full audio ID as sample ID
                            'sex': 'female',
                            'language': 'ca',
                        })
    
    print(f"Total samples: {len(data)}")
    
    # Create DataFrame and then Dataset
    df = pd.DataFrame(data)
    dataset = Dataset.from_pandas(df)
    
    # Cast audio column to Audio feature
    dataset = dataset.cast_column("audio", Audio())
    
    # Calculate duration and add metadata
    dataset = dataset.map(get_duration)
    
    # Put all data in a test split
    dataset_dict = DatasetDict({
        'test': dataset,
    })
    
    # Save to disk
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving dataset to: {output_path}")
    dataset_dict.save_to_disk(output_path)
    
    print("\nDataset statistics:")
    print(f"  Test samples: {len(dataset_dict['test'])}")
    print(f"  Features: {dataset_dict['test'].features}")
    
    return dataset_dict


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert Catalan dataset to HuggingFace format')
    parser.add_argument(
        '--input',
        default='../asr_datasets/openslr_69_catalan',
        help='Path to Catalan dataset directory'
    )
    parser.add_argument(
        '--output',
        default='./catalan_hf_dataset',
        help='Path to save HuggingFace dataset'
    )
    
    args = parser.parse_args()
    
    create_catalan_dataset(args.input, args.output)
    print("\n✓ Catalan HuggingFace dataset created successfully!")
