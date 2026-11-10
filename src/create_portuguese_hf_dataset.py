"""
Convert OpenSLR 94 Portuguese (MLS) dataset to HuggingFace Dataset format.

This script processes the Multilingual LibriSpeech (MLS) Portuguese dataset from OpenSLR,
which contains transcribed audiobook speech data. The dataset includes train, dev, and test splits.

Dataset structure:
- train/dev/test directories each containing:
  - transcripts.txt: ID to text mapping
  - segments.txt: ID to source URL and timing info
  - audio/: Hierarchical directory structure (speaker_id/book_id/*.opus files)
- metainfo.txt: Speaker metadata (speaker_id, gender, partition, book info)
"""

import pandas as pd
from tqdm import tqdm
from pathlib import Path

from datasets import Dataset, Audio, DatasetDict


def parse_metainfo(metainfo_path: Path) -> dict:
    """
    Parse the metainfo.txt file to extract speaker gender information.
    
    Args:
        metainfo_path: Path to metainfo.txt
        
    Returns:
        Dictionary mapping speaker_id to gender
    """
    speaker_gender = {}
    
    if not metainfo_path.exists():
        print(f"Warning: metainfo.txt not found at {metainfo_path}")
        return speaker_gender
    
    with open(metainfo_path, 'r', encoding='utf-8') as f:
        # Skip header line
        next(f)
        
        for line in f:
            parts = line.strip().split('|')
            if len(parts) >= 2:
                speaker_id = parts[0].strip()
                gender = parts[1].strip()
                
                if speaker_id and gender in ['M', 'F']:
                    # Convert to full gender names
                    speaker_gender[speaker_id] = 'male' if gender == 'M' else 'female'
    
    return speaker_gender


def process_split(split_dir: Path, speaker_gender: dict, split_name: str) -> list:
    """
    Process a single split (train/dev/test) of the dataset.
    
    Args:
        split_dir: Path to the split directory
        speaker_gender: Dictionary mapping speaker_id to gender
        split_name: Name of the split (for logging)
        
    Returns:
        List of data dictionaries
    """
    transcripts_file = split_dir / "transcripts.txt"
    audio_dir = split_dir / "audio"
    
    if not transcripts_file.exists():
        raise ValueError(f"Transcripts file not found: {transcripts_file}")
    
    if not audio_dir.exists():
        raise ValueError(f"Audio directory not found: {audio_dir}")
    
    print(f"Processing {split_name} split...")
    
    data = []
    
    # Read transcripts
    with open(transcripts_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc=f"Loading {split_name}"):
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                audio_id = parts[0].strip()
                text = parts[1].strip()
                
                # Parse audio_id to extract speaker and book IDs
                # Format: speaker_id_book_id_segment_id
                id_parts = audio_id.split('_')
                if len(id_parts) >= 3:
                    speaker_id = id_parts[0]
                    book_id = id_parts[1]
                    
                    # Construct audio file path
                    audio_file = audio_dir / speaker_id / book_id / f"{audio_id}.opus"
                    
                    if audio_file.exists():
                        # Get gender from metadata
                        sex = speaker_gender.get(speaker_id, 'unknown')
                        
                        data.append({
                            'audio': str(audio_file),
                            'text': text,
                            'speaker_id': speaker_id,
                            'sex': sex,
                            'language': 'pt',
                            'sample_id': audio_id,  # Full audio ID as sample ID
                            'book_id': book_id,
                            'chapter_id': '_'.join(id_parts[2:-1]) if len(id_parts) > 3 else id_parts[2]
                        })
    
    return data


def get_duration(batch):
    try:
        audio_data = batch["audio"]["array"]
        sampling_rate = batch["audio"]["sampling_rate"]
        duration = len(audio_data) / sampling_rate
        return {"duration": duration}
    except Exception as e:
        print(f"Error calculating duration for audio: {e}")
        return {"duration": 0}


def create_portuguese_dataset(dataset_path: str, output_path: str):
    """
    Create HuggingFace dataset from Portuguese MLS audio files.
    
    This function processes all three splits (train, dev, test) of the 
    Multilingual LibriSpeech Portuguese dataset.
    
    Args:
        dataset_path: Path to openslr_94_portuguese_mls/mls_portuguese_opus directory
        output_path: Path to save the HF dataset
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    
    print(f"Loading Portuguese MLS dataset from: {dataset_path}")
    
    # Check if path exists
    if not dataset_path.exists():
        raise ValueError(f"Dataset path not found: {dataset_path}")
    
    # Parse metadata for speaker gender information
    metainfo_path = dataset_path / "metainfo.txt"
    speaker_gender = parse_metainfo(metainfo_path)
    print(f"Loaded gender information for {len(speaker_gender)} speakers")
    
    # Process each split
    splits = {}
    
    for split_name in ['train', 'dev', 'test']:
        split_dir = dataset_path / split_name
        
        if split_dir.exists():
            split_data = process_split(split_dir, speaker_gender, split_name)
            print(f"{split_name.capitalize()} samples: {len(split_data)}")
            
            # Create DataFrame and then Dataset
            df = pd.DataFrame(split_data)
            dataset = Dataset.from_pandas(df)
            
            # Cast audio column to Audio feature
            dataset = dataset.cast_column("audio", Audio())

            # Compute duration for each sample
            dataset = dataset.map(get_duration)
            
            splits[split_name] = dataset
        else:
            print(f"Warning: {split_name} directory not found, skipping...")
    
    if not splits:
        raise ValueError("No valid splits found in the dataset")
    
    # Create DatasetDict
    # Note: MLS uses 'dev' instead of 'validation', so we'll rename it
    dataset_dict = DatasetDict({
        'train': splits['train'],
        'validation': splits['dev'],
        'test': splits['test']
    })
    
    # Save to disk
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving dataset to: {output_path}")
    dataset_dict.save_to_disk(output_path)
    
    print("\nPortuguese MLS Dataset statistics:")
    print(f"  Train samples: {len(dataset_dict['train'])}")
    print(f"  Validation samples: {len(dataset_dict['validation'])}")
    print(f"  Test samples: {len(dataset_dict['test'])}")
    print(f"  Features: {dataset_dict['train'].features}")
    
    # Print gender distribution
    for split_name in ['train', 'validation', 'test']:
        df = dataset_dict[split_name].to_pandas()
        print(f"\n  {split_name.capitalize()} gender distribution:")
        print(df['sex'].value_counts().to_string())
    
    return dataset_dict


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert Portuguese MLS dataset to HuggingFace format',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--input',
        default='asr_datasets/openslr_94_portuguese_mls/mls_portuguese_opus',
        help='Path to Portuguese MLS dataset directory (mls_portuguese_opus)'
    )
    parser.add_argument(
        '--output',
        default='data/portuguese_hf_dataset',
        help='Path to save HuggingFace dataset'
    )
    
    args = parser.parse_args()
    
    create_portuguese_dataset(args.input, args.output)
    print("\n✓ Portuguese MLS HuggingFace dataset created successfully!")
