"""
Convert OpenSLR 108 Spanish/Turkish dataset to HuggingFace Dataset format.
NOTE: this dataset does not include any additional metadata but the audio and text files.
"""

import pandas as pd
from tqdm import tqdm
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

def create_spanish_turkish_dataset(dataset_path: str, output_path: str, language: str = 'es'):
    """
    Create HuggingFace dataset from Spanish or Turkish audio files.
    
    Args:
        dataset_path: Path to openslr_108_spanish_turkish directory
        output_path: Path to save the HF dataset
        language: 'es' for Spanish or 'tr' for Turkish
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    
    lang_folder = 'ES' if language == 'es' else 'TR'
    lang_full = 'Spanish' if language == 'es' else 'Turkish'
    
    print(f"Loading {lang_full} dataset from: {dataset_path / lang_folder}")
    
    audio_dir = dataset_path / lang_folder
    
    if not audio_dir.exists():
        raise ValueError(f"Directory not found: {audio_dir}")
    
    data = []
    
    # Get all .flac files
    audio_files = sorted(audio_dir.glob("*.flac"))
    
    print(f"Processing {len(audio_files)} audio files...")
    for audio_file in tqdm(audio_files):
        # Find corresponding text file
        text_file = audio_file.with_suffix('.txt')
        
        if text_file.exists():
            with open(text_file, 'r', encoding='utf-8') as f:
                text = f.read().strip()
            
            data.append({
                'audio': str(audio_file),
                'text': text,
                'sample_id': audio_file.stem,
                'language': language,
            })
    
    print(f"Total samples: {len(data)}")
    
    # Create DataFrame and then Dataset
    df = pd.DataFrame(data)
    dataset = Dataset.from_pandas(df)
    
    # Cast audio column to Audio feature
    dataset = dataset.cast_column("audio", Audio())
    
    # Compute duration for each sample
    dataset = dataset.map(get_duration)
    
    # Put all into test split
    dataset_dict = DatasetDict({
        'test': dataset,
    })
    
    # Save to disk
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving dataset to: {output_path}")
    dataset_dict.save_to_disk(output_path)
    
    print(f"\n{lang_full} Dataset statistics:")
    print(f"  Test samples: {len(dataset_dict['test'])}")
    print(f"  Features: {dataset_dict['test'].features}")
    
    return dataset_dict


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert Spanish/Turkish dataset to HuggingFace format')
    parser.add_argument(
        '--input',
        default='../asr_datasets/openslr_108_spanish_turkish',
        help='Path to Spanish/Turkish dataset directory'
    )
    parser.add_argument(
        '--output',
        default='./spanish_hf_dataset',
        help='Path to save HuggingFace dataset'
    )
    parser.add_argument(
        '--language',
        choices=['es', 'tr'],
        default='es',
        help='Language to process: es (Spanish) or tr (Turkish)'
    )
    
    args = parser.parse_args()
    
    create_spanish_turkish_dataset(args.input, args.output, args.language)
    print(f"\n✓ {args.language.upper()} HuggingFace dataset created successfully!")
