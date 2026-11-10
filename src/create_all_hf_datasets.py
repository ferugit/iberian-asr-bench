"""
General script to create all HuggingFace datasets at once.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from create_catalan_hf_dataset import create_catalan_dataset
from create_basque_hf_dataset import create_basque_dataset
from create_galician_hf_dataset import create_galician_dataset
from create_german_cv_hf_dataset import create_german_dataset
from create_portuguese_hf_dataset import create_portuguese_dataset
from create_spanish_turkish_hf_dataset import create_spanish_turkish_dataset


def create_all_datasets(base_input_dir: str = "asr_datasets", base_output_dir: str = "data"):
    """
    Create all HuggingFace datasets from downloaded ASR datasets.
    
    Args:
        base_input_dir: Base directory containing all downloaded datasets
        base_output_dir: Base directory to save all HF datasets
    """
    base_input = Path(base_input_dir)
    base_output = Path(base_output_dir)
    
    datasets_config = [
        {
            'name': 'Catalan',
            'input': base_input / 'openslr_69_catalan',
            'output': base_output / 'catalan_hf_dataset',
            'func': create_catalan_dataset,
        },
        {
            'name': 'Basque',
            'input': base_input / 'openslr_76_basque',
            'output': base_output / 'basque_hf_dataset',
            'func': create_basque_dataset,
        },
        {
            'name': 'Galician',
            'input': base_input / 'openslr_77_galician',
            'output': base_output / 'galician_hf_dataset',
            'func': create_galician_dataset,
        },
        {
            'name': 'Spanish',
            'input': base_input / 'openslr_108_spanish_turkish',
            'output': base_output / 'spanish_hf_dataset',
            'func': lambda inp, outp: create_spanish_turkish_dataset(inp, outp, 'es'),
        },
        {
            'name': 'Turkish',
            'input': base_input / 'openslr_108_spanish_turkish',
            'output': base_output / 'turkish_hf_dataset',
            'func': lambda inp, outp: create_spanish_turkish_dataset(inp, outp, 'tr'),
        },
        {
            'name': 'German',
            'input': base_input / 'german_common_voice/cv-corpus-24.0-2025-12-05/de',
            'output': base_output / 'german_hf_dataset',
            'func': create_german_dataset,
        },
        {
            'name': 'Portuguese',
            'input': base_input / 'openslr_94_portuguese_mls/mls_portuguese_opus',
            'output': base_output / 'portuguese_hf_dataset',
            'func': create_portuguese_dataset,
        },
    ]

    results = []
    
    for config in datasets_config:
        print("\n" + "="*70)
        print(f"Processing {config['name']} dataset")
        print("="*70)
        
        try:
            if config['input'].exists():
                config['func'](str(config['input']), str(config['output']))
                results.append((config['name'], 'SUCCESS', config['output']))
                print(f"✓ {config['name']} dataset created successfully!")
            else:
                print(f"⚠ Skipping {config['name']}: Input directory not found at {config['input']}")
                results.append((config['name'], 'SKIPPED', None))
        except Exception as e:
            print(f"✗ Error creating {config['name']} dataset: {e}")
            results.append((config['name'], 'FAILED', None))
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for name, status, output in results:
        status_icon = "✓" if status == "SUCCESS" else "⚠" if status == "SKIPPED" else "✗"
        print(f"{status_icon} {name:15s} - {status:10s}", end="")
        if output:
            print(f" -> {output}")
        else:
            print()
    
    success_count = sum(1 for _, status, _ in results if status == "SUCCESS")
    print(f"\n{success_count}/{len(results)} datasets created successfully!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Create all HuggingFace datasets from ASR data',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--input',
        default='asr_datasets',
        help='Base directory containing downloaded ASR datasets'
    )
    parser.add_argument(
        '--output',
        default='data',
        help='Base directory to save HuggingFace datasets'
    )
    
    args = parser.parse_args()
    
    create_all_datasets(args.input, args.output)
