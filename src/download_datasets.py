#!/usr/bin/env python3
"""
Script to download ASR datasets from OpenSLR.

OpenSLR Datasets:
- OpenSLR 69: Catalan (volunteers) - Direct download
- OpenSLR 76: Basque (volunteers) - Direct download
- OpenSLR 77: Galician (volunteers) - Direct download
- OpenSLR 108: Spanish and Turkish (news excerpts) - Direct download
- OpenSLR 94: Portuguese (Brazilian, text readings) - AWS MLS download
"""

import argparse
import logging
import tarfile
import zipfile
from pathlib import Path
from typing import Optional, List
import requests
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatasetDownloader:
    """Handles downloading ASR datasets from OpenSLR and AWS."""
    
    # OpenSLR download mirrors
    OPENSLR_MIRRORS = [
        'https://openslr.trmal.net/resources',
        'https://openslr.elda.org/resources',
        'https://openslr.magicdatatech.com/resources',
    ]
    
    # AWS S3 for MLS (Portuguese)
    AWS_MLS_BASE = 'https://dl.fbaipublicfiles.com/mls'
    
    # OpenSLR information
    OPENSLR_DATASETS = {
        69: {
            'name': 'catalan',
            'url': 'https://www.openslr.org/69',
            'description': 'Catalan (volunteers, crowdsourced)',
            'files': {
                'male_index': 'line_index_male.tsv',
                'female_index': 'line_index_female.tsv',
                'female_audio': 'ca_es_female.zip',
                'male_audio': 'ca_es_male.zip',
            },
            'source': 'direct',
        },
        76: {
            'name': 'basque',
            'url': 'https://www.openslr.org/76',
            'description': 'Basque (volunteers, crowdsourced)',
            'files': {
                'male_index': 'line_index_male.tsv',
                'female_index': 'line_index_female.tsv',
                'female_audio': 'eu_es_female.zip',
                'male_audio': 'eu_es_male.zip',
            },
            'source': 'direct',
        },
        77: {
            'name': 'galician',
            'url': 'https://www.openslr.org/77',
            'description': 'Galician (volunteers, crowdsourced)',
            'files': {
                'male_index': 'line_index_male.tsv',
                'female_index': 'line_index_female.tsv',
                'female_audio': 'gl_es_female.zip',
                'male_audio': 'gl_es_male.zip',
            },
            'source': 'direct',
        },
        108: {
            'name': 'spanish_turkish',
            'url': 'https://www.openslr.org/108',
            'description': 'Spanish and Turkish (MediaSpeech, news excerpts)',
            'files': {
                'spanish': 'ES.tgz',
                'turkish': 'TR.tgz',
            },
            'source': 'direct',
        },
        94: {
            'name': 'portuguese_mls',
            'url': 'https://www.openslr.org/94',
            'description': 'Portuguese (Multilingual LibriSpeech, AWS-hosted)',
            'files': {
                'train': 'mls_portuguese.tar.gz',
                'train_opus': 'mls_portuguese_opus.tar.gz',  # Compressed version
            },
            'source': 'aws_s3',
            'base_url': 'https://dl.fbaipublicfiles.com/mls',
        },
    }
    
    def __init__(self, output_dir: str = './asr_datasets'):
        """Initialize the downloader.
        
        Args:
            output_dir: Base directory to store downloaded datasets
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {self.output_dir}")
    
    def _download_file(self, url: str, dest_path: Path, chunk_size: int = 8192) -> bool:
        """Download a file with progress bar.
        
        Args:
            url: URL to download from
            dest_path: Destination file path
            chunk_size: Size of chunks to download
            
        Returns:
            True if successful, False otherwise
        """
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(dest_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, 
                         desc=dest_path.name) as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            logger.info(f"✓ Downloaded: {dest_path}")
            return True
            
        except Exception as e:
            logger.error(f"✗ Failed to download {url}: {str(e)}")
            if dest_path.exists():
                dest_path.unlink()
            return False
    
    def _extract_tar(self, tar_path: Path, extract_dir: Path) -> bool:
        """Extract tar/tar.gz file.
        
        Args:
            tar_path: Path to tar file
            extract_dir: Directory to extract to
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Extracting {tar_path.name}...")
            with tarfile.open(tar_path, 'r:*') as tar:
                tar.extractall(path=extract_dir)
            logger.info(f"✓ Extracted to: {extract_dir}")
            return True
        except Exception as e:
            logger.error(f"✗ Failed to extract {tar_path}: {str(e)}")
            return False
    
    def _extract_zip(self, zip_path: Path, extract_dir: Path) -> bool:
        """Extract zip file.
        
        Args:
            zip_path: Path to zip file
            extract_dir: Directory to extract to
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Extracting {zip_path.name}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(path=extract_dir)
            logger.info(f"✓ Extracted to: {extract_dir}")
            return True
        except Exception as e:
            logger.error(f"✗ Failed to extract {zip_path}: {str(e)}")
            return False
    
    def _find_best_mirror(self, dataset_num: int, filename: str) -> Optional[str]:
        """Find working mirror for a file.
        
        Args:
            dataset_num: OpenSLR dataset number
            filename: Filename to download
            
        Returns:
            URL of working mirror or None
        """
        for mirror in self.OPENSLR_MIRRORS:
            url = f"{mirror}/{dataset_num}/{filename}"
            try:
                response = requests.head(url, timeout=5, allow_redirects=True)
                if response.status_code == 200:
                    logger.info(f"Found mirror: {mirror}")
                    return url
            except:
                continue
        
        logger.warning(f"No working mirror found for {filename}")
        return None
    
    def download_from_openslr_direct(
        self,
        dataset_num: int,
        output_name: Optional[str] = None,
    ) -> Optional[str]:
        """Download dataset directly from OpenSLR.
        
        Args:
            dataset_num: OpenSLR dataset number
            output_name: Name for the downloaded dataset
            
        Returns:
            Path to downloaded dataset or None if failed
        """
        dataset_info = self.OPENSLR_DATASETS[dataset_num]
        output_name = output_name or f"openslr_{dataset_num}_{dataset_info['name']}"
        
        output_dir = self.output_dir / output_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        files_to_download = dataset_info.get('files', {})
        downloaded_files = []
        
        for file_type, filename in files_to_download.items():
            logger.info(f"\nDownloading {file_type}: {filename}")
            
            url = self._find_best_mirror(dataset_num, filename)
            if not url:
                logger.warning(f"Skipping {filename} - no mirror available")
                continue
            
            dest_path = output_dir / filename
            if dest_path.exists():
                logger.info(f"✓ Already exists: {dest_path}")
                downloaded_files.append(dest_path)
                continue
            
            if self._download_file(url, dest_path):
                downloaded_files.append(dest_path)
                
                # Extract if it's a compressed file
                if filename.endswith(('.tar.gz', '.tgz', '.tar')):
                    extract_dir = output_dir / filename.replace('.tar.gz', '').replace('.tgz', '').replace('.tar', '')
                    self._extract_tar(dest_path, output_dir)
                elif filename.endswith('.zip'):
                    self._extract_zip(dest_path, output_dir)
        
        if downloaded_files:
            logger.info(f"✓ Dataset downloaded to: {output_dir}")
            return str(output_dir)
        else:
            logger.error(f"✗ Failed to download dataset")
            return None
    
    def download_from_aws_mls(
        self,
        dataset_num: int,
        language: str = 'portuguese',
        compressed: bool = True,
    ) -> Optional[str]:
        """Download Multilingual LibriSpeech from AWS.
        
        Args:
            dataset_num: OpenSLR dataset number (94)
            language: Language code
            compressed: Whether to download compressed opus version
            
        Returns:
            Path to downloaded dataset or None if failed
        """
        dataset_info = self.OPENSLR_DATASETS[dataset_num]
        output_name = f"openslr_{dataset_num}_{dataset_info['name']}"
        output_dir = self.output_dir / output_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Select file based on compression preference
        if compressed:
            filename = f"mls_{language}_opus.tar.gz"
        else:
            filename = f"mls_{language}.tar.gz"
        
        url = f"{self.AWS_MLS_BASE}/{filename}"
        logger.info(f"Downloading from AWS S3: {filename}")
        
        dest_path = output_dir / filename
        if dest_path.exists():
            logger.info(f"✓ Already exists: {dest_path}")
            return str(output_dir)
        
        if self._download_file(url, dest_path):
            # Extract
            self._extract_tar(dest_path, output_dir)
            logger.info(f"✓ Dataset downloaded to: {output_dir}")
            return str(output_dir)
        else:
            return None
    
    def download_openslr_69_catalan(self) -> Optional[str]:
        """Download OpenSLR 69: Catalan dataset."""
        logger.info("\n" + "="*60)
        logger.info("OpenSLR 69: Catalan (volunteers)")
        logger.info("="*60)
        return self.download_from_openslr_direct(69)
    
    def download_openslr_76_basque(self) -> Optional[str]:
        """Download OpenSLR 76: Basque dataset."""
        logger.info("\n" + "="*60)
        logger.info("OpenSLR 76: Basque (volunteers)")
        logger.info("="*60)
        return self.download_from_openslr_direct(76)
    
    def download_openslr_77_galician(self) -> Optional[str]:
        """Download OpenSLR 77: Galician dataset."""
        logger.info("\n" + "="*60)
        logger.info("OpenSLR 77: Galician (volunteers)")
        logger.info("="*60)
        return self.download_from_openslr_direct(77)
    
    def download_openslr_108_spanish_turkish(self) -> Optional[str]:
        """Download OpenSLR 108: Spanish and Turkish dataset."""
        logger.info("\n" + "="*60)
        logger.info("OpenSLR 108: Spanish and Turkish (news excerpts)")
        logger.info("="*60)
        return self.download_from_openslr_direct(108)
    
    def download_openslr_94_portuguese(self) -> Optional[str]:
        """Download OpenSLR 94: Portuguese Multilingual LibriSpeech from AWS."""
        logger.info("\n" + "="*60)
        logger.info("OpenSLR 94: Portuguese (Multilingual LibriSpeech, AWS-hosted)")
        logger.info("="*60)
        return self.download_from_aws_mls(94, language='portuguese', compressed=True)
    
    def download_all(self) -> dict:
        """Download all datasets.
        Returns:
            Dictionary with download results
        """
        results = {
            'OpenSLR 69 (Catalan)': self.download_openslr_69_catalan(),
            'OpenSLR 76 (Basque)': self.download_openslr_76_basque(),
            'OpenSLR 77 (Galician)': self.download_openslr_77_galician(),
            'OpenSLR 108 (Spanish & Turkish)': self.download_openslr_108_spanish_turkish(),
            'OpenSLR 94 (Portuguese)': self.download_openslr_94_portuguese(),
        }
        
        return results
    
    def print_summary(self, results: dict):
        """Print summary of downloads.
        
        Args:
            results: Dictionary with download results
        """
        logger.info("\n" + "="*60)
        logger.info("DOWNLOAD SUMMARY")
        logger.info("="*60)
        
        for name, path in results.items():
            status = "✓ SUCCESS" if path else "✗ FAILED"
            logger.info(f"{status}: {name}")
            if path:
                logger.info(f"  Location: {path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Download ASR datasets from OpenSLR and Mozilla Common Voice',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Download all datasets (OpenSLR)
  python download_datasets.py --all
  
  # Download specific OpenSLR dataset
  python download_datasets.py --dataset 69
  
  # Download to custom directory
  python download_datasets.py --all --output-dir /custom/path
  
Datasets:
  69: Catalan (crowdsourced volunteers)
  76: Basque (crowdsourced volunteers)
  77: Galician (crowdsourced volunteers)
  108: Spanish & Turkish (MediaSpeech, news excerpts)
  94: Portuguese (Multilingual LibriSpeech, AWS-hosted)
        '''
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Download all datasets'
    )
    parser.add_argument(
        '--dataset',
        type=int,
        choices=[69, 76, 77, 108, 94],
        help='Download specific OpenSLR dataset by number'
    )
    parser.add_argument(
        '--output-dir',
        default='./asr_datasets',
        help='Output directory for datasets (default: ./asr_datasets)'
    )
    parser.add_argument(
        '--no-extract',
        action='store_true',
        help='Do not extract tar files (keep as .tar.gz)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.all and not args.dataset:
        parser.print_help()
        return
    
    # Initialize downloader
    downloader = DatasetDownloader(output_dir=args.output_dir)

    # Download datasets
    if args.all:
        results = downloader.download_all()
    else:
        dataset_num = args.dataset
        dataset_info = downloader.OPENSLR_DATASETS[dataset_num]
        
        download_method = getattr(
            downloader,
            f"download_openslr_{dataset_num}_{dataset_info['name']}"
        )
        result = download_method()
        results = {dataset_info['description']: result}
    
    # Print summary
    downloader.print_summary(results)


if __name__ == '__main__':
    main()
