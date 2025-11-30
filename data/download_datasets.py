"""
Download Screen2Words dataset and Rico screenshots.

This script downloads:
1. Screen2Words dataset (summaries) from GitHub
2. Rico UI screenshots from interactionmining.org
"""

import os
import requests
import zipfile
import tarfile
from pathlib import Path
from tqdm import tqdm
import json


def download_file(url, destination, desc="Downloading"):
    """Download a file with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    
    with open(destination, 'wb') as f, tqdm(
        desc=desc,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for data in response.iter_content(chunk_size=1024):
            size = f.write(data)
            pbar.update(size)


def download_screen2words(data_dir):
    """Download Screen2Words dataset from GitHub."""
    print("[*] Downloading Screen2Words dataset...")
    
    # Use raw GitHub URLs
    base_url = "https://raw.githubusercontent.com/google-research-datasets/screen2words/main"
    
    # Download summary files
    files = [
        "screen_summaries.csv",
        "split/train.csv",
        "split/dev.csv", 
        "split/test.csv"
    ]
    
    for file in files:
        url = f"{base_url}/{file}"
        dest = os.path.join(data_dir, "screen2words", file)
        
        if os.path.exists(dest):
            # Check if file is valid (not HTML error page)
            with open(dest, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read(100)
                if '<!DOCTYPE' in content or '<html' in content:
                    print(f"⚠️  {file} is corrupted (HTML), re-downloading...")
                    os.remove(dest)
                else:
                    print(f"✓ {file} already exists and is valid, skipping...")
                    continue
            
        try:
            download_file(url, dest, desc=f"Downloading {file}")
            print(f"✓ Downloaded {file}")
        except Exception as e:
            print(f"✗ Failed to download {file}: {e}")
    
    print("[OK] Screen2Words dataset downloaded!")


def download_rico_screenshots(data_dir):
    """Download Rico UI screenshots."""
    print("\n[*] Downloading Rico screenshots...")
    print("[!] Note: Rico dataset is large (~10GB). This may take a while...")
    
    # Rico screenshots URL
    url = "http://storage.googleapis.com/crowdstf-rico-uiuc-4540/rico_dataset_v0.1/unique_uis.tar.gz"
    dest = os.path.join(data_dir, "rico", "unique_uis.tar.gz")
    
    if os.path.exists(dest):
        print("✓ Rico screenshots archive already exists, skipping download...")
    else:
        try:
            download_file(url, dest, desc="Downloading Rico screenshots")
            print("✓ Downloaded Rico screenshots!")
        except Exception as e:
            print(f"✗ Failed to download Rico screenshots: {e}")
            print("You can manually download from: https://interactionmining.org/rico")
            return
    
    # Extract screenshots
    extract_dir = os.path.join(data_dir, "rico", "screenshots")
    if os.path.exists(extract_dir) and len(os.listdir(extract_dir)) > 0:
        print("✓ Screenshots already extracted, skipping...")
    else:
        print("📦 Extracting screenshots...")
        try:
            with tarfile.open(dest, 'r:gz') as tar:
                tar.extractall(path=os.path.join(data_dir, "rico"))
            print("✓ Screenshots extracted!")
        except Exception as e:
            print(f"✗ Failed to extract: {e}")


def verify_dataset(data_dir):
    """Verify downloaded datasets."""
    print("\n🔍 Verifying datasets...")
    
    # Check Screen2Words files
    screen2words_files = [
        "screen2words/screen_summaries.csv",
        "screen2words/split/train.csv",
        "screen2words/split/dev.csv",
        "screen2words/split/test.csv"
    ]
    
    for file in screen2words_files:
        path = os.path.join(data_dir, file)
        if os.path.exists(path):
            size = os.path.getsize(path) / (1024 * 1024)  # MB
            print(f"✓ {file}: {size:.2f} MB")
        else:
            print(f"✗ {file}: NOT FOUND")
    
    # Check Rico screenshots
    rico_dir = os.path.join(data_dir, "rico", "combined")
    if os.path.exists(rico_dir):
        num_screenshots = len([f for f in os.listdir(rico_dir) if f.endswith('.jpg')])
        print(f"✓ Rico screenshots: {num_screenshots} images")
    else:
        print("✗ Rico screenshots: NOT FOUND")
    
    print("\n✅ Dataset verification complete!")


def main():
    """Main download function."""
    # Get project root directory
    project_root = Path(__file__).parent.parent
    data_dir = os.path.join(project_root, "datasets")
    
    print("=" * 60)
    print("Screen2Words & Rico Dataset Downloader")
    print("=" * 60)
    
    # Create data directory
    os.makedirs(data_dir, exist_ok=True)
    
    # Download datasets
    download_screen2words(data_dir)
    download_rico_screenshots(data_dir)
    
    # Verify
    verify_dataset(data_dir)
    
    print("\n" + "=" * 60)
    print("✅ All downloads complete!")
    print("=" * 60)
    print(f"\nDatasets saved to: {data_dir}")
    print("\nNext steps:")
    print("1. Run preprocessing: python data/preprocess.py")
    print("2. Train models: python training/train.py")


if __name__ == "__main__":
    main()
