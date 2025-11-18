import os
import csv
from pathlib import Path

import pandas as pd
from affectembed.datasets.parse_filename import parse_ravdess_filename, parse_caves_filename
from affectembed.utils import make_speaker_id_contiguous


def create_manifest(dataset_path, ext, filename_parser, output_csv='ravdess.csv'):
    """
    Create a CSV manifest for the RAVDESS dataset.
    
    Args:
        dataset_path (str): Path to the RAVDESS dataset directory
        output_csv (str): Output CSV filename
    """
    
    # Convert to Path object for easier handling
    dataset_path = Path(dataset_path)
    
    # List to store manifest data
    manifest_data = []
    files = []
    for p in dataset_path.rglob("*"):
        if p.suffix.lower() == f".{ext}":
            files.append(p)

    for file in files:
        file_path = file.absolute()        
        
        # Parse the filename to extract emotion and speaker info
        emotion_label, speaker_id = filename_parser(file)
        
        # Create manifest entry
        manifest_entry = {
            'filename': str(file_path),
            'label': emotion_label,
            'speaker_id': speaker_id,
            'uid': file_path.stem  # filename without extension
        }
        manifest_data.append(manifest_entry)
    
    
    manifest_path = dataset_path / output_csv

    with open(manifest_path, 'w') as csvfile:
        fieldnames = ['filename', 'label', 'speaker_id', 'uid']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        # Write header
        writer.writeheader()
        
        # Write data rows
        for entry in manifest_data:
            writer.writerow(entry)
    
    print(f"Successfully created manifest with {len(manifest_data)} entries.")
    print(f"Output saved to: {output_csv}")
    return manifest_path


    
def merge_manifests(manifest_paths, output_dir):
    # only thing we need to change is the speaker id, make it unique
    dfs = []
    names = []
    last_speaker_id = 0
    for path in manifest_paths:
        path = Path(path)
        df = pd.read_csv(path)
        df = make_speaker_id_contiguous(df)
        df_speaker_ids = sorted(df["speaker_id"].unique().tolist())
        df["speaker_id"] = df["speaker_id"].apply(lambda x: x + last_speaker_id)
        last_speaker_id += len(df_speaker_ids)
        dfs.append(df)
        names.append(path.stem)
        print(f"{path.stem}: {len(df_speaker_ids)}")

    merged = pd.concat(dfs, ignore_index=True)
    merged = merged[["filename", "speaker_id", "label", "uid"]]
    filename = ".".join(names)
    output = Path(output_dir) / f"{filename}.csv"
    merged.to_csv(output, index=False)
