import os
import re
import spacy
from spacy.tokens import Doc, DocBin
from spacy.vocab import Vocab
from pathlib import Path
import random

# paths
#input_dir = Path("../data/raw")
#output_file = Path("../data/raw/merged.txt")

input_dir = Path("../data/raw_small_tagset")
output_file = Path("../data/merged.txt")

# find all txt files in the input directory
txt_files = sorted(input_dir.glob("*.txt"))

if not txt_files:
    raise FileNotFoundError(
        f"No TXT files found in {input_dir.resolve()}"
    )

# Create the output directory if necessary
output_file.parent.mkdir(parents=True, exist_ok=True)

files_merged = 0
lines_merged = 0

# Merge all files into one
with output_file.open("w", encoding="utf-8", newline="\n") as outfile:
    for file_path in txt_files:
        # Avoid including the output file in the input
        if file_path.resolve() == output_file.resolve():
            continue

        with file_path.open("r", encoding="utf-8-sig") as infile:
            content = infile.read()

        if not content.strip():
            print(f"Skipping empty file: {file_path.name}")
            continue

        # Remove excess whitespace at the file boundaries only
        content = content.strip()

        # Write the content, followed by a newline
        outfile.write(content + "\n")

        files_merged += 1
        lines_merged += len(content.splitlines())

        print(f"Merged: {file_path.name}")

print("\nMerge complete!")
print(f"Files merged: {files_merged}")
print(f"Lines merged: {lines_merged}")
print(f"Output: {output_file.resolve()}")