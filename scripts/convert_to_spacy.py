import os
import re
import spacy
from spacy.tokens import Doc, DocBin
from spacy.vocab import Vocab
from pathlib import Path
import random
from collections import defaultdict
from itertools import product


# Paths
#merged_file = Path("../data/raw/merged.txt") #changed from "../data/raw"
#raw_dir = Path("../data/raw")
raw_dir = Path("../data/raw_small_tagset")

map_file = Path("../data/raw/gd-parole.map")
print(map_file)
#out_dir = Path("../data/processed") #changed from "../data/processed"
out_dir = Path("../data/processed_small_tagset") #changed from "../data/processed"
out_dir.mkdir(parents = True, exist_ok = True)

# configuration
SEED = 10
TRAIN_RATIO = 0.80
DEV_RATIO = 0.10
TEST_RATIO = 0.10


assert abs(TRAIN_RATIO + DEV_RATIO + TEST_RATIO - 1.0) < 1e-9

# Map ARCOSG filename prefixes to genres.
GENRE_PREFIXES = {
    "c": "conversation",
    "p": "interview",
    "s": "sports",
    "n": "narrative",
    "ns": "news",
    "f": "fiction",
    "fp": "formal",
    "pw": "popular"
}

def get_genre(file_path):
    stem = Path(file_path).stem.lower()
    match = re.fullmatch(r"([a-z]+)\d+", stem)

    if not match:
        raise ValueError(f"Unrecognised filename: {file_path}")

    prefix = match.group(1)

    if prefix not in GENRE_PREFIXES:
        raise ValueError(f"Unknown genre prefix: {prefix}")

    return GENRE_PREFIXES[prefix]

# Load PoS map (these tags are different from the UD formatting)
pos_map = {}
with map_file.open("r", encoding="utf-8") as f:
    for line in f:
        parts = line.split()
        if len(parts) != 2:
            continue

        key, value = parts

        if value == ".":
            value = "PUNCT"
        elif value == "PRT":
            value = "PART"

        pos_map[key] = value

# use a new blank model for Gaelic
nlp = spacy.blank("gd")
vocab = nlp.vocab


def parse_arcosg_file(path):
    """Parse the file given. 
    Convert it to doc(vocab, words, spaces, tags, pos, sent_starts) format.

    Args:
        path(str): File path to raw, but annotated data.

    Returns:
        Doc: doc formatted data to be used for training and testing in spaCy models.
    """
    
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    
    ### Fine grained PoS training ###
    # remove undescores, capitalize all pos tags
    #words = [re.sub("_", " ", w) for w in re.findall(r"([^ \n]+?)/", text)]
    #tags = [t.upper() for t in re.findall(r"/([^ \n]*)", text)]

    # if a tag is not in the tagset replace with the default "X" for standardization
    #pos = [pos_map.get(t, "X") for t in tags]

    ### Coarse PoS training ###
    pairs = re.findall(r"([^/\s]+)/([^/\s]+)", text)

    words = []
    fine_tags = []

    # 1.a create word and tag pairs and remove underscore
    for w, t in pairs:
        w = w.replace("_", " ")
        t = t.upper()

        # drop speaker tokens
        if t == "XSC":
            continue
        if t == 'X':
            continue
        if re.match(r"^\[\d+\]$", w):
            continue
        
        #add the cleaned pairs to the sets
        words.append(w)
        fine_tags.append(t)


    # add coarse pos tags as well from the map file.
    #tags = [pos_map.get(t, "X") for t in fine_tags] # this is broken when using the coarse set as most are replaced with just X
    tags = fine_tags


    # 1.b throw error if the number of words and tags don't match
    if len(words) != len(fine_tags):
        raise ValueError(f"Number of Words ({len(words)}) != number of tags ({len(fine_tags)}) in {path.name}")
    # throw errror for empty words and tags
    if any(t == '' for t in fine_tags):
        raise ValueError(f"Empty tag detected in {path.name}")
    if any(w == '' for w in words):
        raise ValueError(f"Empty word detected in {path.name}")

    
    # 2. spaces after token (Fq and Fz are opening and closing quotation marks)
    spaces = []
    for i, word in enumerate(words):
        space = True
        if word.endswith("-"):
            space = False
        elif i != len(words)-1 and words[i+1] in [".", ",", ":", ";", "?", "!", "-", "_", ")", "—"]:
            space = False            
        elif fine_tags[i] == "FQ":   #replaced from tags[i]
            space = False
        elif i != len(words)-1 and tags[i+1] == "Fz":
            space = False
        elif word == "(":
            space = False
        spaces.append(space)


    # 3. sentence starts
    sent_starts =[]
    for i in range(len(words)):
        if i == 0:
            sent_starts.append(True)
        elif fine_tags[i - 1] == "XSC":  # just to make sure
            sent_starts.append(True)
        elif words[i - 1] in [".", "?", "!"]:
            sent_starts.append(True)
        else:
            sent_starts.append(False)
    
    # sent_starts = [True]
    # for i in range(1, len(words)):
    #     if fine_tags[i-1] == "XSC" or words[i-1] in [".", "?", "!"]: #replaced from tags[i-1]
    #         sent_starts.append(True)
    #     else:
    #         sent_starts.append(False)

    # Remove speaker designations (Xsc tag refers to a speaker in transcripts such as [1] indicating the first speaker)
    # for i in range(len(words)-1, -1, -1):
    #     if fine_tags[i] == "XSC": #replaced from tags[i]
    #         words.pop(i)
    #         fine_tags.pop(i) #added for coarse tag experiment
    #         tags.pop(i)
    #         #pos.pop(i)
    #         spaces.pop(i)
    #         sent_starts.pop(i)

    # 4. Create Doc
    doc = Doc(vocab = vocab,
              words = words, 
              spaces = spaces,
              tags = tags,
              #pos = tags,
              sent_starts = sent_starts)
    
    ## DeBugging:
    #from collections import Counter
    #print(Counter(tags).most_common(20))
    #print("Num unique tags:", len(set(tags)))

    return doc

def parse_utterance(line):
    """Convert one annotated line into a spaCy Doc."""

    pairs = re.findall(r"([^/\s]+)/([^/\s]+)", line)

    words = []
    fine_tags = []

    for word, tag in pairs:
        tag = tag.upper()

        # Remove speaker markers and unwanted X tokens
        if tag in {"XSC", "X"}:
            continue

        if re.fullmatch(r"\[\d+\]", word):
            continue

        word = word.replace("_", " ")

        words.append(word)
        fine_tags.append(tag)

    if not words:
        return None

    # Fine-grained POS tags
    # For coarse tags, replace this with:
    # tags = [pos_map.get(t, "X") for t in fine_tags] doesn't work because of tags becoming mostly X with coarse tags
    tags = fine_tags

    spaces = []

    for i, word in enumerate(words):
        space = True

        if word.endswith("-"):
            space = False

        elif i < len(words) - 1 and words[i + 1] in [
            ".", ",", ":", ";", "?", "!", "-", "_", ")", "—"
        ]:
            space = False

        elif fine_tags[i] == "FQ":
            space = False

        elif i < len(words) - 1 and fine_tags[i + 1] == "FZ":
            space = False

        elif word == "(":
            space = False

        spaces.append(space)

    # Each original line is one Doc.
    sent_starts = [True] + [False] * (len(words) - 1)

    return Doc(
        vocab=vocab,
        words=words,
        spaces=spaces,
        tags=tags,
        sent_starts=sent_starts
    )

# main processing
docs = []
docs_by_file = {}
genre_by_file = {}

for file_path in sorted(raw_dir.rglob("*.txt")):

    source_id = str(file_path.relative_to(raw_dir))
    genre = get_genre(file_path)

    source_docs = []

    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue
            
            doc = parse_utterance(line)

            if doc is None:
                continue

            # Attach genre to the individual Doc
            doc.user_data["genre"] = genre
            
            source_docs.append(doc)

    if source_docs:
        docs_by_file[source_id] = source_docs
        genre_by_file[source_id] = genre

print(f"Loaded {len(docs_by_file)} files.")

for genre in sorted(set(genre_by_file.values())):
    count = sum(g == genre for g in genre_by_file.values())
    print(f"{genre}: {count} files")



## SPLITTING ALGORITHM
# Shuffle files and split them
# Each source gets its own reproducible random order.
# Complete lines are kept together.
rng = random.Random(SEED)

files_by_genre = defaultdict(list)

for source_id, genre in genre_by_file.items():
    files_by_genre[genre].append(source_id)

train_files = []
dev_files = []
test_files = []

# Target proportions
target_ratios = {
    "train": TRAIN_RATIO,
    "dev": DEV_RATIO,
    "test": TEST_RATIO
}

split_names = ["train", "dev", "test"]

# Split independently within each genre
for genre, source_ids in sorted(files_by_genre.items()):

    source_ids = source_ids.copy()
    rng.shuffle(source_ids)

    n = len(source_ids)

    # just checking
    if n < 3:
        raise ValueError(
            f"Genre '{genre}' has fewer than 3 files."
        )

    # Calculate token count for each file
    file_tokens = {
        source_id: sum(
            len(doc) for doc in docs_by_file[source_id]
        )
        for source_id in source_ids
    }

    total_tokens = sum(file_tokens.values())

    # Target token counts for each split
    targets = {
        split: total_tokens * ratio
        for split, ratio in target_ratios.items()
    }

    best_assignment = None
    best_score = float("inf")

    # Try every possible allocation of files to the three splits
    for assignment in product(range(3), repeat=n):

        # Ensure all three splits contain at least one file
        if len(set(assignment)) != 3:
            continue

        split_tokens = [0, 0, 0]

        for i, split_index in enumerate(assignment):
            split_tokens[split_index] += file_tokens[source_ids[i]]

        # Calculate how far the allocation is from the target ratios
        score = sum(
            ((split_tokens[i] - targets[split_names[i]])
             / total_tokens) ** 2
            for i in range(3)
        )

        if score < best_score:
            best_score = score
            best_assignment = assignment

    # Apply the best allocation
    genre_splits = {
        "train": [],
        "dev": [],
        "test": []
    }

    for i, split_index in enumerate(best_assignment):
        split = split_names[split_index]
        genre_splits[split].append(source_ids[i])

    train_files.extend(genre_splits["train"])
    dev_files.extend(genre_splits["dev"])
    test_files.extend(genre_splits["test"])

    # Print genre-specific results
    print(f"\n{genre.upper()}")

    for split in split_names:
        files = genre_splits[split]

        tokens = sum(file_tokens[f] for f in files)
        percentage = tokens / total_tokens * 100

        print(
            f"{split.capitalize():5}: "
            f"{len(files)} files, "
            f"{tokens} tokens ({percentage:.1f}%)"
        )


# Collect documents from the assigned files
train_docs_by_file = {
    source_id: docs_by_file[source_id]
    for source_id in train_files
}

dev_docs = [
    doc
    for source_id in dev_files
    for doc in docs_by_file[source_id]
]

test_docs = [
    doc
    for source_id in test_files
    for doc in docs_by_file[source_id]
]

print("\nTOTAL SPLIT")

for split, files in [
    ("Train", train_files),
    ("Dev", dev_files),
    ("Test", test_files)
]:
    tokens = sum(
        sum(len(doc) for doc in docs_by_file[f])
        for f in files
    )

    print(
        f"{split}: {len(files)} files, "
        f"{tokens} tokens"
    )





# CREATE SMALLER TRAINING SETS
# Each subset is taken from the original training set
# Smaller subsets are contained within larger subsets

# Group training documents by genre
train_docs_by_genre = defaultdict(list)

for source_id in train_files:
    genre = genre_by_file[source_id]

    train_docs_by_genre[genre].extend(
        docs_by_file[source_id]
    )

# Shuffle documents within each genre
rng_train = random.Random(SEED)

for genre in sorted(train_docs_by_genre):
    rng_train.shuffle(train_docs_by_genre[genre])

# Display the number of tokens available per genre
print("Training tokens per genre:")

for genre, docs in sorted(train_docs_by_genre.items()):
    tokens = sum(len(doc) for doc in docs)
    print(f"{genre}: {tokens}")

# Training set proportions
# TRAINING SIZES: 1% through 100%
TRAIN_SIZES = range(1, 101)

# Store the resulting training sets
training_sets = {}
training_sets_by_genre = {}

for percentage in TRAIN_SIZES:

    size = percentage / 100

    selected_docs = []
    selected_docs_by_genre = defaultdict(list)

    for genre, docs in sorted(train_docs_by_genre.items()):

        total_tokens = sum(len(doc) for doc in docs)
        target_tokens = total_tokens * size

        genre_docs = []
        selected_tokens = 0

        # Select documents until the target token count is reached
        for doc in docs:

            genre_docs.append(doc)
            selected_tokens += len(doc)

            if selected_tokens >= target_tokens:
                break

        # Store docs by genre
        selected_docs.extend(genre_docs)
        selected_docs_by_genre[genre].extend(genre_docs)

    # Shuffle the combined training documents
    rng_combined = random.Random(SEED)
    rng_combined.shuffle(selected_docs)

    # Store training sets using integer percentage keys
    training_sets[percentage] = selected_docs
    training_sets_by_genre[percentage] = selected_docs_by_genre

    total_tokens = sum(len(doc) for doc in selected_docs)

    print(
        f"{percentage}%: "
        f"{len(selected_docs)} documents, "
        f"{total_tokens:,} tokens"
    )

# Save all training sets
for percentage, docs in training_sets.items():

    doc_bin = DocBin(store_user_data=True)

    for doc in docs:
        doc_bin.add(doc)

    output_path = out_dir / f"train_{percentage}.spacy"

    doc_bin.to_disk(output_path)

    print(f"Saved: {output_path}")

# Dev and test set only need to be saved once.
# Save development set
dev_bin = DocBin(store_user_data=True)

for doc in dev_docs:
    dev_bin.add(doc)

dev_bin.to_disk(out_dir / "dev.spacy")


# Save test set
test_bin = DocBin(store_user_data=True)

for doc in test_docs:
    test_bin.add(doc)

test_bin.to_disk(out_dir / "test.spacy")

print("Development and test sets saved.")

# Quick check: What is the genre distribution in the smaller training sets?
print("\nWhat is the genre distribution in the smaller training sets?\n")
for size, genre_docs in training_sets_by_genre.items():

    print(f"\n{size * 100:.0f}% training set:")

    for genre, docs in sorted(genre_docs.items()):

        tokens = sum(len(doc) for doc in docs)

        print(f"{genre}: {tokens} tokens")


## Saving Logs

import json
from pathlib import Path

# Output location
logs_dir = Path("../logs")
logs_dir.mkdir(parents=True, exist_ok=True)

# Record the file-level train/dev/test allocation

file_manifest = {}

for split_name, file_list in [
    ("train", train_files),
    ("dev", dev_files),
    ("test", test_files)
]:
    for source_id in file_list:
        docs = docs_by_file[source_id]

        file_manifest[source_id] = {
            "genre": genre_by_file[source_id],
            "split": split_name,
            "documents": len(docs),
            "tokens": sum(len(doc) for doc in docs)
        }


# Record the overall split statistics
split_statistics = {}

for split_name in ["train", "dev", "test"]:

    files = [
        source_id
        for source_id, info in file_manifest.items()
        if info["split"] == split_name
    ]

    split_statistics[split_name] = {
        "files": len(files),
        "documents": sum(
            file_manifest[f]["documents"] for f in files
        ),
        "tokens": sum(
            file_manifest[f]["tokens"] for f in files
        )
    }


# Record the genre distribution in each split
genre_statistics = {}

for split_name in ["train", "dev", "test"]:

    genre_statistics[split_name] = {}

    for genre in sorted(set(genre_by_file.values())):

        files = [
            f for f in file_manifest
            if file_manifest[f]["genre"] == genre
            and file_manifest[f]["split"] == split_name
        ]

        tokens = sum(
            file_manifest[f]["tokens"] for f in files
        )

        documents = sum(
            file_manifest[f]["documents"] for f in files
        )

        genre_statistics[split_name][genre] = {
            "files": len(files),
            "documents": documents,
            "tokens": tokens
        }


# Record all smaller training sets
training_size_statistics = {}

for percentage, genre_docs in training_sets_by_genre.items():

    size_key = f"{percentage}%"

    genre_results = {}

    for genre, docs in sorted(genre_docs.items()):

        genre_results[genre] = {
            "documents": len(docs),
            "tokens": sum(len(doc) for doc in docs)
        }

    total_tokens = sum(
        len(doc) for doc in training_sets[percentage]
    )

    # Actual percentage of the original training tokens
    original_train_tokens = sum(
        genre_token_count
        for genre_token_count in (
            sum(len(doc) for doc in docs)
            for docs in train_docs_by_genre.values()
        )
    )

    actual_percentage = (
        total_tokens / original_train_tokens * 100
    )

    training_size_statistics[size_key] = {
        "requested_percentage": percentage,
        "actual_percentage": round(actual_percentage, 2),
        "total_documents": len(training_sets[percentage]),
        "total_tokens": total_tokens,
        "genres": genre_results
    }

# Combine everything into one manifest
manifest = {
    "random_seed": SEED,

    "target_split_ratios": {
        "train": TRAIN_RATIO,
        "dev": DEV_RATIO,
        "test": TEST_RATIO
    },

    "file_splitting_method": (
        "Whole-file allocation, optimised for token "
        "proportions independently within each genre"
    ),

    "training_subset_method": (
        "Nested document subsets selected within each genre "
        "using token targets, with fixed random seed"
    ),

    "file_assignments": file_manifest,

    "split_statistics": split_statistics,

    "genre_statistics": genre_statistics,

    "training_sizes": training_size_statistics
}


# Save as JSON
manifest_path = logs_dir / "split_manifest_coarse.json" # changed for coarse

with manifest_path.open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=4, ensure_ascii=False)

print(f"\nManifest saved to: {manifest_path}")

# Make a markdown version as well
md_path = logs_dir / "split_report_coarse.md" # changed for coarse

with md_path.open("w", encoding="utf-8") as f:

    f.write("# ARCOSG Data Split Report\n\n")

    f.write(f"Random seed: {SEED}\n\n")

    f.write("## Train / Development / Test\n\n")
    f.write("| Split | Files | Documents | Tokens |\n")
    f.write("|---|---:|---:|---:|\n")

    for split, stats in split_statistics.items():
        f.write(
            f"| {split.capitalize()} "
            f"| {stats['files']} "
            f"| {stats['documents']} "
            f"| {stats['tokens']} |\n"
        )

    f.write("\n## Genre Distribution\n\n")
    # Genre distribution section
    f.write("## Genre distribution\n\n")

    f.write(
        "| Genre | Train files | Train tokens | Train % "
        "| Dev files | Dev tokens | Dev % "
        "| Test files | Test tokens | Test % |\n"
    )
    f.write(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )

    for genre in sorted(genre_statistics["train"]):
        train = genre_statistics["train"][genre]
        dev = genre_statistics["dev"][genre]
        test = genre_statistics["test"][genre]

        genre_total = train["tokens"] + dev["tokens"] + test["tokens"]
        train_pct = train["tokens"] / genre_total * 100
        dev_pct = dev["tokens"] / genre_total * 100
        test_pct = test["tokens"] / genre_total * 100

        f.write(
            f"| {genre.capitalize()} "
            f"| {train['files']} | {train['tokens']:,} | {train_pct:.1f}% "
            f"| {dev['files']} | {dev['tokens']:,} | {dev_pct:.1f}% "
            f"| {test['files']} | {test['tokens']:,} | {test_pct:.1f}% |\n"
        )

    f.write("\n")
    

    for split, genres in genre_statistics.items():

        f.write(f"### {split.capitalize()}\n\n")
        f.write("| Genre | Files | Documents | Tokens |\n")
        f.write("|---|---:|---:|---:|\n")

        for genre, stats in genres.items():
            f.write(
                f"| {genre} "
                f"| {stats['files']} "
                f"| {stats['documents']} "
                f"| {stats['tokens']} |\n"
            )

        f.write("\n")

    f.write("## Training Set Sizes\n\n")

    for size, stats in training_size_statistics.items():

        f.write(
            f"### {size} "
            f"({stats['total_tokens']:,} tokens; "
            f"actual {stats['actual_percentage']:.2f}%)\n\n"
        )

        f.write("| Genre | Documents | Tokens |\n")
        f.write("|---|---:|---:|\n")

        for genre, values in stats["genres"].items():
            f.write(
                f"| {genre} "
                f"| {values['documents']} "
                f"| {values['tokens']:,} |\n"
            )

        f.write("\n")

print(f"Markdown report saved to: {md_path}")