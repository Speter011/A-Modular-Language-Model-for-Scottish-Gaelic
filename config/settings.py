from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Select active tagset: "fine", "coarse", "universal"
TAGSET = "fine"


# ==========================================
# TAGSET-SPECIFIC PATHS
# ==========================================

CONFIGS = {
    "fine": {
        "raw_dir": PROJECT_ROOT / "data/raw/fine",
        "processed_dir": PROJECT_ROOT / "data/processed/fine",
        "training_dir": PROJECT_ROOT / "training/fine",
        "results_dir": PROJECT_ROOT / "results/fine",
        "map_file": None,
        "spacy_config": PROJECT_ROOT / "config/config_fine.cfg",
    },

    "coarse": {
        "raw_dir": PROJECT_ROOT / "data/raw/coarse",
        "processed_dir": PROJECT_ROOT / "data/processed/coarse",
        "training_dir": PROJECT_ROOT / "training/coarse",
        "results_dir": PROJECT_ROOT / "results/coarse",
        "map_file": PROJECT_ROOT / "data/raw/gd-parole.map",
        "spacy_config": PROJECT_ROOT / "config/config_coarse.cfg",
    },

    "universal": {
        "raw_dir": PROJECT_ROOT / "data/raw/universal",
        "processed_dir": PROJECT_ROOT / "data/processed/universal",
        "training_dir": PROJECT_ROOT / "training/universal",
        "results_dir": PROJECT_ROOT / "results/universal",
        "map_file": PROJECT_ROOT / "data/raw/gd-universal.map",
        "spacy_config": PROJECT_ROOT / "config/config_universal.cfg",
    },
}


# ==========================================
# ACTIVE SETTINGS
# ==========================================

if TAGSET not in CONFIGS:
    raise ValueError(f"Unknown tagset: {TAGSET}")

SETTINGS = CONFIGS[TAGSET]
