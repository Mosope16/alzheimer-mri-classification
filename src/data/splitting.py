import os
import json
import random
from collections import defaultdict
from sklearn.model_selection import train_test_split
from src.data.loader import CLASS_MERGE, CLASS_NAMES

# Configuration
DATA_DIR = "data/Data"
SPLITS_DIR = "data/splits"
SEED = 42

def get_subject_id(filename):
    # Filename example: OAS1_0028_MR1_mpr-1_100.jpg
    # Subject ID seems to be the first two parts: OAS1_0028
    parts = filename.split('_')
    return f"{parts[0]}_{parts[1]}"

def create_splits():
    if not os.path.exists(SPLITS_DIR):
        os.makedirs(SPLITS_DIR)

    subject_to_class = {}
    folders = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])

    for folder in folders:
        cls = CLASS_MERGE.get(folder, folder)
        cls_dir = os.path.join(DATA_DIR, folder)
        for filename in os.listdir(cls_dir):
            if filename.endswith(".jpg"):
                subject_id = get_subject_id(filename)
                subject_to_class[subject_id] = cls

    subjects = sorted(subject_to_class.keys())
    labels = [subject_to_class[s] for s in subjects]

    # Stratified split: 70% train, 15% val, 15% test (3 merged classes)
    train_subjects, temp_subjects, _, temp_labels = train_test_split(
        subjects, labels, test_size=0.3, random_state=SEED, stratify=labels
    )

    val_subjects, test_subjects = train_test_split(
        temp_subjects, test_size=0.5, random_state=SEED, stratify=temp_labels
    )

    splits = {
        "train": train_subjects,
        "val": val_subjects,
        "test": test_subjects
    }

    for split_name, subjs in splits.items():
        with open(os.path.join(SPLITS_DIR, f"{split_name}.json"), "w") as f:
            json.dump(subjs, f, indent=4)
        counts = defaultdict(int)
        for s in subjs:
            counts[subject_to_class[s]] += 1
        print(f"  {split_name}: { {c: counts[c] for c in CLASS_NAMES} }")
        missing = [c for c in CLASS_NAMES if counts[c] == 0]
        if missing:
            print(f"WARNING: {split_name} split has 0 subjects for class(es): {', '.join(missing)}")

    print(f"Splits created: Train={len(train_subjects)}, Val={len(val_subjects)}, Test={len(test_subjects)}")
    print(f"Total unique subjects: {len(subjects)}")

if __name__ == "__main__":
    random.seed(SEED)
    create_splits()
