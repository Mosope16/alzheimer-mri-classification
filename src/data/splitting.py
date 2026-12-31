import os
import json
import random
from collections import defaultdict
from sklearn.model_selection import train_test_split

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
    classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])

    for cls in classes:
        cls_dir = os.path.join(DATA_DIR, cls)
        for filename in os.listdir(cls_dir):
            if filename.endswith(".jpg"):
                subject_id = get_subject_id(filename)
                subject_to_class[subject_id] = cls

    subjects = list(subject_to_class.keys())
    labels = [subject_to_class[s] for s in subjects]

    # Stratified split: 70% train, 15% val, 15% test
    # shortcut: Moderate Dementia has only 2 subjects, so unstratified 3-way split leaves 0 in test;
    # upgrade to stratified split once the class is merged into Mild Dementia (3-class) or more subjects are added.
    train_subjects, temp_subjects = train_test_split(
        subjects, test_size=0.3, random_state=SEED
    )

    val_subjects, test_subjects = train_test_split(
        temp_subjects, test_size=0.5, random_state=SEED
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
        missing = [c for c in classes if counts[c] == 0]
        if missing:
            print(f"WARNING: {split_name} split has 0 subjects for class(es): {', '.join(missing)}")

    print(f"Splits created: Train={len(train_subjects)}, Val={len(val_subjects)}, Test={len(test_subjects)}")
    print(f"Total unique subjects: {len(subjects)}")

if __name__ == "__main__":
    random.seed(SEED)
    create_splits()
