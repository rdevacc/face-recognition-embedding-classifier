import random
import shutil
from pathlib import Path


# =========================
# CONFIG
# =========================

SOURCE_DATASET = "dataset/faces"

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

TRAIN_RATIO = 0.8

RANDOM_SEED = 42


# =========================
# CREATE FOLDER
# =========================

def create_folder(path):

    Path(path).mkdir(
        parents=True,
        exist_ok=True
    )


# =========================
# COPY FILE
# =========================

def copy_file(src, dst):

    shutil.copy2(src, dst)


# =========================
# SPLIT DATASET
# =========================

def split_dataset():

    random.seed(RANDOM_SEED)

    source_path = Path(SOURCE_DATASET)

    if not source_path.exists():

        print("[ERROR] Dataset tidak ditemukan")

        return

    person_folders = [

        folder for folder in source_path.iterdir()

        if folder.is_dir()
    ]

    print("\n===== SPLIT DATASET =====")
    print(f"Total Person : {len(person_folders)}")
    print("=========================\n")

    total_train = 0
    total_val = 0

    for person_folder in person_folders:

        person_name = person_folder.name

        image_files = list(
            person_folder.glob("*.jpg")
        )

        if len(image_files) == 0:
            continue

        random.shuffle(image_files)

        split_index = int(
            len(image_files) * TRAIN_RATIO
        )

        train_images = image_files[:split_index]
        val_images = image_files[split_index:]

        # =========================
        # CREATE TARGET FOLDER
        # =========================

        train_person_dir = Path(
            TRAIN_DIR
        ) / person_name

        val_person_dir = Path(
            VAL_DIR
        ) / person_name

        create_folder(train_person_dir)
        create_folder(val_person_dir)

        # =========================
        # COPY TRAIN
        # =========================

        for image_path in train_images:

            destination = (
                train_person_dir /
                image_path.name
            )

            copy_file(
                image_path,
                destination
            )

            total_train += 1

        # =========================
        # COPY VALIDATION
        # =========================

        for image_path in val_images:

            destination = (
                val_person_dir /
                image_path.name
            )

            copy_file(
                image_path,
                destination
            )

            total_val += 1

        # =========================
        # PERSON SUMMARY
        # =========================

        print(
            f"{person_name}"
            f" | Train: {len(train_images)}"
            f" | Val: {len(val_images)}"
        )

    print("\n===== SPLIT DONE =====")
    print(f"Train Images : {total_train}")
    print(f"Val Images   : {total_val}")
    print("=======================")


# =========================
# START
# =========================

if __name__ == "__main__":

    split_dataset()