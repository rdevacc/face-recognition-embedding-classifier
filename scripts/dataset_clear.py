import cv2
import os
import hashlib
from pathlib import Path
from tqdm import tqdm


# =========================
# CONFIG
# =========================

DATASET_PATH = "dataset/faces"

BLUR_THRESHOLD = 60
MIN_FACE_SIZE = 80

ENABLE_DUPLICATE_CHECK = False

MIN_ASPECT_RATIO = 0.65
MAX_ASPECT_RATIO = 1.50

MAX_IMAGE_SIZE = 4000


# =========================
# GET IMAGE HASH
# =========================

def get_image_hash(image_path):

    with open(image_path, 'rb') as f:
        file_hash = hashlib.md5(f.read()).hexdigest()

    return file_hash


# =========================
# BLUR SCORE
# =========================

def get_blur_score(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    laplacian_var = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    return laplacian_var


# =========================
# IMAGE SHAPE VALIDATION
# =========================

def is_bad_image_shape(image):

    h, w = image.shape[:2]

    # Hindari division by zero
    if h == 0:
        return True

    aspect_ratio = w / h

    # Aspect ratio terlalu aneh
    if aspect_ratio < MIN_ASPECT_RATIO:
        return True

    if aspect_ratio > MAX_ASPECT_RATIO:
        return True

    # Resolusi terlalu besar
    if w > MAX_IMAGE_SIZE or h > MAX_IMAGE_SIZE:
        return True

    return False


# =========================
# IMAGE VALIDATION
# =========================

def validate_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return False, "Corrupted"

    h, w = image.shape[:2]

    # =========================
    # SIZE CHECK
    # =========================

    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return False, "Too Small"

    # =========================
    # IMAGE SHAPE CHECK
    # =========================

    if is_bad_image_shape(image):
        return False, "Bad Shape"

    # =========================
    # BLUR CHECK
    # =========================

    blur_score = get_blur_score(image)

    adaptive_threshold = BLUR_THRESHOLD

    if w < 150 or h < 150:
        adaptive_threshold = 40

    if blur_score < adaptive_threshold:
        return False, f"Blurry ({blur_score:.2f})"

    return True, f"OK ({blur_score:.2f})"


# =========================
# CLEAN DATASET
# =========================

def clean_dataset(dataset_path):

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        print("[ERROR] Dataset folder tidak ditemukan")
        return

    total_deleted = 0
    total_valid = 0

    hash_set = set()

    person_folders = [
        folder for folder in dataset_path.iterdir()
        if folder.is_dir()
    ]

    print("\n===== DATASET CLEANER =====")
    print(f"Total Person Folder : {len(person_folders)}")
    print("===========================\n")

    for person_folder in person_folders:

        image_files = list(
            person_folder.glob("*.jpg")
        )

        progress_bar = tqdm(
            image_files,
            desc=person_folder.name
        )

        for image_path in progress_bar:

            # =========================
            # DUPLICATE CHECK
            # =========================

            if ENABLE_DUPLICATE_CHECK:

                image_hash = get_image_hash(
                    image_path
                )

                if image_hash in hash_set:

                    os.remove(image_path)

                    total_deleted += 1

                    continue

                hash_set.add(image_hash)

            # =========================
            # VALIDATION
            # =========================

            is_valid, reason = validate_image(
                image_path
            )

            if not is_valid:

                os.remove(image_path)

                total_deleted += 1

                continue

            total_valid += 1

    print("\n===== CLEANING DONE =====")
    print(f"Valid Images   : {total_valid}")
    print(f"Deleted Images : {total_deleted}")
    print("==========================")



# =========================
# START
# =========================

if __name__ == "__main__":

    clean_dataset(DATASET_PATH)