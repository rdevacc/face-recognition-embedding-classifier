import cv2
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm


# =========================
# CONFIG
# =========================

TRAIN_DATASET = "dataset/train"
OUTPUT_DATASET = "dataset/augmented_train"

AUGMENT_PER_IMAGE = 5

ENABLE_FLIP = False

ROTATION_RANGE = (-10, 10)

BRIGHTNESS_RANGE = (0.8, 1.2)

CONTRAST_RANGE = (0.8, 1.2)

NOISE_RANGE = (3, 10)

JPEG_QUALITY_RANGE = (70, 95)

BLUR_KERNELS = [3]


# =========================
# CREATE OUTPUT FOLDER
# =========================

Path(OUTPUT_DATASET).mkdir(
    parents=True,
    exist_ok=True
)


# =========================
# ROTATION
# =========================

def rotate_image(image):

    angle = random.uniform(
        ROTATION_RANGE[0],
        ROTATION_RANGE[1]
    )

    h, w = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (w // 2, h // 2),
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        borderMode=cv2.BORDER_REFLECT
    )

    return rotated


# =========================
# BRIGHTNESS & CONTRAST
# =========================

def adjust_brightness_contrast(image):

    alpha = random.uniform(
        CONTRAST_RANGE[0],
        CONTRAST_RANGE[1]
    )

    beta = random.uniform(
        -30,
        30
    )

    adjusted = cv2.convertScaleAbs(
        image,
        alpha=alpha,
        beta=beta
    )

    return adjusted


# =========================
# GAUSSIAN NOISE
# =========================

def add_noise(image):

    noise_strength = random.randint(
        NOISE_RANGE[0],
        NOISE_RANGE[1]
    )

    noise = np.random.normal(
        loc=0,
        scale=noise_strength,
        size=image.shape
    ).astype(np.int16)

    noisy = image.astype(np.int16) + noise

    noisy = np.clip(
        noisy,
        0,
        255
    ).astype(np.uint8)

    return noisy


# =========================
# JPEG COMPRESSION
# =========================

def jpeg_compression(image):

    quality = random.randint(
        JPEG_QUALITY_RANGE[0],
        JPEG_QUALITY_RANGE[1]
    )

    encode_param = [
        int(cv2.IMWRITE_JPEG_QUALITY),
        quality
    ]

    _, encoded = cv2.imencode(
        ".jpg",
        image,
        encode_param
    )

    decoded = cv2.imdecode(
        encoded,
        1
    )

    return decoded


# =========================
# SLIGHT BLUR
# =========================

def slight_blur(image):

    kernel = random.choice(
        BLUR_KERNELS
    )

    blurred = cv2.GaussianBlur(
        image,
        (kernel, kernel),
        0
    )

    return blurred


# =========================
# HORIZONTAL FLIP
# =========================

def horizontal_flip(image):

    return cv2.flip(
        image,
        1
    )


# =========================
# AUGMENT PIPELINE
# =========================

def augment_image(image):

    augmented = image.copy()

    operations = [
        rotate_image,
        adjust_brightness_contrast,
        add_noise,
        jpeg_compression,
        slight_blur
    ]

    random.shuffle(operations)

    total_ops = random.randint(2, 4)

    selected_ops = operations[:total_ops]

    for operation in selected_ops:

        augmented = operation(
            augmented
        )

    if ENABLE_FLIP and random.random() > 0.5:

        augmented = horizontal_flip(
            augmented
        )

    return augmented


# =========================
# PROCESS DATASET
# =========================

def process_dataset():

    train_path = Path(TRAIN_DATASET)

    person_folders = [
        folder for folder in train_path.iterdir()
        if folder.is_dir()
    ]

    print("\n===== AUGMENTATION START =====\n")

    for person_folder in person_folders:

        output_person_folder = (
            Path(OUTPUT_DATASET) /
            person_folder.name
        )

        output_person_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        image_files = list(
            person_folder.glob("*.jpg")
        )

        progress_bar = tqdm(
            image_files,
            desc=person_folder.name
        )

        for image_path in progress_bar:

            image = cv2.imread(
                str(image_path)
            )

            if image is None:
                continue

            # =========================
            # SAVE ORIGINAL
            # =========================

            original_output = (
                output_person_folder /
                image_path.name
            )

            cv2.imwrite(
                str(original_output),
                image
            )

            # =========================
            # AUGMENTATIONS
            # =========================

            for i in range(AUGMENT_PER_IMAGE):

                augmented = augment_image(
                    image
                )

                output_name = (
                    f"{image_path.stem}_aug_{i}.jpg"
                )

                output_path = (
                    output_person_folder /
                    output_name
                )

                cv2.imwrite(
                    str(output_path),
                    augmented
                )

    print("\n===== AUGMENTATION DONE =====")


# =========================
# START
# =========================

if __name__ == "__main__":

    process_dataset()