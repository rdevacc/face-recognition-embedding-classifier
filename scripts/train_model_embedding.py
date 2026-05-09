import cv2
import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm
from insightface.app import FaceAnalysis


# =========================
# CONFIG
# =========================

DATASET_PATH = "dataset/faces"
OUTPUT_MODEL = "model/embedd/face_embeddings.pkl"


# =========================
# LABEL MAPPING
# =========================

LABEL_MAPPING = {
    "Rizky": "Rizky Munsyarief",
    "Yuli": "Yulianah"
}


# =========================
# LOAD MODEL
# =========================

app = FaceAnalysis(
    name="buffalo_s"
)

app.prepare(
    ctx_id=-1,
    det_size=(320, 320)
)


# =========================
# TRAIN
# =========================

def train_faces(dataset_path):

    dataset_path = Path(dataset_path)

    embeddings_data = []

    total_success = 0
    total_failed = 0

    no_face_count = 0
    corrupt_count = 0

    person_folders = [
        folder for folder in dataset_path.iterdir()
        if folder.is_dir()
    ]

    print("\n===== TRAINING START =====")
    print(f"Total Person : {len(person_folders)}")
    print("==========================\n")

    for person_folder in person_folders:

        person_name = person_folder.name

        image_files = list(
            person_folder.glob("*.jpg")
        )

        progress_bar = tqdm(
            image_files,
            desc=person_name
        )

        for image_path in progress_bar:

            image = cv2.imread(
                str(image_path)
            )

            # =========================
            # CORRUPT CHECK
            # =========================

            if image is None:

                total_failed += 1
                corrupt_count += 1

                continue

            # =========================
            # FACE DETECTION
            # =========================

            faces = app.get(image)

            if len(faces) == 0:

                total_failed += 1
                no_face_count += 1

                continue

            # =========================
            # AMBIL WAJAH TERBESAR
            # =========================

            face = max(
                faces,
                key=lambda x:
                (x.bbox[2] - x.bbox[0]) *
                (x.bbox[3] - x.bbox[1])
            )

            # =========================
            # NORMALIZE EMBEDDING
            # =========================

            embedding = face.embedding

            embedding = embedding / np.linalg.norm(
                embedding
            )

            # =========================
            # SAVE EMBEDDING
            # =========================

            embeddings_data.append({
                "name": person_name,
                "embedding": embedding
            })

            total_success += 1

    print("\nSaving embeddings...")

    Path(OUTPUT_MODEL).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for item in embeddings_data:

        item["name"] = LABEL_MAPPING.get(
            item["name"],
            item["name"]
        )


    with open(OUTPUT_MODEL, "wb") as f:

        pickle.dump(
            embeddings_data,
            f
        )

    print("DONE")

    print("\n===== TRAINING DONE =====")
    print(f"Total Embedding : {len(embeddings_data)}")
    print(f"Success         : {total_success}")
    print(f"Failed          : {total_failed}")
    print(f"No Face         : {no_face_count}")
    print(f"Corrupt         : {corrupt_count}")
    print(f"Saved Model     : {OUTPUT_MODEL}")
    print("=========================")


# =========================
# START
# =========================

if __name__ == "__main__":

    train_faces(DATASET_PATH)