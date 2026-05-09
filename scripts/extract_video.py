import cv2
import os
from pathlib import Path
from tkinter import Tk, filedialog
from tqdm import tqdm


# =========================
# FACE DETECTOR
# =========================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


# =========================
# CONFIG
# =========================

MIN_FACE_SIZE = 80

MIN_FACE_AREA = 10000

MIN_ASPECT_RATIO = 0.75
MAX_ASPECT_RATIO = 1.35

PADDING = 60


# =========================
# SELECT VIDEOS
# =========================

def select_videos():

    root = Tk()
    root.withdraw()

    video_paths = filedialog.askopenfilenames(
        title="Pilih File Video",
        filetypes=[
            ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
            ("All Files", "*.*")
        ]
    )

    return list(video_paths)


# =========================
# CREATE FOLDER
# =========================

def create_output_folder(folder):

    Path(folder).mkdir(
        parents=True,
        exist_ok=True
    )


# =========================
# RESIZE FRAME
# =========================

def resize_frame(frame, max_size=None):

    if max_size is None:
        return frame

    h, w = frame.shape[:2]

    # Tidak resize jika sudah kecil
    if max(h, w) <= max_size:
        return frame

    if h > w:
        scale = max_size / h
    else:
        scale = max_size / w

    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(
        frame,
        (new_w, new_h)
    )


# =========================
# VALIDATE FACE
# =========================

def is_valid_face(w, h):

    # =========================
    # FACE AREA
    # =========================

    face_area = w * h

    if face_area < MIN_FACE_AREA:
        return False

    # =========================
    # ASPECT RATIO
    # =========================

    aspect_ratio = w / h

    if aspect_ratio < MIN_ASPECT_RATIO:
        return False

    if aspect_ratio > MAX_ASPECT_RATIO:
        return False

    return True


# =========================
# DETECT FACES
# =========================

def detect_faces(gray):

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=8,
        minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
    )

    return faces


# =========================
# SAVE FACE
# =========================

def save_face(
    frame,
    x,
    y,
    w,
    h,
    output_dir,
    saved_count,
    image_format
):

    x1 = max(0, x - PADDING)
    y1 = max(0, y - PADDING)

    x2 = min(
        frame.shape[1],
        x + w + PADDING
    )

    y2 = min(
        frame.shape[0],
        y + h + PADDING
    )

    face_crop = frame[
        y1:y2,
        x1:x2
    ]

    # Hindari crop kosong
    if face_crop.size == 0:
        return saved_count

    filename = (
        f"{saved_count:08d}.{image_format}"
    )

    save_path = os.path.join(
        output_dir,
        filename
    )

    cv2.imwrite(
        save_path,
        face_crop
    )

    return saved_count + 1


# =========================
# MAIN EXTRACTOR
# =========================

def extract_faces(
    video_path,
    person_name,
    output_base="dataset/faces",
    interval=15,
    max_size=1280,
    image_format="jpg"
):

    output_dir = os.path.join(
        output_base,
        person_name
    )

    create_output_folder(output_dir)

    existing_files = list(
        Path(output_dir).glob(f"*.{image_format}")
    )

    saved_count = len(existing_files)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print(
            f"[ERROR] Tidak bisa membuka video: {video_path}"
        )

        return

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    orientation = (
        "Portrait"
        if height > width
        else "Landscape"
    )

    print("\n===== VIDEO INFO =====")

    print(f"Video       : {video_path}")
    print(f"Resolution  : {width}x{height}")
    print(f"Orientation : {orientation}")
    print(f"Total Frame : {total_frames}")

    print("======================\n")

    frame_count = 0

    detected_faces = 0

    progress_bar = tqdm(
        total=total_frames,
        desc=Path(video_path).name
    )

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # =========================
        # FRAME SKIP
        # =========================

        if frame_count % interval == 0:

            frame = resize_frame(
                frame,
                max_size
            )

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            faces = detect_faces(gray)

            for (x, y, w, h) in faces:

                # =========================
                # FACE VALIDATION
                # =========================

                if not is_valid_face(w, h):
                    continue

                saved_count = save_face(
                    frame=frame,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    output_dir=output_dir,
                    saved_count=saved_count,
                    image_format=image_format
                )

                detected_faces += 1

        frame_count += 1

        progress_bar.update(1)

    progress_bar.close()

    cap.release()

    print("\n===== DONE =====")

    print(f"Person        : {person_name}")
    print(f"Detected Face : {detected_faces}")
    print(f"Saved Images  : {saved_count}")
    print(f"Output        : {output_dir}")

    print("================")


# =========================
# START
# =========================

if __name__ == "__main__":

    video_paths = select_videos()

    if not video_paths:

        print("Tidak ada video dipilih")

        exit()

    person_name = input(
        "Masukkan nama orang: "
    ).strip()

    for video_path in video_paths:

        extract_faces(
            video_path=video_path,
            person_name=person_name,
            interval=10,
            max_size=1280,
            image_format="jpg"
        )