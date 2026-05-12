import argparse
import json
import os
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

@dataclass
class FaceIdentity:
    face_id: int
    embedding_sum: np.ndarray
    seen_count: int

    @property
    def centroid(self) -> np.ndarray:
        return self.embedding_sum / max(self.seen_count, 1)


class FaceDB:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.identities: List[FaceIdentity] = []
        self.next_id = 1
        self._load()

    def _load(self) -> None:
        if not self.db_path.exists():
            return

        with np.load(self.db_path, allow_pickle=False) as data:
            ids = data["ids"].astype(np.int32)
            sums = data["emb_sums"].astype(np.float32)
            counts = data["counts"].astype(np.int32)

        for face_id, emb_sum, count in zip(ids, sums, counts):
            self.identities.append(
                FaceIdentity(face_id=int(face_id), embedding_sum=emb_sum, seen_count=int(count))
            )

        self.next_id = max([x.face_id for x in self.identities], default=0) + 1

    def save(self) -> None:
        if not self.identities:
            np.savez_compressed(
                self.db_path,
                ids=np.array([], dtype=np.int32),
                emb_sums=np.empty((0, 128), dtype=np.float32),
                counts=np.array([], dtype=np.int32),
            )
            return

        ids = np.array([x.face_id for x in self.identities], dtype=np.int32)
        emb_sums = np.stack([x.embedding_sum for x in self.identities]).astype(np.float32)
        counts = np.array([x.seen_count for x in self.identities], dtype=np.int32)
        np.savez_compressed(self.db_path, ids=ids, emb_sums=emb_sums, counts=counts)

    def assign_or_get(self, emb: np.ndarray, sim_threshold: float) -> Tuple[int, float, bool]:
        if not self.identities:
            new_id = self._add_new(emb)
            return new_id, 1.0, True

        emb_norm = l2_normalize(emb)
        best_idx = -1
        best_sim = -1.0

        for i, identity in enumerate(self.identities):
            ref = l2_normalize(identity.centroid)
            sim = float(np.dot(emb_norm, ref))
            if sim > best_sim:
                best_sim = sim
                best_idx = i

        if best_sim >= sim_threshold:
            identity = self.identities[best_idx]
            identity.embedding_sum = identity.embedding_sum + emb
            identity.seen_count += 1
            return identity.face_id, best_sim, False

        new_id = self._add_new(emb)
        return new_id, best_sim, True

    def _add_new(self, emb: np.ndarray) -> int:
        face_id = self.next_id
        self.next_id += 1
        self.identities.append(
            FaceIdentity(face_id=face_id, embedding_sum=emb.copy(), seen_count=1)
        )
        return face_id


def l2_normalize(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    n = np.linalg.norm(x)
    return x / max(n, eps)


def preprocess_face(face_bgr: np.ndarray) -> np.ndarray:
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, (160, 160), interpolation=cv2.INTER_AREA)
    x = face_rgb.astype(np.float32)
    mean, std = x.mean(), x.std()
    x = (x - mean) / max(std, 1e-6)
    return np.expand_dims(x, axis=0)


def clamp_box(x: int, y: int, w: int, h: int, width: int, height: int) -> Tuple[int, int, int, int]:
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    return x1, y1, x2, y2


def detect_faces(gray: np.ndarray, detector: cv2.CascadeClassifier) -> List[Tuple[int, int, int, int]]:
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    return list(faces)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RTSP face ID with FaceNet embeddings")
    p.add_argument("--rtsp", required=True, help="RTSP URL")
    p.add_argument(
        "--facenet",
        default="model_files/facenet_keras.h5",
        help="Path to FaceNet .h5 model",
    )
    p.add_argument(
        "--db",
        default="model_files/face_id_db.npz",
        help="Persistent identity database file",
    )
    p.add_argument(
        "--sim-threshold",
        type=float,
        default=0.72,
        help="Cosine similarity threshold to match existing ID",
    )
    p.add_argument(
        "--save-crops",
        action="store_true",
        help="Save cropped faces to cropped_faces/<ID>/",
    )
    p.add_argument(
        "--display-scale",
        type=float,
        default=1.0,
        help="Display scale factor for preview window",
    )
    p.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Process every Nth frame (1 means every frame)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # Force TensorFlow to use CUDA GPU 0 only.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow/Keras is required. Install it in your venv: pip install tensorflow"
        ) from exc

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("[ERROR] No CUDA GPU found by TensorFlow.")
        print("[HINT] Install TensorFlow GPU-compatible stack (CUDA/cuDNN) and verify with:")
        print('[HINT] python -c "import tensorflow as tf; print(tf.config.list_physical_devices(\'GPU\'))"')
        return 1
    try:
        tf.config.set_visible_devices(gpus[0], "GPU")
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"[INFO] Using CUDA GPU 0: {gpus[0].name}")
    except Exception as exc:
        print(f"[ERROR] Failed to configure CUDA GPU 0: {exc}")
        return 1

    facenet_path = Path(args.facenet)
    if not facenet_path.exists():
        print(f"[ERROR] FaceNet model not found: {facenet_path}")
        return 1

    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading FaceNet model from {facenet_path} ...")
    try:
        try:
            model = load_model(str(facenet_path), compile=False, safe_mode=False)
        except TypeError:
            # Keras<=2.10 does not support safe_mode.
            model = load_model(str(facenet_path), compile=False)
    except Exception as exc:
        print("[WARN] Failed to load FaceNet .h5 directly.")
        print(f"[WARN] {type(exc).__name__}: {exc}")
        print("[INFO] Falling back to keras-facenet packaged model...")
        try:
            from keras_facenet import FaceNet

            model = FaceNet().model
            print("[INFO] Loaded keras-facenet fallback model successfully.")
        except Exception as fb_exc:
            print("[ERROR] Fallback model load also failed.")
            print(f"[ERROR] {type(fb_exc).__name__}: {fb_exc}")
            return 1

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        print("[ERROR] Could not load Haar cascade face detector")
        return 1

    db = FaceDB(db_path)
    print(f"[INFO] Loaded {len(db.identities)} known identities from {db_path}")

    cap = cv2.VideoCapture(args.rtsp)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"[ERROR] Could not open RTSP stream: {args.rtsp}")
        return 1

    stop = False

    def _handle_signal(_sig, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    frame_idx = 0
    last_save_ts = {}

    print("[INFO] Press 'q' in window to quit.")

    while not stop:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Stream read failed, retrying...")
            time.sleep(0.2)
            continue

        frame_idx += 1
        if args.frame_skip > 1 and (frame_idx % args.frame_skip) != 0:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, detector)

        h, w = frame.shape[:2]

        for (x, y, fw, fh) in faces:
            x1, y1, x2, y2 = clamp_box(int(x), int(y), int(fw), int(fh), w, h)
            if x2 <= x1 or y2 <= y1:
                continue

            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            emb_input = preprocess_face(face_crop)
            emb = model.predict(emb_input, verbose=0)[0].astype(np.float32)
            face_id, sim, is_new = db.assign_or_get(emb, args.sim_threshold)

            label = f"ID {face_id} ({sim:.2f})"
            color = (0, 255, 0) if not is_new else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

            if args.save_crops:
                now = time.time()
                prev = last_save_ts.get(face_id, 0.0)
                if now - prev >= 1.0:
                    out_dir = Path("cropped_faces") / f"ID_{face_id:04d}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    fname = out_dir / f"{int(now * 1000)}.jpg"
                    cv2.imwrite(str(fname), face_crop)
                    last_save_ts[face_id] = now

        if args.display_scale != 1.0:
            view = cv2.resize(
                frame,
                None,
                fx=args.display_scale,
                fy=args.display_scale,
                interpolation=cv2.INTER_AREA,
            )
        else:
            view = frame

        cv2.imshow("RTSP Face ID", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    db.save()
    print(f"[INFO] Saved identity database: {db_path}")
    print(f"[INFO] Total identities: {len(db.identities)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
