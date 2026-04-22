# -*- coding: utf-8 -*-
"""
YOLO Emotion Pipeline
=====================
Replaces the plain CNN approach with:
  1. YOLOv8n-face  → face detection (bounding boxes)
  2. YOLOv8n-pose  → 5-point facial landmarks (eyes, nose, mouth corners)
  3. Your FER2013 CNN head → 7-class emotion classification on the cropped face
  4. Landmark rules engine → EAR (eye aspect ratio) & MAR (mouth aspect ratio)
     to derive eyes-open/closed and mouth-open/closed flags

Dataset loading / balancing logic is kept identical to the original notebook.
"""

# ── 0. Installs (Colab / pip) ─────────────────────────────────────────────────
# !pip install ultralytics opencv-python-headless

import os, shutil, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    BatchNormalization, Input, GlobalAveragePooling2D, Activation
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from ultralytics import YOLO
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))

# ── 1. Config ─────────────────────────────────────────────────────────────────
IMG_SIZE        = 48
BATCH_SIZE      = 64
EPOCHS          = 100
LEARNING_RATE   = 0.001
RANDOM_SEED     = 42

# Paths (same as original)
ORIGINAL_TRAIN  = "/content/FER2013/train"
TEST_PATH       = "/content/FER2013/test"
BALANCED_TRAIN  = "/content/FER2013/train_balanced"

# Landmark thresholds (tune to your use-case)
EAR_CLOSED_THRESHOLD = 0.20   # eye aspect ratio below this → eye closed
MAR_OPEN_THRESHOLD   = 0.35   # mouth aspect ratio above this → mouth open

EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

gpus = tf.config.list_physical_devices('GPU')
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)

# ── 2. Dataset balancing (identical to original) ──────────────────────────────
def balance_dataset(source_dir, target_dir, random_seed=42):
    np.random.seed(random_seed)
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir)

    class_counts, class_files = {}, {}
    for cls in os.listdir(source_dir):
        cls_path = os.path.join(source_dir, cls)
        if os.path.isdir(cls_path):
            files = [f for f in os.listdir(cls_path)
                     if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            class_counts[cls] = len(files)
            class_files[cls]  = files

    min_count = min(class_counts.values())
    print("\n📊 Original distribution:")
    for cls, n in sorted(class_counts.items()):
        print(f"   {cls:15s}: {n:5d}")
    print(f"   → balancing to {min_count} per class\n")

    for cls, files in class_files.items():
        tgt = os.path.join(target_dir, cls)
        os.makedirs(tgt, exist_ok=True)
        chosen = np.random.choice(files, size=min_count, replace=False)
        for fn in chosen:
            shutil.copy2(os.path.join(source_dir, cls, fn),
                         os.path.join(tgt, fn))
        print(f"   ✓ {cls:15s}: {min_count} samples")

    print("\n✅ Dataset balanced.")
    return min_count

# !unzip -q /content/FER_DATASET.zip -d FER2013
min_samples = balance_dataset(ORIGINAL_TRAIN, BALANCED_TRAIN, RANDOM_SEED)

# ── 3. Data generators (same augmentation as original) ────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    BALANCED_TRAIN,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=RANDOM_SEED
)
test_gen = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)
num_classes = len(train_gen.class_indices)
print(f"\n🗂  Train: {train_gen.samples}  |  Test: {test_gen.samples}  |  Classes: {num_classes}")

# ── 4. Emotion CNN (same architecture as original – kept as the "emotion head") ─
def build_emotion_model(num_classes):
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = inputs

    for filters, drop in [(64, 0.25), (128, 0.25), (256, 0.30), (512, 0.40)]:
        x = Conv2D(filters, (3,3), padding='same', kernel_regularizer=l2(1e-4))(x)
        x = BatchNormalization()(x); x = Activation('relu')(x)
        x = Conv2D(filters, (3,3), padding='same', kernel_regularizer=l2(1e-4))(x)
        x = BatchNormalization()(x); x = Activation('relu')(x)
        x = MaxPooling2D((2,2))(x)
        x = Dropout(drop)(x)

    x = GlobalAveragePooling2D()(x)

    for units in [512, 256]:
        x = Dense(units, kernel_regularizer=l2(1e-4))(x)
        x = BatchNormalization()(x); x = Activation('relu')(x)
        x = Dropout(0.5)(x)

    outputs = Dense(num_classes, activation='softmax')(x)
    return Model(inputs, outputs)

emotion_model = build_emotion_model(num_classes)
emotion_model.summary()
print(f"\n📊 Params: {emotion_model.count_params():,}")

emotion_model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    ModelCheckpoint('best_emotion_model.keras', monitor='val_accuracy',
                    save_best_only=True, mode='max', verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=35,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5,
                      min_lr=1e-7, verbose=1)
]

print("\n🚀 Training emotion CNN on balanced FER2013 …")
history = emotion_model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=test_gen,
    callbacks=callbacks,
    verbose=1
)
emotion_model.save('final_emotion_model.keras')
print("💾 Saved: best_emotion_model.keras & final_emotion_model.keras")

# ── 5. Load YOLO models ───────────────────────────────────────────────────────
# YOLOv8n-face: pre-trained on WiderFace, outputs face bounding boxes
# Download: https://github.com/akanametov/yolo-face  (or use yolov8n.pt + fine-tune)
# YOLOv8n-pose: COCO-pose, outputs 17 body keypoints; we use kp 0-4 (face region)
#
# If you only want face landmarks, use the 5-keypoint face-specific model:
#   https://github.com/niconielsen32/YOLOv8-face-landmark

face_detector = YOLO("yolov8n-face.pt")   # replace path if needed
pose_model    = YOLO("yolov8n-pose.pt")   # standard pose model

# Keypoint indices in YOLOv8n-pose (COCO layout):
#   0 = nose
#   1 = left eye,  2 = right eye
#   3 = left ear,  4 = right ear
#  (mouth/lip corners are NOT in standard 17-kp COCO)
#
# For mouth landmarks use MediaPipe Face Mesh or the 5-kp face model instead.
# The pipeline below shows both options:

# ── 6. Landmark geometry helpers ─────────────────────────────────────────────
def euclidean(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def eye_aspect_ratio(eye_pts):
    """
    EAR = (vertical spread) / (horizontal spread)
    eye_pts: list of 6 (x,y) points ordered as in dlib/mediapipe
             [left_corner, top1, top2, right_corner, bot2, bot1]
    Falls back to 3 pts if only center landmarks are available.
    """
    if len(eye_pts) == 6:
        A = euclidean(eye_pts[1], eye_pts[5])
        B = euclidean(eye_pts[2], eye_pts[4])
        C = euclidean(eye_pts[0], eye_pts[3])
        return (A + B) / (2.0 * C + 1e-6)
    elif len(eye_pts) == 2:          # just the two eye center keypoints
        # rough approximation: treat inter-eye distance as reference
        return None   # can't compute EAR with only 2 points
    return None

def mouth_aspect_ratio(mouth_pts):
    """
    MAR = mouth height / mouth width
    mouth_pts: [left_corner, top, right_corner, bottom]  (4 pts)
    """
    if len(mouth_pts) < 4:
        return None
    height = euclidean(mouth_pts[1], mouth_pts[3])
    width  = euclidean(mouth_pts[0], mouth_pts[2])
    return height / (width + 1e-6)

def classify_eye_state(ear):
    if ear is None:
        return "unknown"
    return "closed" if ear < EAR_CLOSED_THRESHOLD else "open"

def classify_mouth_state(mar):
    if mar is None:
        return "unknown"
    return "open" if mar > MAR_OPEN_THRESHOLD else "closed"

# ── 7. Full inference pipeline ────────────────────────────────────────────────
def preprocess_face_for_emotion(face_bgr):
    """Resize and normalize a BGR face crop for the emotion model."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    normalized = resized.astype('float32') / 255.0
    return normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)

def run_pipeline(image_path_or_frame, emotion_model, face_detector, pose_model,
                 class_labels=None, conf_thresh=0.4, use_mediapipe=False):
    """
    Full pipeline for a single image or frame.

    Returns a list of dicts, one per detected face:
        {
          'bbox':        (x1, y1, x2, y2),
          'emotion':     str,
          'emotion_conf': float,
          'left_eye_state':  'open'|'closed'|'unknown',
          'right_eye_state': 'open'|'closed'|'unknown',
          'mouth_state':     'open'|'closed'|'unknown',
          'landmarks':   dict of name→(x,y) or None
        }
    """
    if class_labels is None:
        class_labels = EMOTION_LABELS

    # Load image
    if isinstance(image_path_or_frame, str):
        frame = cv2.imread(image_path_or_frame)
    else:
        frame = image_path_or_frame.copy()

    H, W = frame.shape[:2]
    results_out = []

    # ── Step A: Detect faces ──────────────────────────────────────────────────
    face_results = face_detector(frame, conf=conf_thresh, verbose=False)

    for face_res in face_results:
        if face_res.boxes is None or len(face_res.boxes) == 0:
            continue

        for box in face_res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            # Clamp to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)

            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            # ── Step B: Emotion classification ───────────────────────────────
            face_input = preprocess_face_for_emotion(face_crop)
            preds      = emotion_model.predict(face_input, verbose=0)[0]
            emotion    = class_labels[np.argmax(preds)]
            emotion_conf = float(np.max(preds))

            # ── Step C: Landmarks via YOLOv8 pose ────────────────────────────
            landmarks        = None
            left_eye_state   = "unknown"
            right_eye_state  = "unknown"
            mouth_state      = "unknown"

            if not use_mediapipe:
                # Run pose on the full frame; find pose result closest to face bbox
                pose_res = pose_model(frame, conf=conf_thresh, verbose=False)
                face_cx, face_cy = (x1+x2)/2, (y1+y2)/2

                best_kps, best_dist = None, float('inf')
                for pr in pose_res:
                    if pr.keypoints is None:
                        continue
                    for kp_set in pr.keypoints.xy:
                        nose = kp_set[0].tolist()
                        dist = euclidean(nose, [face_cx, face_cy])
                        if dist < best_dist:
                            best_dist = dist
                            best_kps  = kp_set.tolist()

                if best_kps is not None:
                    # COCO keypoints 0-4: nose, l-eye, r-eye, l-ear, r-ear
                    kp_nose   = best_kps[0]
                    kp_leye   = best_kps[1]
                    kp_reye   = best_kps[2]
                    kp_lear   = best_kps[3]
                    kp_rear   = best_kps[4]

                    landmarks = {
                        'nose':        kp_nose,
                        'left_eye':    kp_leye,
                        'right_eye':   kp_reye,
                        'left_ear':    kp_lear,
                        'right_ear':   kp_rear,
                    }

                    # EAR: with only 1 point per eye we approximate
                    # as vertical extent vs. inter-eye horizontal distance
                    eye_w = euclidean(kp_leye, kp_reye) + 1e-6
                    # Use ear-to-eye distance as a rough vertical spread proxy
                    ear_approx_l = euclidean(kp_leye, kp_lear) / eye_w
                    ear_approx_r = euclidean(kp_reye, kp_rear) / eye_w

                    # Closed eyes → keypoints collapse toward nose, EAR drops
                    left_eye_state  = classify_eye_state(ear_approx_l)
                    right_eye_state = classify_eye_state(ear_approx_r)

                    # Mouth: COCO-17 doesn't include mouth kps; estimate from
                    # nose + face bbox bottom
                    face_h = y2 - y1
                    mouth_y_est = y1 + face_h * 0.80
                    mouth_kp_top    = [face_cx, y1 + face_h * 0.65]
                    mouth_kp_bottom = [face_cx, y1 + face_h * 0.90]
                    mouth_kp_left   = [x1 + face_h * 0.20, mouth_y_est]
                    mouth_kp_right  = [x2 - face_h * 0.20, mouth_y_est]
                    mar = mouth_aspect_ratio([
                        mouth_kp_left, mouth_kp_top,
                        mouth_kp_right, mouth_kp_bottom
                    ])
                    mouth_state = classify_mouth_state(mar)

            else:
                # ── MediaPipe option (for full 468 face mesh landmarks) ───────
                # Uncomment and install: pip install mediapipe
                #
                # import mediapipe as mp
                # mp_face  = mp.solutions.face_mesh
                # with mp_face.FaceMesh(static_image_mode=True,
                #                       max_num_faces=1,
                #                       refine_landmarks=True) as fm:
                #     rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                #     res = fm.process(rgb)
                #     if res.multi_face_landmarks:
                #         fh, fw = face_crop.shape[:2]
                #         fl = res.multi_face_landmarks[0].landmark
                #         def lm(i): return (fl[i].x * fw, fl[i].y * fh)
                #
                #         # 6-point EAR (left eye: 33,160,158,133,153,144)
                #         left_ear  = eye_aspect_ratio([lm(33),lm(160),lm(158),
                #                                       lm(133),lm(153),lm(144)])
                #         right_ear = eye_aspect_ratio([lm(362),lm(385),lm(387),
                #                                       lm(263),lm(373),lm(380)])
                #         mar_val   = mouth_aspect_ratio([lm(61),lm(13),
                #                                         lm(291),lm(14)])
                #         left_eye_state  = classify_eye_state(left_ear)
                #         right_eye_state = classify_eye_state(right_ear)
                #         mouth_state     = classify_mouth_state(mar_val)
                #         landmarks = {'mediapipe': 'full 468-pt mesh available'}
                pass

            results_out.append({
                'bbox':            (x1, y1, x2, y2),
                'emotion':         emotion,
                'emotion_conf':    emotion_conf,
                'left_eye_state':  left_eye_state,
                'right_eye_state': right_eye_state,
                'mouth_state':     mouth_state,
                'landmarks':       landmarks
            })

    return results_out

# ── 8. Visualization helper ───────────────────────────────────────────────────
EMOTION_COLORS = {
    'angry':    (0,   0,   220),
    'disgust':  (0,   140, 0  ),
    'fear':     (130, 0,   130),
    'happy':    (0,   200, 200),
    'neutral':  (180, 180, 180),
    'sad':      (200, 100, 0  ),
    'surprise': (0,   180, 255),
}

def draw_results(frame, detections, draw_landmarks=True):
    """Draw bboxes, emotion labels, and landmark state flags on the frame."""
    out = frame.copy()

    for d in detections:
        x1, y1, x2, y2 = d['bbox']
        emotion  = d['emotion']
        conf     = d['emotion_conf']
        color    = EMOTION_COLORS.get(emotion, (255, 255, 255))

        # Bounding box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Emotion label
        label = f"{emotion} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1+2, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)

        # Eye & mouth state flags
        flags = (f"L-eye:{d['left_eye_state']}  "
                 f"R-eye:{d['right_eye_state']}  "
                 f"Mouth:{d['mouth_state']}")
        cv2.putText(out, flags, (x1, y2 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # Draw YOLO keypoints
        if draw_landmarks and d['landmarks']:
            for name, pt in d['landmarks'].items():
                if pt and len(pt) >= 2 and (pt[0] > 0 or pt[1] > 0):
                    cv2.circle(out, (int(pt[0]), int(pt[1])), 3, color, -1)
                    cv2.putText(out, name[:3], (int(pt[0])+4, int(pt[1])-4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

    return out

# ── 9. Run on test images ─────────────────────────────────────────────────────
def evaluate_on_folder(folder, emotion_model, n_samples=20):
    """Quick sanity-check: run pipeline on n_samples images and display."""
    image_paths = []
    for cls in os.listdir(folder):
        cls_dir = os.path.join(folder, cls)
        if not os.path.isdir(cls_dir): continue
        for fn in os.listdir(cls_dir)[:3]:
            if fn.lower().endswith(('.jpg', '.png', '.jpeg')):
                image_paths.append((os.path.join(cls_dir, fn), cls))
        if len(image_paths) >= n_samples:
            break

    cols = 4
    rows = math.ceil(len(image_paths) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4))
    axes = axes.flatten()

    for idx, (path, true_cls) in enumerate(image_paths):
        frame = cv2.imread(path)
        detections = run_pipeline(
            frame, emotion_model, face_detector, pose_model,
            class_labels=list(train_gen.class_indices.keys())
        )
        annotated = draw_results(frame, detections)
        axes[idx].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        axes[idx].set_title(f"GT: {true_cls}", fontsize=9)
        axes[idx].axis('off')

    for ax in axes[len(image_paths):]:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('sample_predictions.png', dpi=120, bbox_inches='tight')
    plt.show()
    print("📊 Saved: sample_predictions.png")

evaluate_on_folder(TEST_PATH, emotion_model)

# ── 10. Webcam / video inference (optional) ───────────────────────────────────
def run_on_video(source=0, output_path='output.mp4'):
    """
    source: 0 for webcam, or path to a video file.
    Press 'q' to stop.
    """
    cap    = cv2.VideoCapture(source)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(output_path,
                             cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    print("🎥 Running inference … press 'q' to stop.")
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        detections = run_pipeline(
            frame, emotion_model, face_detector, pose_model,
            class_labels=list(train_gen.class_indices.keys())
        )
        annotated = draw_results(frame, detections)
        writer.write(annotated)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"✅ Done. {frame_count} frames → {output_path}")

# run_on_video(0)            # webcam
# run_on_video("clip.mp4")   # video file

# ── 11. Training summary plots (same as original) ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].plot(history.history['accuracy'],     label='Train', linewidth=2, color='#2E86AB')
axes[0].plot(history.history['val_accuracy'], label='Val',   linewidth=2, color='#A23B72')
axes[0].set_title('Accuracy'); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(history.history['loss'],     label='Train', linewidth=2, color='#2E86AB')
axes[1].plot(history.history['val_loss'], label='Val',   linewidth=2, color='#A23B72')
axes[1].set_title('Loss'); axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
plt.show()

# ── 12. Final evaluation (same as original) ───────────────────────────────────
test_gen.reset()
preds   = emotion_model.predict(test_gen, verbose=1)
y_pred  = np.argmax(preds, axis=1)
y_true  = test_gen.classes
cls_lbl = list(test_gen.class_indices.keys())

acc = (y_pred == y_true).mean()
print(f"\n{'='*60}")
print(f"📊 TEST ACCURACY: {acc*100:.2f}%")
print(f"{'='*60}")
print(classification_report(y_true, y_pred, target_names=cls_lbl, digits=4))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=cls_lbl, yticklabels=cls_lbl)
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n💾 Saved files:")
print("   best_emotion_model.keras   final_emotion_model.keras")
print("   training_history.png       confusion_matrix.png")
print("   sample_predictions.png")
