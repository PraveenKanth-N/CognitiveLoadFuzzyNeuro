"""
╔══════════════════════════════════════════════════════════╗
║  STEP 6 — REAL-TIME WEBCAM COGNITIVE LOAD DETECTION     ║
║  Fixed for mediapipe 0.10+ (new API)                    ║
║                                                          ║
║  Features:                                               ║
║  • Real-time pupil size estimation (face landmark)      ║
║  • Blink detection (EAR method)                         ║
║  • Gaze stability tracking                              ║
║  • Attention detection                                   ║
║  • Stress level classification                          ║
║  • Type-2 Fuzzy inference in real-time                  ║
╚══════════════════════════════════════════════════════════╝
RUN: python realtime_demo.py
PRESS Q to quit
"""

import cv2
import numpy as np
import collections
import time
import sys
import os

# ── MEDIAPIPE IMPORT — handles both old and new versions ───
MEDIAPIPE_AVAILABLE = False
USE_NEW_API = False

try:
    import mediapipe as mp

    # Test for new API (mediapipe 0.10+)
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        USE_NEW_API = True
        MEDIAPIPE_AVAILABLE = True
    except Exception:
        pass

    # Test for old API (mediapipe < 0.10)
    if not USE_NEW_API:
        try:
            _ = mp.solutions.face_mesh
            MEDIAPIPE_AVAILABLE = True
        except Exception:
            pass

except ImportError:
    MEDIAPIPE_AVAILABLE = False

from fuzzy_model import CognitiveLoadFuzzySystem

# ── CONSTANTS ──────────────────────────────────────────────
EAR_THRESHOLD  = 0.22
BLINK_CONSEC   = 2
BUFFER_SIZE    = 60
WARMUP_FRAMES  = 60

LOAD_COLORS = {
    'LOW':    (50, 205, 50),
    'MEDIUM': (0, 165, 255),
    'HIGH':   (0, 0, 220),
}

LEFT_EYE   = [362, 385, 387, 263, 373, 380]
RIGHT_EYE  = [33,  160, 158, 133, 153, 144]
IRIS_LEFT  = 468
IRIS_RIGHT = 473


# ── HELPERS ────────────────────────────────────────────────

def eye_aspect_ratio(landmarks, eye_indices, image_w, image_h):
    pts = [np.array([landmarks[i].x * image_w, landmarks[i].y * image_h]) for i in eye_indices]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3]) + 1e-6
    return (A + B) / (2.0 * C)


def estimate_pupil_size(landmarks, eye_indices, image_w, image_h):
    pts = [np.array([landmarks[i].x * image_w, landmarks[i].y * image_h]) for i in eye_indices]
    return (np.linalg.norm(pts[1] - pts[5]) + np.linalg.norm(pts[2] - pts[4])) / 2.0


def gaze_stability(history):
    if len(history) < 5:
        return 1.0
    arr = np.array(list(history))
    return float(np.clip(1.0 / (1.0 + (np.std(arr[:, 0]) + np.std(arr[:, 1])) * 0.1), 0.0, 1.0))


def draw_overlay(frame, load_label, crisp, interval, blink_count,
                 blink_rate, pupil_est, gaze_stab, attention, explanation):
    h, w  = frame.shape[:2]
    color = LOAD_COLORS.get(load_label, (160, 160, 160))

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (310, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "COGNITIVE LOAD MONITOR", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 1)
    cv2.rectangle(frame, (8, 38), (302, 80), color, -1)
    cv2.putText(frame, f"Load: {load_label}", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 2)

    bx, by, bw = 8, 88, 294
    cv2.rectangle(frame, (bx, by), (bx+bw, by+14), (60,60,60), -1)
    cv2.rectangle(frame, (bx, by), (bx+int(bw*float(crisp)), by+14), color, -1)
    cv2.putText(frame, f"Score:{crisp:.2f} [{interval[0]:.2f},{interval[1]:.2f}]",
                (8, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1)

    y = 140
    for lbl, val in [("Pupil Est", f"{pupil_est:.1f}px"),
                     ("Blink Rate",f"{blink_rate:.1f}/min"),
                     ("Gaze Stab", f"{gaze_stab:.2f}"),
                     ("Attention", attention),
                     ("Blinks",    str(blink_count))]:
        cv2.putText(frame, f"{lbl:<14}: {val}", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190,230,190), 1)
        y += 22

    y += 8
    cv2.putText(frame, "Active Rules:", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255,215,0), 1)
    y += 18
    for rule in explanation[:3]:
        cv2.putText(frame, rule[:38], (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180,180,255), 1)
        y += 17

    cv2.putText(frame, "Press Q to quit", (8, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120,120,120), 1)

    if load_label == 'HIGH':
        cv2.rectangle(frame, (314, 0), (w, 45), (0,0,180), -1)
        cv2.putText(frame, "  COGNITIVE OVERLOAD - Consider a break",
                    (318, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    return frame


def run_inference(system, pupil_buf, blink_buf, gaze_buf, baseline_pupil, baseline_blink):
    avg_pupil  = np.mean(list(pupil_buf))  if pupil_buf  else baseline_pupil
    avg_blink  = np.mean(list(blink_buf))  if blink_buf  else baseline_blink
    avg_gaze   = np.mean(list(gaze_buf))   if gaze_buf   else 0.7
    p = float(np.clip((avg_pupil - baseline_pupil*0.7) / (baseline_pupil*0.8+1e-6), 0, 1))
    b = float(np.clip(1 - (avg_blink / (baseline_blink*1.5+1e-6)), 0, 1))
    g = float(np.clip(avg_gaze, 0, 1))
    return system.infer(p, b, g, float(np.clip(1-g,0,1)), float(np.clip(1-p*0.5,0,1)))


def process_landmarks(lm, frame, w, h, pupil_buf, blink_buf, gaze_buf,
                      iris_history, blink_frame_cnt, blink_count, start_time):
    p_left    = estimate_pupil_size(lm, LEFT_EYE,  w, h)
    p_right   = estimate_pupil_size(lm, RIGHT_EYE, w, h)
    pupil_est = (p_left + p_right) / 2.0
    pupil_buf.append(pupil_est)

    ear = (eye_aspect_ratio(lm, LEFT_EYE, w, h) + eye_aspect_ratio(lm, RIGHT_EYE, w, h)) / 2.0
    if ear < EAR_THRESHOLD:
        blink_frame_cnt += 1
    else:
        if blink_frame_cnt >= BLINK_CONSEC:
            blink_count += 1
        blink_frame_cnt = 0

    elapsed    = time.time() - start_time
    blink_rate = (blink_count / elapsed) * 60 if elapsed > 0 else 0
    blink_buf.append(blink_rate)

    try:
        iris_cx = (lm[IRIS_LEFT].x + lm[IRIS_RIGHT].x) / 2.0 * w
        iris_cy = (lm[IRIS_LEFT].y + lm[IRIS_RIGHT].y) / 2.0 * h
    except Exception:
        iris_cx, iris_cy = w/2, h/2
    iris_history.append([iris_cx, iris_cy])
    gaze_stab = gaze_stability(iris_history)
    gaze_buf.append(gaze_stab)

    attention = ("FOCUSED"   if gaze_stab > 0.7 and blink_rate < 25 else
                 "MODERATE"  if gaze_stab > 0.4  else "DISTRACTED")

    for idx in LEFT_EYE + RIGHT_EYE:
        cv2.circle(frame, (int(lm[idx].x * w), int(lm[idx].y * h)), 2, (0,255,180), -1)

    return pupil_est, blink_rate, gaze_stab, attention, blink_frame_cnt, blink_count


# ── NEW API (mediapipe 0.10+) ───────────────────────────────

def run_with_new_api():
    model_path = "face_landmarker.task"
    if not os.path.exists(model_path):
        print("  Downloading face landmark model (~30MB) ...")
        import urllib.request
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
        try:
            urllib.request.urlretrieve(url, model_path)
            print("  Model downloaded.")
        except Exception as e:
            print(f"\n  Download failed: {e}")
            print("  Check internet connection and try again.\n")
            sys.exit(1)

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    system         = CognitiveLoadFuzzySystem()
    pupil_buf      = collections.deque(maxlen=BUFFER_SIZE)
    blink_buf      = collections.deque(maxlen=BUFFER_SIZE)
    gaze_buf       = collections.deque(maxlen=BUFFER_SIZE)
    iris_history   = collections.deque(maxlen=30)
    baseline_pupil = None
    baseline_blink = None
    blink_count    = 0
    blink_frame_cnt= 0
    frame_count    = 0
    start_time     = time.time()
    current_result = {'load_label':'CALIBRATING','crisp_output':0.0,'interval':(0,0),'explanation':[]}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  ERROR: Cannot open webcam.\n"); sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("  Webcam opened. Calibrating 3 sec... Press Q to quit.\n")

    with mp_vision.FaceLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            frame_count += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            det = detector.detect_for_video(mpi, int(time.time()*1000))

            pupil_est=0.0; gaze_stab=1.0; blink_rate=0.0; attention="No Face"

            if det.face_landmarks:
                lm = det.face_landmarks[0]
                pupil_est, blink_rate, gaze_stab, attention, blink_frame_cnt, blink_count = \
                    process_landmarks(lm, frame, w, h, pupil_buf, blink_buf, gaze_buf,
                                      iris_history, blink_frame_cnt, blink_count, start_time)

                if frame_count == WARMUP_FRAMES:
                    baseline_pupil = np.mean(list(pupil_buf)) if pupil_buf else 10.0
                    baseline_blink = np.mean(list(blink_buf)) if blink_buf else 15.0
                    print(f"  Baseline — pupil:{baseline_pupil:.1f}px  blink:{baseline_blink:.1f}/min")
                elif frame_count > WARMUP_FRAMES and frame_count % 10 == 0 and baseline_pupil:
                    current_result = run_inference(system, pupil_buf, blink_buf, gaze_buf, baseline_pupil, baseline_blink)

            load_label  = current_result.get('load_label','CALIBRATING')
            crisp       = current_result.get('crisp_output',0.0)
            interval    = current_result.get('interval',(0.0,0.0))
            explanation = current_result.get('explanation',[])
            if frame_count <= WARMUP_FRAMES:
                load_label = f"CALIBRATING ({frame_count}/{WARMUP_FRAMES})"; interval=(0.0,0.0)

            frame = draw_overlay(frame, load_label, crisp, interval, blink_count,
                                 blink_rate, pupil_est, gaze_stab, attention, explanation)
            cv2.imshow("Cognitive Load Monitor | Press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release(); cv2.destroyAllWindows()
    print(f"\n  Done. Blinks:{blink_count}  Frames:{frame_count}  Time:{time.time()-start_time:.1f}s\n")


# ── OLD API (mediapipe < 0.10) ──────────────────────────────

def run_with_old_api():
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    system         = CognitiveLoadFuzzySystem()
    pupil_buf      = collections.deque(maxlen=BUFFER_SIZE)
    blink_buf      = collections.deque(maxlen=BUFFER_SIZE)
    gaze_buf       = collections.deque(maxlen=BUFFER_SIZE)
    iris_history   = collections.deque(maxlen=30)
    baseline_pupil = None
    baseline_blink = None
    blink_count    = 0
    blink_frame_cnt= 0
    frame_count    = 0
    start_time     = time.time()
    current_result = {'load_label':'CALIBRATING','crisp_output':0.0,'interval':(0,0),'explanation':[]}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  ERROR: Cannot open webcam.\n"); sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("  Webcam opened. Calibrating 3 sec... Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        res   = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_count += 1

        pupil_est=0.0; gaze_stab=1.0; blink_rate=0.0; attention="No Face"

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            pupil_est, blink_rate, gaze_stab, attention, blink_frame_cnt, blink_count = \
                process_landmarks(lm, frame, w, h, pupil_buf, blink_buf, gaze_buf,
                                  iris_history, blink_frame_cnt, blink_count, start_time)

            if frame_count == WARMUP_FRAMES:
                baseline_pupil = np.mean(list(pupil_buf)) if pupil_buf else 10.0
                baseline_blink = np.mean(list(blink_buf)) if blink_buf else 15.0
                print(f"  Baseline — pupil:{baseline_pupil:.1f}px  blink:{baseline_blink:.1f}/min")
            elif frame_count > WARMUP_FRAMES and frame_count % 10 == 0 and baseline_pupil:
                current_result = run_inference(system, pupil_buf, blink_buf, gaze_buf, baseline_pupil, baseline_blink)

        load_label  = current_result.get('load_label','CALIBRATING')
        crisp       = current_result.get('crisp_output',0.0)
        interval    = current_result.get('interval',(0.0,0.0))
        explanation = current_result.get('explanation',[])
        if frame_count <= WARMUP_FRAMES:
            load_label = f"CALIBRATING ({frame_count}/{WARMUP_FRAMES})"; interval=(0.0,0.0)

        frame = draw_overlay(frame, load_label, crisp, interval, blink_count,
                             blink_rate, pupil_est, gaze_stab, attention, explanation)
        cv2.imshow("Cognitive Load Monitor | Press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release(); cv2.destroyAllWindows()
    print(f"\n  Done. Blinks:{blink_count}  Frames:{frame_count}  Time:{time.time()-start_time:.1f}s\n")


# ── ENTRY POINT ────────────────────────────────────────────

def run_realtime():
    if not MEDIAPIPE_AVAILABLE:
        print("\n  ERROR: mediapipe not installed.")
        print("  Run: pip install mediapipe opencv-python\n")
        sys.exit(1)

    print("="*55)
    print("  REAL-TIME COGNITIVE LOAD DETECTION")
    print(f"  Using {'new' if USE_NEW_API else 'old'} mediapipe API")
    print("  Opening webcam...")
    print("="*55)

    if USE_NEW_API:
        run_with_new_api()
    else:
        run_with_old_api()


if __name__ == "__main__":
    run_realtime()
