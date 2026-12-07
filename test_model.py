"""Live camera and MobileNetV4-Conv-Medium inference, shared by both entry points."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Empty
from threading import Event
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from robomaster import robot

ROI_FRACTION, ROI_OFFSET_Y = 0.35, 70
INFERENCE_FPS = 5.0
CONFIRM_WINDOW, CONFIRM_VOTES = 10, 8
MODEL = Path(__file__).resolve().with_name("rust_model.onnx")
CLASSES = ("Heavy Rust", "No Rust", "Slight Rust")
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
GREEN = (0, 255, 0)
CLASS_COLORS = {"No Rust": GREEN, "Slight Rust": (0, 255, 255), "Heavy Rust": (0, 0, 255)}
COLUMNS = (12, 285, 485)

def draw_text(canvas, text, x, y, color):
    degree = text.endswith("°")
    text = text[:-1] if degree else text
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    if degree:  # The OpenCV Hershey font only renders ASCII.
        (width, height), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.circle(canvas, (x + width + 4, y - height + 3), 2, color, thickness, cv2.LINE_AA)

def load_predictor():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def predict(roi):
        rgb = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        crop = rgb.resize((256, 256), Image.Resampling.BILINEAR).crop((16, 16, 240, 240))
        data = (np.asarray(crop, dtype=np.float32) / 255 - MEAN) / STD
        scores = session.run(None, {name: np.ascontiguousarray(data.transpose(2, 0, 1)[None])})[0][0]
        if not np.isfinite(scores).all():
            raise RuntimeError("Invalid model scores.")
        i = scores.argmax()
        confidence = 1 / np.exp(scores - scores[i]).sum()
        return CLASSES[i], float(confidence)
    return predict

def display(camera, view, pool, predict, movement):
    window = "RoboMaster Rust Inspection" if movement else "RoboMaster Camera Test"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    next_inference = monotonic()
    last_frame = next_inference
    future = None
    interval = 1 / INFERENCE_FPS
    canvas = None
    predictions = deque(maxlen=CONFIRM_WINDOW)
    mean_confidence = 0.0
    while not view.quit.is_set():
        try:
            frame = camera.read_cv2_image(timeout=0.06, strategy="newest")
        except Empty:
            frame = None
        if frame is not None and frame.size:
            now = monotonic()
            h, w = frame.shape[:2]
            side = max(1, min(h, w, round(h * ROI_FRACTION)))
            x, y = (w-side)//2, min(h-side, max(0, (h-side)//2 + ROI_OFFSET_Y))
            view.frame_time = now
            last_frame = now
            if future and future.done():
                label, confidence = future.result()
                predictions.append((last_submit, label, confidence))
                confirmed = (-1, None)
                if len(predictions) == CONFIRM_WINDOW:
                    winner, votes = Counter(label for _, label, _ in predictions).most_common(1)[0]
                    if votes >= CONFIRM_VOTES:
                        confirmed = predictions[0][0], winner
                        mean_confidence = sum(score for _, label, score in predictions if label == winner) / votes
                view.confirmed = confirmed
                future = None
            if future is None and now >= max(next_inference, view.confirm_after):
                # Copy only the clean ROI. The worker never holds a full camera frame.
                future = pool.submit(predict, frame[y:y+side, x:x+side].copy())
                last_submit = now
                # Keep the 5 Hz clock across display jitter; skip missed slots after a gap.
                next_inference = (now if now - next_inference >= interval else next_inference) + interval
            canvas = cv2.convertScaleAbs(frame, dst=canvas, alpha=0.45)
            canvas[y:y+side, x:x+side] = frame[y:y+side, x:x+side]
            cv2.rectangle(canvas, (x, y), (x+side-1, y+side-1), GREEN, 2, cv2.LINE_AA)
            since, label = view.confirmed
            detection, color = ("Detection: Confirming...",), GREEN
            if label and since >= view.confirm_after:
                detection = f"Detection: {label}", f"Confidence: {mean_confidence:.1%}"
                color = CLASS_COLORS[label]
            telemetry = movement.overlay() if movement else (
                ("Status: Camera test",), ("ToF: --", "Ref: --", "Error: --"),
                ("IMU: --", "Ref: --", "Error: --"), ("Direction: Stopped", "Speed: 0.00 m/s"))
            for row, cells in enumerate((detection, *telemetry)):
                for column, text in zip(COLUMNS, cells):
                    draw_text(canvas, text, column, 28 + row*26, color if row == 0 else GREEN)
            cv2.imshow(window, canvas)
        elif monotonic() - last_frame > 5:
            raise RuntimeError("Camera stopped delivering frames.")
        key = cv2.waitKeyEx(1)
        if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return
        if movement and key == ord(" "):
            movement.ready.set()

def run(start_inspection=None):
    """Without a movement routine, only the camera and classifier are started."""
    try:
        cv2.setNumThreads(1)
        predict = load_predictor()
        view = SimpleNamespace(quit=Event(), frame_time=None, confirm_after=float("inf") if start_inspection else 0,
                               confirmed=(-1, None))
        with ExitStack() as devices, ThreadPoolExecutor(max_workers=3 if start_inspection else 1) as pool:
            ep = robot.Robot()
            devices.callback(ep.close)
            if not ep.initialize(conn_type="ap") or not ep.get_version():
                raise RuntimeError("Join the RoboMaster direct Wi-Fi network.")
            movement = None
            try:
                movement = start_inspection(ep, view, devices, pool) if start_inspection else None
                camera = ep.camera
                devices.callback(cv2.destroyAllWindows)
                devices.callback(camera.stop_video_stream)
                if not camera.start_video_stream(display=False, resolution="720p"):
                    raise RuntimeError("Could not start the 720p camera.")
                display(camera, view, pool, predict, movement)
            finally:
                view.quit.set()
                if movement:
                    movement.signals.put(None)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"Stopped: {error}")
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(run())
