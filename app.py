
import os
import threading
import uuid

import cv2
from flask import (
    Flask,
    render_template,
    Response,
    request,
    redirect,
    url_for,
    send_from_directory,
    flash,
    jsonify
)
from werkzeug.utils import secure_filename
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

ALLOWED_EXT = {"mp4", "avi", "mov", "mkv"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_LABELS = {
    "bottle": "Plastic",
    "cup": "Plastic",
    "banana": "Organic",
    "apple": "Organic",
    "orange": "Organic",
    "carrot": "Organic",
    "broccoli": "Organic",
    "pizza": "Organic",
    "donut": "Organic",
    "book": "Paper",
    "scissors": "Metal",
    "toothbrush": "Plastic"
}

app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "development-key-change-before-deployment"
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

model = YOLO(MODEL_PATH)

detected_objects = set()
object_lock = threading.Lock()

stream_control = {
    "running": False,
    "source": None,
    "capture": None,
    "lock": threading.Lock()
}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[-1].lower() in ALLOWED_EXT
    )


def gen_frames(source):
    global detected_objects

    if source == "live":
        cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Failed to open video source:", source)
        cap.release()
        return

    with stream_control["lock"]:
        if not stream_control["running"]:
            cap.release()
            return

        stream_control["capture"] = cap

    try:
        while True:
            with stream_control["lock"]:
                running = stream_control["running"]

            if not running:
                break

            ret, frame = cap.read()

            if not ret:
                break

            results = model.predict(
                frame,
                verbose=False,
                imgsz=640
            )[0]

            if results.boxes is not None:
                for box, cls, conf in zip(
                    results.boxes.xyxy,
                    results.boxes.cls,
                    results.boxes.conf
                ):
                    class_id = int(cls)
                    label = model.names[class_id]

                    if label in ALLOWED_LABELS:
                        waste_type = ALLOWED_LABELS[label]
                        confidence = float(conf)

                        with object_lock:
                            detected_objects.add(label)

                        x1, y1, x2, y2 = map(int, box)

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        text = f"{label} ({waste_type}) {confidence:.2f}"

                        cv2.putText(
                            frame,
                            text,
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2
                        )

            success, jpeg = cv2.imencode(".jpg", frame)

            if not success:
                continue

            frame_bytes = jpeg.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )

    finally:
        with stream_control["lock"]:
            if stream_control["capture"] is cap:
                stream_control["capture"] = None

            stream_control["running"] = False
            cap.release()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/theory")
def theory():
    return render_template("theory.html")


@app.route("/detection")
def detection_menu():
    return render_template("detection_menu.html")


@app.route("/upload_detect", methods=["GET", "POST"])
def upload_detect():
    if request.method == "POST":
        if "video_file" not in request.files:
            flash("No file part")
            return redirect(request.url)

        file = request.files["video_file"]

        if file.filename == "":
            flash("No selected file")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            original_name = secure_filename(file.filename)

            filename = uuid.uuid4().hex[:12] + "_" + original_name

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            file.save(filepath)

            return redirect(
                url_for("play_uploaded", filename=filename)
            )

        flash("Invalid file type")
        return redirect(request.url)

    return render_template("upload_detect.html")


@app.route("/play_uploaded/<filename>")
def play_uploaded(filename):
    filename = secure_filename(filename)

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    if not os.path.isfile(filepath):
        flash("Uploaded file not found")
        return redirect(url_for("upload_detect"))

    return render_template(
        "play_uploaded.html",
        filename=filename
    )


@app.route("/live_detect")
def live_detect():
    return render_template("live_detect.html")


@app.route("/start_stream", methods=["POST"])
def start_stream():
    src_type = request.form.get("source", "live")
    filename = request.form.get("filename", "")

    if src_type == "uploaded":
        filename = secure_filename(filename)

        if not filename or not allowed_file(filename):
            return jsonify({
                "ok": False,
                "error": "Invalid video filename"
            }), 400

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        if not os.path.isfile(filepath):
            return jsonify({
                "ok": False,
                "error": "Uploaded video not found"
            }), 404

        source = filepath
    else:
        source = "live"

    with stream_control["lock"]:
        if stream_control["running"]:
            return jsonify({
                "ok": False,
                "error": "A stream is already running"
            }), 409

        stream_control["running"] = True
        stream_control["source"] = source

    with object_lock:
        detected_objects.clear()

    return jsonify({"ok": True})


@app.route("/stop_stream", methods=["POST"])
def stop_stream():
    with stream_control["lock"]:
        stream_control["running"] = False

    return jsonify({"ok": True})


@app.route("/video_feed")
def video_feed():
    source = request.args.get("source", "live")
    filename = request.args.get("filename", "")

    if source == "uploaded":
        filename = secure_filename(filename)

        if not filename or not allowed_file(filename):
            return "Invalid video filename", 400

        file_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        if not os.path.isfile(file_path):
            return "Uploaded video not found", 404

        source_arg = file_path
    else:
        source_arg = "live"

    return Response(
        gen_frames(source_arg),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/detected_objects")
def get_detected_objects():
    with object_lock:
        objects = sorted(detected_objects)

    return jsonify(objects)


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False
    )
