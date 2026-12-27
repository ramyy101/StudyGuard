# StudyGuard

Offline Tkinter desktop application for supervised exam-room attendance and review. A local MySQL roster limits face comparisons to the active exam. The console records first-seen time and candidate observations, with a review queue and counts by exam. It makes no disciplinary decisions.

## Preview

Exam setup from a recorded session with identifiers masked.

<img src="docs/media/Screen-0.png" width="860" alt="Screen-0">

[Watch the demo](docs/media/Exam-setup.mp4) · [Hall selection](docs/media/Screen-7.7.png)

## Setup

Use a dedicated workstation and Python 3.10 or 3.11 with Tk, a C++ build toolchain and a webcam. Create a virtual environment and run `python -m pip install -r requirements.txt`. Create a local MySQL 8 database called studyguard, apply schema.sql and provide SG_USER and SG_PASSWORD through the environment for a dedicated account with SELECT, INSERT and UPDATE on that database only.

Place trusted, licensed model files locally before starting. The expected layout is:

- weights/yolov8n.pt (COCO, including person and cell phone)
- weights/models/buffalo_l/det_10g.onnx
- weights/models/buffalo_l/w600k_r50.onnx
- weights/models/buffalo_l/1k3d68.onnx

SG_WEIGHTS overrides the weights directory. SG_CAMERA selects a camera index, default 0. Respect the model providers' licensing terms, including restrictions on pretrained research weights. Verify model provenance before loading. Disconnect the workstation from external networks for offline use.

Run `python app.py`. Register a hall, an exam, and a test student using an authorized single-face image. Assign the ID to the exam. Click Start, then Stop to release the camera. Select a row and use Reviewed or Dismissed. Attendance requires three consecutive matches.

## Evaluation and privacy

Run `python -m unittest -v` to test matching margins, timing and geometry. Use consenting volunteers in a controlled test before considering any deployment. The gaze signal estimates dark-pixel displacement around eye landmarks. Head angles, proximity, rapid motion and phone boxes are heuristics. Lighting, camera position, glasses and occlusion can produce errors. The initial thresholds are uncalibrated. Check identities and every observation manually. A missed match does not establish absence.

Frames are not written to disk. Embeddings, names, attendance and observations are sensitive and are stored in the database without application-level encryption. Keep access restricted, use encrypted storage and remove test records after review. Never commit model weights, student records, images or database exports.
