[![Integration tests](https://github.com/ramyy101/StudyGuard/actions/workflows/console.yml/badge.svg)](https://github.com/ramyy101/StudyGuard/actions/workflows/console.yml)

# StudyGuard

StudyGuard is an offline tool that helps invigilators record attendance and review activity in exam halls.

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

Frames are not written to disk. Student IDs, attendance and observations remain readable by database operators. Restrict access and use encrypted storage.

## Enrollment key and upgrades

Set SG_ENROLLMENT_KEY before launching the console. For a new installation generate one random key with `python -c "import secrets; print(secrets.token_hex(32))"` on a trusted device. Save it in a secret manager separately from the database and keep a protected recovery copy. Losing the key prevents recovery. Never commit it or regenerate it at startup.

Names and face vectors are encrypted together with AES-256-GCM and bound to the student ID. For an existing installation stop the console, back up the database securely and run `python roster.py --migrate` once with the intended key. Verify a test roster before retiring plaintext backups under your retention policy. The command verifies protected rows and rolls back on error. The application refuses legacy plaintext automatically. Reverting to an old build requires restoring the matching old backup.
