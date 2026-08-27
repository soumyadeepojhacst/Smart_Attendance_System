# Smart Attendance System

A Django-based attendance tracking system that uses real-time face recognition (via OpenCV, DeepFace, and dlib/face_recognition) to automatically mark student attendance through a webcam, with email confirmation, CSV export, and an admin dashboard for management.

## Features

- Student registration with webcam face capture and photo quality checks (lighting, clarity, face angle)
- Real-time multi-face attendance marking using DeepFace (ArcFace model) with per-student cooldown to prevent duplicate marks
- Automatic email confirmation sent to students when attendance is marked
- Admin dashboard: student list, add/update/delete students, re-capture face photos
- Attendance summary view (present/absent breakdown for the day)
- CSV export — both today's attendance and a custom date range
- Face-recognition model comparison tool (ArcFace vs Facenet vs VGG-Face vs OpenFace) with accuracy/speed charts

## Tech Stack

- **Backend:** Django 5.2.7
- **Face Recognition:** DeepFace, face_recognition, dlib, OpenCV
- **ML/Data:** TensorFlow, Keras, NumPy, Pandas, Matplotlib, Seaborn
- **Database:** SQLite (default, included)

## Prerequisites

- **Windows** (this project uses OpenCV GUI windows for the camera capture flow — not designed for headless/Linux servers as-is)
- **Python 3.12** — this is important. Some pinned dependencies (numpy 1.26.4, tensorflow 2.16.1, dlib) do not have prebuilt wheels for newer Python versions (3.13/3.14) and will fail to install.
- A working **webcam**
- **Microsoft Visual C++ Redistributable (x64)** — required at runtime for dlib's compiled components. Download: https://aka.ms/vs/17/release/vc_redist.x64.exe

## Setup

### 1. Install Python 3.12

Download from [python.org](https://www.python.org/downloads/) — check **"Add python.exe to PATH"** during install. If you already have a different Python version, you can install 3.12 alongside it and select it explicitly in the next step.

### 2. Clone the repo and create a virtual environment

```powershell
git clone <your-repo-url>
cd <repo-folder>
py -3.12 -m venv venv
venv\Scripts\activate
```

If PowerShell blocks the activation script, run this once (per machine):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 3. Install dependencies

`dlib` doesn't have a prebuilt Windows wheel and normally requires Visual Studio + CMake to compile. To avoid that, this project uses the precompiled **`dlib-bin`** package instead:

```powershell
pip install dlib-bin
pip install -r requirements.txt --no-deps
```

The `--no-deps` flag is required — otherwise pip will try to resolve `face-recognition`'s internal dependency on a package literally named `dlib` and attempt to compile it from source, which will fail without Visual Studio Build Tools.

### 4. Install the Visual C++ Redistributable

Download and run: https://aka.ms/vs/17/release/vc_redist.x64.exe

Without this, importing `dlib` will fail with a `DLL load failed` error even though the package installed successfully.

### 5. Configure email credentials

`smart_attendance/settings.py` sends attendance confirmation emails via Gmail SMTP. **Do not hardcode real credentials in settings.py, especially in a public repo.** Instead, set them as environment variables and load them like this:

```python
import os
EMAIL_HOST_USER = os.environ.get('EMAIL_HOST_USER')
EMAIL_HOST_PASSWORD = os.environ.get('EMAIL_HOST_PASSWORD')
```

Then, before running the server:

```powershell
$env:EMAIL_HOST_USER="your-email@gmail.com"
$env:EMAIL_HOST_PASSWORD="your-16-char-app-password"
```

Use a [Gmail App Password](https://myaccount.google.com/apppasswords), never your real account password.

### 6. Apply migrations and create an admin user

```powershell
python manage.py migrate
python manage.py createsuperuser
```

### 7. Run the server

```powershell
python manage.py runserver
```

Visit `http://127.0.0.1:8000/` in your browser.

## Usage Notes

- **Taking attendance** (`/attendance/`) opens a native OpenCV camera window, not a browser-based one. The Django request stays open (and your browser tab will appear to "load") for as long as that window is open. Press **ESC** in the camera window to stop and return to the attendance summary.
- The first time face recognition runs, DeepFace downloads model weight files (ArcFace, etc.) automatically — this can take a while depending on your connection. Subsequent runs are much faster.
- Per-frame face matching is CPU-intensive; expect the camera feed to run slower than a typical webcam preview, especially with multiple faces in frame.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `pip install` fails building numpy/dlib from source | Wrong Python version (3.13/3.14) | Reinstall using Python 3.12 |
| `Failed to build dlib` — "You must use Visual Studio..." | No C++ compiler | Use `dlib-bin` instead of `dlib` |
| `ImportError: DLL load failed while importing _dlib_pybind11` | Missing VC++ runtime | Install the VC++ Redistributable (link above) |
| Camera window shows "Not Responding" | Normal — heavy per-frame DeepFace processing blocks the UI thread briefly | Wait; check console/Task Manager for CPU activity before assuming it's frozen |
| Emails not sending | Bad/missing Gmail App Password | Regenerate an App Password and set it via environment variables |

## Project Structure

```
smart_attendance/       # Django project settings, URLs, WSGI/ASGI
attendance/             # Main app: models, views, urls, admin
  models.py             # Student, Attendance models
  views.py              # All views: auth, registration, attendance, CSV export
  utils.py              # Email notification helper
manage.py
requirements.txt
db.sqlite3              # Default SQLite database
```

## Security Note

This project stores face encodings and student contact info (email, phone). If deploying beyond local/personal use, review Django's [deployment checklist](https://docs.djangoproject.com/en/5.2/howto/deployment/checklist/) — in particular: set `DEBUG = False`, restrict `ALLOWED_HOSTS`, rotate `SECRET_KEY`, and never commit real credentials to version control.