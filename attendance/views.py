import cv2
import os
import datetime
from deepface import DeepFace
import numpy as np
import face_recognition
from django.shortcuts import render, redirect, get_object_or_404
from django.conf import settings
from PIL import Image
from django.core.files.base import ContentFile
import base64
from django.contrib import messages
from django.core.files.storage import default_storage
from django.utils.text import slugify
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib.auth.models import User
from django.http import HttpResponseForbidden

from .models import Student, Attendance
from .utils import send_attendance_email

from django.views.decorators.csrf import csrf_protect
from django.views.decorators.cache import never_cache

import time
import shutil

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Important for Django
import matplotlib.pyplot as plt
import seaborn as sns


def home(request):
    return render(request, 'home.html')

# Helper function to check if user is admin
def is_admin(user):
    return user.is_authenticated and user.is_staff

# Student login view
def student_login(request):
    login_error = None

    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')

        try:
            student = Student.objects.get(roll_no=username, phone=password)

            user = authenticate(request, username=username, password=password)
            if user is None:
                from django.contrib.auth.models import User
                user, created = User.objects.get_or_create(
                    username=username,
                    defaults={'password': password}
                )
                if created:
                    user.set_password(password)
                    user.save()

            login(request, user)
            return redirect('student_dashboard')

        except Student.DoesNotExist:
            login_error = 'Invalid roll number or phone number'

    return render(request, 'student_login.html', {'login_error': login_error})

# Admin login view
def admin_login(request):
    login_error = None

    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)

        if user is not None and user.is_staff:
            login(request, user)
            return redirect('admin_dashboard')
        else:
            login_error = 'Invalid admin credentials'

    return render(request, 'admin_login.html', {'login_error': login_error})

# Logout view
def user_logout(request):
    logout(request)
    return redirect('home')

# Student Dashboard
@login_required
def student_dashboard(request):
    if request.user.is_staff:
        return HttpResponseForbidden("Admins cannot access student dashboard")

    try:
        student = Student.objects.get(roll_no=request.user.username)
        attendance_records = Attendance.objects.filter(student=student).order_by('-date', '-time')
        today = datetime.date.today()
        today_attendance = Attendance.objects.filter(student=student, date=today).first()

        context = {
            'student': student,
            'attendance_records': attendance_records,
            'today_attendance': today_attendance,
            'total_attendance': attendance_records.count(),
            'present_count': attendance_records.filter(status='Present').count(),
        }
        return render(request, 'student_dashboard.html', context)
    except Student.DoesNotExist:
        messages.error(request, 'Student profile not found')
        return redirect('home')

# Admin Dashboard
@login_required
@user_passes_test(is_admin)
def admin_dashboard(request):
    total_students = Student.objects.count()
    today = datetime.date.today()
    today_attendance = Attendance.objects.filter(date=today).count()

    context = {
        'total_students': total_students,
        'today_attendance': today_attendance,
    }
    return render(request, 'admin_dashboard.html', context)


# -------------------------------
# Register Student with Face Capture
# -------------------------------
@login_required
@user_passes_test(is_admin)
def register_student(request):
    if request.method == 'POST':
        roll_no = request.POST.get('roll_no')
        name = request.POST.get('name')
        email = request.POST.get('email')
        department = request.POST.get('department')
        year = request.POST.get('year')
        semester = request.POST.get('semester')
        phone = request.POST.get('phone').replace(" ", "")

        try:
            if Student.objects.filter(roll_no=roll_no).exists():
                messages.error(request, f"Roll number {roll_no} already exists!")
                return render(request, 'register_student.html')
            if Student.objects.filter(email=email).exists():
                messages.error(request, f"Email {email} already exists!")
                return render(request, 'register_student.html')
            if Student.objects.filter(phone=phone).exists():
                messages.error(request, f"Phone number {phone} already exists!")
                return render(request, 'register_student.html')
        except Exception as e:
            messages.error(request, f"Error checking existing records: {str(e)}")
            return render(request, 'register_student.html')

        temp_dir = os.path.join(settings.MEDIA_ROOT, 'temp')
        os.makedirs(temp_dir, exist_ok=True)
        # FIX 5: Always use roll_no (not name) in temp filename to stay consistent
        temp_filename = f"{roll_no}_{phone}_temp.jpg"
        temp_path = os.path.join(temp_dir, temp_filename)

        cam = cv2.VideoCapture(0)
        cv2.namedWindow("Capture Face - Press 'C' to Capture")
        captured = False
        quality_report = None

        while True:
            ret, frame = cam.read()
            if not ret:
                break

            cv2.putText(frame, "Press 'C' to Capture or 'ESC' to Cancel",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Capture Face - Press 'C' to Capture", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                cv2.imwrite(temp_path, frame)
                quality_report = check_photo_quality(temp_path)
                print(f"📊 Quality report for registration: {quality_report}")

                if not quality_report:
                    quality_report = {
                        'face_detected': False, 'face_clear': False,
                        'lighting_good': False, 'front_facing': False,
                        'brightness_score': 0, 'contrast_score': 0,
                        'face_confidence': 0, 'issues': ['Quality check failed'],
                        'passed': False
                    }
                else:
                    for field in ['face_detected', 'face_clear', 'lighting_good',
                                  'front_facing', 'brightness_score', 'face_confidence',
                                  'issues', 'passed']:
                        if field not in quality_report:
                            quality_report[field] = False if field != 'issues' else []

                if not quality_report['face_detected']:
                    error_frame = frame.copy()
                    cv2.putText(error_frame, "NO FACE DETECTED!", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    cv2.putText(error_frame, "Please try again with better lighting", (30, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow("Capture Face - Press 'C' to Capture", error_frame)
                    while True:
                        retry_key = cv2.waitKey(1) & 0xFF
                        if retry_key == ord('c'):
                            break
                        elif retry_key == 27:
                            cam.release()
                            cv2.destroyAllWindows()
                            return render(request, 'register_student.html', {'error': 'Capture cancelled.'})
                    continue

                captured = True
                break
            elif key == 27:
                cam.release()
                cv2.destroyAllWindows()
                return render(request, 'register_student.html', {'error': 'Capture cancelled.'})

        cam.release()
        cv2.destroyAllWindows()

        if not captured:
            return render(request, 'register_student.html', {'error': 'No photo was captured.'})

        return render(request, 'confirm_photo.html', {
            'roll_no': roll_no,
            'name': name,
            'email': email,
            'department': department,
            'year': year,
            'semester': semester,
            'phone': phone,
            'temp_image': f"temp/{temp_filename}",
            'MEDIA_URL': settings.MEDIA_URL,
            'quality_report': quality_report,
        })

    return render(request, 'register_student.html')


def recapture_temp_photo(request):
    if request.method == 'POST':
        roll_no = request.POST.get('roll_no')
        name = request.POST.get('name')
        email = request.POST.get('email')
        department = request.POST.get('department')
        year = request.POST.get('year')
        semester = request.POST.get('semester')
        phone = request.POST.get('phone').replace(" ", "")

        temp_dir = os.path.join(settings.MEDIA_ROOT, 'temp')
        os.makedirs(temp_dir, exist_ok=True)
        # FIX 5: Use roll_no (not name) in temp filename - consistent with save_registered_student
        temp_filename = f"{roll_no}_{phone}_temp.jpg"
        temp_path = os.path.join(temp_dir, temp_filename)

        cam = cv2.VideoCapture(0)
        cv2.namedWindow("Recapture Face")
        captured = False
        quality_report = None

        while True:
            ret, frame = cam.read()
            if not ret:
                break

            cv2.putText(frame, "Press 'C' to Capture or 'ESC' to Cancel",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Recapture Face", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                cv2.imwrite(temp_path, frame)
                quality_report = check_photo_quality(temp_path)
                captured = True
                break
            elif key == 27:
                cam.release()
                cv2.destroyAllWindows()
                return render(request, 'confirm_photo.html', {
                    'roll_no': roll_no, 'name': name, 'email': email,
                    'department': department, 'year': year, 'semester': semester,
                    'phone': phone,
                    'temp_image': f"temp/{temp_filename}",
                    'MEDIA_URL': settings.MEDIA_URL,
                    'quality_report': quality_report,
                })

        cam.release()
        cv2.destroyAllWindows()

        return render(request, 'confirm_photo.html', {
            'roll_no': roll_no, 'name': name, 'email': email,
            'department': department, 'year': year, 'semester': semester,
            'phone': phone,
            'temp_image': f"temp/{temp_filename}",
            'MEDIA_URL': settings.MEDIA_URL,
            'quality_report': quality_report,
        })


def save_registered_student(request):
    if request.method == 'POST':
        roll_no = request.POST.get('roll_no')
        name = request.POST.get('name')
        email = request.POST.get('email')
        department = request.POST.get('department')
        year = request.POST.get('year')
        semester = request.POST.get('semester')
        phone = request.POST.get('phone').replace(" ", "")
        temp_image = request.POST.get('temp_image')

        faces_dir = os.path.join(settings.MEDIA_ROOT, 'faces')
        os.makedirs(faces_dir, exist_ok=True)

        final_filename = f"{roll_no}_{phone}.jpg"
        temp_path = os.path.join(settings.MEDIA_ROOT, temp_image)
        final_path = os.path.join(faces_dir, final_filename)

        try:
            if os.path.exists(temp_path):
                os.replace(temp_path, final_path)

            # FIX 2: Delete stale DeepFace embeddings cache so the new face is indexed fresh
            _delete_deepface_cache()

            Student.objects.create(
                roll_no=roll_no, name=name, email=email,
                department=department, year=year, semester=semester,
                phone=phone, photo=f"faces/{final_filename}"
            )

            return render(request, 'success.html', {
                'message': f"{name}'s registration completed!",
                'image_url': f"{settings.MEDIA_URL}faces/{final_filename}"
            })

        except Exception as e:
            if os.path.exists(final_path):
                os.replace(final_path, temp_path)
            messages.error(request, f"Error saving student: {str(e)}")
            return render(request, 'register_student.html')

    return redirect('register_student')


# -------------------------------
# Take Attendance Using Face Recognition (Multi-Face Support)
# -------------------------------
@login_required
@user_passes_test(is_admin)
def take_attendance(request):
    video = cv2.VideoCapture(0)
    today = datetime.date.today()

    db_path = os.path.join(settings.MEDIA_ROOT, "faces")
    os.makedirs(db_path, exist_ok=True)

    cv2.namedWindow("Attendance Camera")

    DISTANCE_THRESHOLD = 0.50

    # Per-student cooldown to avoid re-marking on every frame
    last_marked = {}   # { student_id: timestamp }
    COOLDOWN_SECONDS = 5

    # Temp dir to save individual cropped face images for DeepFace.find()
    temp_dir = os.path.join(settings.MEDIA_ROOT, "temp_faces")
    os.makedirs(temp_dir, exist_ok=True)

    while True:
        ret, frame = video.read()
        if not ret:
            break

        display_frame = frame.copy()
        real_faces = []

        try:
            # Step 1: Detect all faces in the frame
            faces = DeepFace.extract_faces(
                img_path=frame,
                enforce_detection=False,
                detector_backend='opencv'
            )

            real_faces = [
                f for f in faces
                if f.get('confidence', 0) > 0.5
                and f['facial_area']['w'] > 40
                and f['facial_area']['h'] > 40
            ]

            if real_faces:
                now = time.time()

                # Step 2: Process each detected face independently
                for face_data in real_faces:
                    area = face_data['facial_area']
                    x, y, w, h = area['x'], area['y'], area['w'], area['h']

                    # Pad the crop so DeepFace gets a realistic face region
                    pad = 20
                    x1 = max(0, x - pad)
                    y1 = max(0, y - pad)
                    x2 = min(frame.shape[1], x + w + pad)
                    y2 = min(frame.shape[0], y + h + pad)

                    face_crop = frame[y1:y2, x1:x2]
                    if face_crop.size == 0:
                        continue

                    # Save crop temporarily for DeepFace.find()
                    crop_path = os.path.join(temp_dir, f"face_{x}_{y}.jpg")
                    cv2.imwrite(crop_path, face_crop)

                    label = "Unknown"
                    box_color = (0, 0, 255)

                    try:
                        result = DeepFace.find(
                            img_path=crop_path,
                            db_path=db_path,
                            model_name='ArcFace',
                            enforce_detection=False,
                            distance_metric='cosine',
                            silent=True
                        )

                        if result and len(result) > 0 and len(result[0]) > 0:
                            best_match = result[0].iloc[0]
                            distance = best_match['distance']

                            if distance <= DISTANCE_THRESHOLD:
                                matched_file = os.path.basename(best_match['identity'])
                                filename_no_ext = matched_file.rsplit('.', 1)[0]
                                parts = filename_no_ext.rsplit('_', 1)

                                if len(parts) == 2:
                                    matched_roll_no, matched_phone = parts[0], parts[1]
                                    try:
                                        student = Student.objects.get(
                                            roll_no=matched_roll_no,
                                            phone=matched_phone
                                        )
                                        label = student.name
                                        box_color = (0, 255, 0)

                                        last_time = last_marked.get(student.id, 0)
                                        if now - last_time >= COOLDOWN_SECONDS:
                                            last_marked[student.id] = now
                                            if not Attendance.objects.filter(student=student, date=today).exists():
                                                Attendance.objects.create(student=student, status='Present')
                                                print(f"Marked Present: {student.name} (dist: {distance:.3f})")
                                                send_attendance_email(student)
                                            else:
                                                print(f"Already marked: {student.name}")

                                    except Student.DoesNotExist:
                                        label = "Unknown"
                                        box_color = (0, 0, 255)
                            else:
                                label = f"Low Conf ({distance:.2f})"
                                box_color = (0, 165, 255)

                    except Exception as e:
                        print(f"DeepFace Error (face crop): {e}")
                        label = "Error"
                        box_color = (0, 0, 255)

                    finally:
                        if os.path.exists(crop_path):
                            os.remove(crop_path)

                    # Step 3: Draw bounding box and name label on frame
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)

                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(
                        display_frame,
                        (x1, y1 - label_size[1] - 10),
                        (x1 + label_size[0] + 6, y1),
                        box_color, -1
                    )
                    cv2.putText(
                        display_frame, label,
                        (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                    )

        except Exception as e:
            print("DeepFace Error:", e)

        # HUD: face count and instructions
        face_count = len(real_faces)
        cv2.putText(display_frame, f"Faces detected: {face_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(display_frame, "Press 'ESC' to stop", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Attendance Camera", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            print("Exiting attendance mode...")
            break

    video.release()
    cv2.destroyAllWindows()

    # Clean up temp face crops
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)

    return redirect('attendance_summary')


@login_required
@user_passes_test(is_admin)
def clear_todays_attendance(request):
    if request.method == 'POST':
        today = datetime.date.today()
        deleted_count = Attendance.objects.filter(date=today).delete()[0]
        messages.success(request, f"Cleared {deleted_count} attendance records for today.")
        return redirect('attendance_summary')

    return render(request, 'clear_attendance.html')


# FIX 4: Removed dead code after the return statement
def attendance_summary(request):
    today = datetime.date.today()
    students = Student.objects.all()
    attendance_records = Attendance.objects.filter(date=today)
    present_student_ids = [record.student.id for record in attendance_records]

    attendance_data = []
    for student in students:
        is_present = student.id in present_student_ids
        attendance_data.append({
            'name': student.name,
            'roll_no': student.roll_no,
            'department': student.department,
            'year': student.year,
            'semester': student.semester,
            'phone': student.phone,
            'status': 'Present' if is_present else 'Absent',
        })

    total_students = students.count()
    total_present = len(present_student_ids)
    absent_count = total_students - total_present

    context = {
        'date': today,
        'data': attendance_data,
        'total_students': total_students,
        'total_present': total_present,
        'absent_count': absent_count,
        'present_students': [record.student for record in attendance_records],
        'from_take_attendance': request.GET.get('from_take_attendance', False),
    }

    return render(request, 'attendance_summary.html', context)


@login_required
@user_passes_test(is_admin)
def student_list(request):
    students = Student.objects.all()
    return render(request, 'student_list.html', {'students': students})


@login_required
@user_passes_test(is_admin)
def update_student(request, student_id):
    student = get_object_or_404(Student, id=student_id)

    if request.method == 'POST':
        student.name = request.POST['name']
        student.email = request.POST['email']
        student.department = request.POST['department']
        student.year = request.POST['year']
        student.semester = request.POST['semester']
        student.phone = request.POST['phone'].replace(" ", "")
        student.save()
        return redirect('student_list')

    return render(request, 'update_student.html', {'student': student})


@login_required
@user_passes_test(is_admin)
def delete_student(request, student_id):
    student = get_object_or_404(Student, id=student_id)

    if student.photo and os.path.exists(student.photo.path):
        os.remove(student.photo.path)

    # FIX 2: Delete all DeepFace cache variants on student delete
    _delete_deepface_cache()

    student.delete()
    messages.success(request, f"Deleted {student.name} and related data successfully!")
    return redirect('student_list')


@login_required
@user_passes_test(is_admin)
def recapture_face(request, student_id):
    student = get_object_or_404(Student, id=student_id)

    if request.method == 'GET':
        return render(request, 'recapture_camera.html', {'student': student})

    cam = cv2.VideoCapture(0)
    cv2.namedWindow("Recapture Face")
    captured_image = None

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        cv2.putText(frame, "Press 'C' to Capture, 'ESC' to Cancel",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Recapture Face", frame)

        key = cv2.waitKey(1)
        if key == ord('c'):
            captured_image = frame.copy()
            break
        elif key == 27:
            cam.release()
            cv2.destroyAllWindows()
            return redirect('student_list')

    cam.release()
    cv2.destroyAllWindows()

    if captured_image is None:
        return redirect('student_list')

    temp_dir = os.path.join(settings.MEDIA_ROOT, 'temp')
    os.makedirs(temp_dir, exist_ok=True)
    clean_phone = student.phone.replace(" ", "")
    # FIX 5: Use roll_no in temp filename to match the final faces/roll_no_phone.jpg convention
    temp_filename = f"{student.roll_no}_{clean_phone}_recap_temp.jpg"
    temp_path = os.path.join(temp_dir, temp_filename)
    cv2.imwrite(temp_path, captured_image)

    quality_report = check_photo_quality(temp_path)

    return render(request, 'confirm_recapture.html', {
        'student': student,
        'student_id': student.id,
        'temp_image_url': f"{settings.MEDIA_URL}temp/{temp_filename}",
        'temp_image_path': f"temp/{temp_filename}",
        'quality_report': quality_report,
    })


def save_recaptured_face(request, student_id):
    student = get_object_or_404(Student, id=student_id)
    temp_image = request.POST.get('temp_image')

    if not temp_image:
        return render(request, 'error.html', {'message': 'No image to save.'})

    src = os.path.join(settings.MEDIA_ROOT, temp_image)
    if not os.path.exists(src):
        return render(request, 'error.html', {'message': 'Temporary image not found.'})

    dst_dir = os.path.join(settings.MEDIA_ROOT, 'faces')
    os.makedirs(dst_dir, exist_ok=True)
    clean_phone = student.phone.replace(" ", "")
    # FIX 1 (consistency): final file must be roll_no_phone.jpg
    dst_filename = f"{student.roll_no}_{clean_phone}.jpg"
    dst_path = os.path.join(dst_dir, dst_filename)

    if student.photo and os.path.exists(os.path.join(settings.MEDIA_ROOT, student.photo.name)):
        try:
            os.remove(os.path.join(settings.MEDIA_ROOT, student.photo.name))
        except Exception as e:
            print(f"Warning: Failed to delete old photo: {e}")

    shutil.move(src, dst_path)

    student.photo.name = f"faces/{dst_filename}"
    student.save()

    # FIX 2: Delete stale DeepFace cache after re-capture so new face is used
    _delete_deepface_cache()

    return render(request, 'recaptured_success.html', {'student': student})


# -------------------------------
# Helper: delete DeepFace embedding cache for all models
# -------------------------------
def _delete_deepface_cache():
    """
    FIX 2: DeepFace caches face embeddings in .pkl files inside the faces/ folder.
    These must be deleted whenever faces are added, replaced or removed — otherwise
    DeepFace will keep using the old (stale) embeddings and recognition will be wrong.
    """
    faces_dir = os.path.join(settings.MEDIA_ROOT, "faces")
    deleted = []
    for fname in os.listdir(faces_dir) if os.path.exists(faces_dir) else []:
        if fname.endswith('.pkl'):
            try:
                os.remove(os.path.join(faces_dir, fname))
                deleted.append(fname)
            except Exception as e:
                print(f"Warning: could not delete cache {fname}: {e}")
    if deleted:
        print(f"🧹 Deleted DeepFace cache files: {deleted}")


def check_photo_quality(image_path):
    quality_report = {
        'face_detected': False, 'face_clear': False, 'lighting_good': False,
        'front_facing': False, 'brightness_score': 0, 'contrast_score': 0,
        'face_confidence': 0, 'issues': [], 'passed': False
    }

    try:
        img = cv2.imread(image_path)
        if img is None:
            quality_report['issues'].append("❌ Cannot read image file")
            return quality_report

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        face_detected_deepface = False
        face_detected_facerecognition = False

        try:
            face_objs = DeepFace.extract_faces(
                img_path=image_path, enforce_detection=False, detector_backend='opencv')
            if len(face_objs) > 0:
                face_detected_deepface = True
                face = face_objs[0]
                quality_report['face_confidence'] = face['confidence']
                if face['confidence'] > 0.85:
                    quality_report['face_clear'] = True
                else:
                    quality_report['issues'].append("⚠️ Face not clear - low detection confidence")
        except Exception as e:
            print(f"DeepFace detection failed: {e}")

        try:
            face_locations = face_recognition.face_locations(rgb_img)
            if len(face_locations) > 0:
                face_detected_facerecognition = True
        except Exception as e:
            print(f"face_recognition detection failed: {e}")

        quality_report['face_detected'] = face_detected_deepface or face_detected_facerecognition

        if not quality_report['face_detected']:
            quality_report['issues'].append("❌ No face detected in the image")
            return quality_report

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        quality_report['brightness_score'] = brightness

        if 40 <= brightness <= 220:
            quality_report['lighting_good'] = True
        elif brightness < 40:
            quality_report['issues'].append("❌ Image too dark - improve lighting")
        else:
            quality_report['issues'].append("❌ Image too bright - reduce glare")

        contrast = np.std(gray)
        quality_report['contrast_score'] = contrast
        if contrast < 25:
            quality_report['issues'].append("⚠️ Low contrast - image may be blurry")

        try:
            face_landmarks = face_recognition.face_landmarks(rgb_img)
            if face_landmarks:
                left_eye = face_landmarks[0]['left_eye']
                right_eye = face_landmarks[0]['right_eye']
                left_eye_center = np.mean(left_eye, axis=0)
                right_eye_center = np.mean(right_eye, axis=0)
                eye_slope = abs(left_eye_center[1] - right_eye_center[1])
                if eye_slope < 15:
                    quality_report['front_facing'] = True
                else:
                    quality_report['issues'].append("⚠️ Face not perfectly front-facing")
        except Exception as e:
            print(f"Face landmarks detection failed: {e}")
            quality_report['front_facing'] = True

        required_checks = [
            quality_report['face_detected'],
            quality_report['face_clear'],
            quality_report['lighting_good']
        ]
        if sum(required_checks) >= 2 and quality_report['face_detected']:
            quality_report['passed'] = True
        if quality_report['face_detected'] and len(quality_report['issues']) <= 1:
            quality_report['passed'] = True

    except Exception as e:
        print(f"Quality check error: {e}")
        quality_report['issues'].append(f"❌ Quality check error: {str(e)}")

    return quality_report


def compare_face_models(request):
    if request.method == 'GET':
        test_students = Student.objects.exclude(photo='')[:3]

        if not test_students:
            return render(request, 'model_comparison.html', {
                'error': 'No students with face photos found for testing.'
            })

        models_to_test = ['ArcFace', 'Facenet', 'VGG-Face', 'OpenFace']
        results = []

        for model_name in models_to_test:
            print(f"🔍 Testing model: {model_name}")
            model_results = test_model_accuracy(model_name, test_students)
            results.append(model_results)

        best_model = "No data"
        best_accuracy = 0
        for result in results:
            accuracy = result.get('accuracy', 0)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model = result.get('model', 'Unknown')

        context = {
            'models_tested': models_to_test,
            'results': results,
            'best_model': best_model,
            'best_accuracy': best_accuracy,
            'test_students_count': len(test_students),
        }
        return render(request, 'model_comparison.html', context)

    return render(request, 'model_comparison.html', {'error': 'Invalid request method'})


def test_model_accuracy(model_name, test_students):
    model_results = {
        'model': model_name, 'total_tests': 0, 'correct_matches': 0,
        'incorrect_matches': 0, 'failed_detections': 0,
        'processing_times': [], 'accuracy': 0, 'avg_processing_time': 0
    }
    db_path = os.path.join(settings.MEDIA_ROOT, "faces")

    for student in test_students:
        student_image_path = student.photo.path
        if not os.path.exists(student_image_path):
            print(f"❌ Photo not found: {student_image_path}")
            continue

        try:
            start_time = time.time()
            result = DeepFace.find(
                img_path=student_image_path,
                db_path=db_path,
                model_name=model_name,
                enforce_detection=False,
                distance_metric='cosine',
                silent=True
            )
            processing_time = time.time() - start_time
            model_results['processing_times'].append(processing_time)
            model_results['total_tests'] += 1

            if result and len(result) > 0 and len(result[0]) > 0:
                best_match = result[0].iloc[0]
                matched_filename = os.path.basename(best_match['identity'])

                # FIX 1: Match against roll_no_phone.jpg pattern
                expected_phone = student.phone.replace(" ", "")
                expected_pattern = f"{student.roll_no}_{expected_phone}.jpg"

                if expected_pattern in matched_filename:
                    model_results['correct_matches'] += 1
                    print(f"✅ {model_name}: Correct match for {student.name}")
                else:
                    model_results['incorrect_matches'] += 1
                    print(f"❌ {model_name}: Incorrect match for {student.name}")
            else:
                model_results['failed_detections'] += 1

        except Exception as e:
            print(f"🚨 {model_name}: Error - {str(e)}")
            model_results['failed_detections'] += 1
            model_results['total_tests'] += 1

    if model_results['total_tests'] > 0:
        model_results['accuracy'] = (
            model_results['correct_matches'] / model_results['total_tests']) * 100
        if model_results['processing_times']:
            model_results['avg_processing_time'] = (
                sum(model_results['processing_times']) / len(model_results['processing_times']))

    return model_results


def create_comparison_report(results):
    comparison_data = []
    for result in results:
        if result['total_tests'] > 0:
            comparison_data.append({
                'Model': result['model'],
                'Accuracy (%)': round(result['accuracy'], 2),
                'Avg Processing Time (s)': round(result['avg_processing_time'], 3),
                'Correct Matches': result['correct_matches'],
                'Incorrect Matches': result['incorrect_matches'],
                'Failed Detections': result['failed_detections'],
                'Total Tests': result['total_tests']
            })
    if comparison_data:
        return pd.DataFrame(comparison_data)
    return pd.DataFrame(columns=['Model', 'Accuracy (%)', 'Avg Processing Time (s)',
                                  'Correct Matches', 'Incorrect Matches',
                                  'Failed Detections', 'Total Tests'])


def generate_comparison_charts(comparison_df):
    charts_dir = os.path.join(settings.MEDIA_ROOT, 'comparison_charts')
    os.makedirs(charts_dir, exist_ok=True)

    try:
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Model', y='Accuracy (%)', data=comparison_df, palette='viridis')
        plt.title('Face Recognition Models - Accuracy Comparison')
        plt.ylim(0, 100)
        plt.ylabel('Accuracy (%)')
        plt.savefig(os.path.join(charts_dir, 'accuracy_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()

        plt.figure(figsize=(10, 6))
        sns.barplot(x='Model', y='Avg Processing Time (s)', data=comparison_df, palette='coolwarm')
        plt.title('Face Recognition Models - Processing Time Comparison')
        plt.ylabel('Time (seconds)')
        plt.savefig(os.path.join(charts_dir, 'processing_time_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print("✅ Comparison charts generated successfully")

    except Exception as e:
        print(f"⚠️ Could not generate charts: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# CSV Download Views
# ─────────────────────────────────────────────────────────────────────────────
import csv
from django.http import HttpResponse


@login_required
@user_passes_test(is_admin)
def download_attendance_today_csv(request):
    """
    Download today's attendance as a CSV file.
    Columns: Roll No, Name, Department, Year, Semester, Phone, Status, Date, Time
    """
    today = datetime.date.today()
    students = Student.objects.all()
    attendance_records = Attendance.objects.filter(date=today).select_related('student')

    # Build a quick lookup: student_id → attendance record
    present_map = {rec.student.id: rec for rec in attendance_records}

    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = f'attachment; filename="attendance_{today}.csv"'

    writer = csv.writer(response)

    # Header row
    writer.writerow([
        'Roll No', 'Name', 'Department', 'Year',
        'Semester', 'Phone', 'Status', 'Date', 'Time'
    ])

    # One row per student
    for student in students:
        rec = present_map.get(student.id)
        if rec:
            status = 'Present'
            date_val = rec.date
            time_val = rec.time.strftime('%H:%M:%S')
        else:
            status = 'Absent'
            date_val = today
            time_val = '-'

        writer.writerow([
            student.roll_no,
            student.name,
            student.department,
            student.year,
            student.semester,
            student.phone,
            status,
            date_val,
            time_val,
        ])

    return response


@login_required
@user_passes_test(is_admin)
def download_attendance_range_csv(request):
    """
    Download attendance for a date range as CSV.
    Expects GET params: ?start=YYYY-MM-DD&end=YYYY-MM-DD
    Each row = one student × one date (present or absent).
    """
    start_str = request.GET.get('start')
    end_str = request.GET.get('end')

    today = datetime.date.today()

    # Parse dates with fallback
    try:
        start_date = datetime.date.fromisoformat(start_str) if start_str else today
    except ValueError:
        start_date = today

    try:
        end_date = datetime.date.fromisoformat(end_str) if end_str else today
    except ValueError:
        end_date = today

    # Swap if reversed
    if start_date > end_date:
        start_date, end_date = end_date, start_date

    students = Student.objects.all()
    attendance_records = Attendance.objects.filter(
        date__range=(start_date, end_date)
    ).select_related('student')

    # Build lookup: (student_id, date) → record
    present_map = {(rec.student.id, rec.date): rec for rec in attendance_records}

    # Build list of dates in range
    delta = end_date - start_date
    date_list = [start_date + datetime.timedelta(days=i) for i in range(delta.days + 1)]

    filename = f"attendance_{start_date}_to_{end_date}.csv"
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = f'attachment; filename="{filename}"'

    writer = csv.writer(response)

    # Header row
    writer.writerow([
        'Roll No', 'Name', 'Department', 'Year',
        'Semester', 'Phone', 'Date', 'Status', 'Time'
    ])

    for student in students:
        for date in date_list:
            rec = present_map.get((student.id, date))
            if rec:
                status = 'Present'
                time_val = rec.time.strftime('%H:%M:%S')
            else:
                status = 'Absent'
                time_val = '-'

            writer.writerow([
                student.roll_no,
                student.name,
                student.department,
                student.year,
                student.semester,
                student.phone,
                date,
                status,
                time_val,
            ])

    return response