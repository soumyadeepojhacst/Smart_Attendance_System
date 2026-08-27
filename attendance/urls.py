from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('student-login/', views.student_login, name='student_login'),
    path('admin-login/', views.admin_login, name='admin_login'),
    path('logout/', views.user_logout, name='logout'),
    path('student-dashboard/', views.student_dashboard, name='student_dashboard'),
    path('admin-dashboard/', views.admin_dashboard, name='admin_dashboard'),

    path('register_student/', views.register_student, name='register_student'),
    path('attendance/', views.take_attendance, name='take_attendance'),
    path('attendance_summary/', views.attendance_summary, name='attendance_summary'),
    path('student_list/', views.student_list, name='student_list'),
    path('student/update/<int:student_id>/', views.update_student, name='update_student'),
    path('student/delete/<int:student_id>/', views.delete_student, name='delete_student'),
    path('student/recapture/<int:student_id>/', views.recapture_face, name='recapture_face'),
    path('save_registered_student/', views.save_registered_student, name='save_registered_student'),
    path('save_recapture/<int:student_id>/', views.save_recaptured_face, name='save_recaptured_face'),
    path('recapture/', views.recapture_temp_photo, name='recapture_temp_photo'),
    path('clear-attendance/', views.clear_todays_attendance, name='clear_attendance'),

    path('model-comparison/', views.compare_face_models, name='model_comparison'),

    # ── CSV Download URLs ──────────────────────────────────────────────────────
    path('download-attendance/today/', views.download_attendance_today_csv, name='download_attendance_today'),
    path('download-attendance/range/', views.download_attendance_range_csv, name='download_attendance_range'),
]