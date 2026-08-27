import datetime
from django.core.mail import send_mail
from django.conf import settings


def send_attendance_email(student):
    """
    Send an attendance confirmation email to the student.
    Called immediately after a new Attendance record is created.
    """
    now = datetime.datetime.now()
    date_str = now.strftime("%d %B %Y")       # e.g. 27 May 2026
    time_str = now.strftime("%I:%M %p")        # e.g. 09:45 AM

    subject = f"Attendance Marked – {date_str}"

    message = (
        f"Dear {student.name},\n\n"
        f"Your attendance has been successfully marked for today.\n\n"
        f"  Roll No   : {student.roll_no}\n"
        f"  Department: {student.department}\n"
        f"  Date      : {date_str}\n"
        f"  Time      : {time_str}\n"
        f"  Status    : Present\n\n"
        f"If this was not you, please contact your administrator immediately.\n\n"
        f"Regards,\n"
        f"Smart Attendance System"
    )

    try:
        send_mail(
            subject=subject,
            message=message,
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[student.email],
            fail_silently=False,
        )
        print(f"📧 Attendance email sent to {student.email}")
    except Exception as e:
        # Log the error but never let email failure break attendance marking
        print(f"⚠️ Failed to send attendance email to {student.email}: {e}")