from django.db import models
from django.core.validators import EmailValidator

class Student(models.Model):
    roll_no = models.CharField(max_length=20, unique=True)
    name = models.CharField(max_length=100)
    email = models.EmailField(unique=True)
    department = models.CharField(max_length=50)
    year = models.IntegerField()
    semester = models.IntegerField()
    phone = models.CharField(max_length=15, unique=True)
    face_encoding = models.BinaryField(null=True, blank=True)
    photo = models.ImageField(upload_to='faces/')

    def __str__(self):
        return f"{self.roll_no} - {self.name}"

class Attendance(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    date = models.DateField(auto_now_add=True)
    time = models.TimeField(auto_now_add=True)
    status = models.CharField(max_length=10, default='Present')

    def __str__(self):
        return f"{self.student.name} - {self.date}"