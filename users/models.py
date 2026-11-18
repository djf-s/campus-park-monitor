from django.contrib.auth.models import AbstractUser
from django.db import models

class CustomUser(AbstractUser):
    ROLE_CHOICES = (
        ('admin', '管理员'),
        ('operator', '操作员'),
    )
    role = models.CharField(max_length=10, choices=ROLE_CHOICES, default='operator', verbose_name='角色')

    class Meta:
        verbose_name = '用户'
        verbose_name_plural = verbose_name

    def __str__(self):
        return self.username
