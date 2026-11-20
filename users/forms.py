from django import forms
from django.utils.crypto import constant_time_compare
from django.contrib.auth.forms import UserCreationForm
from django.conf import settings
from .models import CustomUser

class CustomUserCreationForm(UserCreationForm):
    admin_key = forms.CharField(
        required=False, 
        widget=forms.PasswordInput, 
        label='管理员密钥',
        help_text='仅注册管理员角色时需要填写'
    )

    class Meta:
        model = CustomUser
        fields = ('username', 'email', 'role')

    def clean(self):
        cleaned_data = super().clean()
        role = cleaned_data.get('role')
        admin_key = cleaned_data.get('admin_key')

        if role == 'admin':
            secret = settings.ADMIN_CREATION_SECRET
            if not secret or not admin_key or not constant_time_compare(admin_key, secret):
                self.add_error('admin_key', '管理员注册未开启，或管理员密钥无效。')
        
        return cleaned_data
