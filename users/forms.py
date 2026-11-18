from django import forms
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
            if admin_key != settings.ADMIN_CREATION_SECRET:
                self.add_error('admin_key', '管理员密钥错误，无法注册为管理员。')
        
        return cleaned_data
