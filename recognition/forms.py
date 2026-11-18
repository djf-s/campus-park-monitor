from django import forms
from .models import AlarmRule, MonitorCamera

class MonitorCameraForm(forms.ModelForm):
    class Meta:
        model = MonitorCamera
        fields = ['name', 'source_type', 'source_address', 'mode', 'parking_lot', 'role', 'is_active', 'brightness', 'contrast', 'saturation', 'sharpness', 'target_fps', 'roi_area']
        widgets = {
            'source_address': forms.TextInput(attrs={'placeholder': '例如：rtsp://admin:password@192.168.1.10:554/...'}),
            'roi_area': forms.TextInput(attrs={'placeholder': 'x,y,w,h (例如: 100,100,640,480)'}),
        }

class AlarmRuleForm(forms.ModelForm):
    class Meta:
        model = AlarmRule
        fields = ['name', 'rule_type', 'content', 'is_active']
        widgets = {
            'name': forms.TextInput(attrs={'placeholder': '例如：重点车辆-京A88888'}),
            'content': forms.TextInput(attrs={'placeholder': '例如：京A88888 (车牌号) 或 60 (静止秒数)'}),
        }

    def clean_content(self):
        content = self.cleaned_data.get('content')
        rule_type = self.cleaned_data.get('rule_type')
        
        if content:
            # 如果是重点车牌，去除所有空格并转大写
            if rule_type == 'plate':
                content = content.replace(' ', '').upper()
            
        return content
