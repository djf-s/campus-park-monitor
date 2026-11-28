from django import forms
from .models import AlarmRule, MonitorCamera

class MonitorCameraForm(forms.ModelForm):
    class Meta:
        model = MonitorCamera
        fields = ['name', 'source_type', 'source_address', 'run_mode', 'parking_lot', 'role', 'is_active', 'brightness', 'contrast', 'saturation', 'sharpness', 'target_fps', 'roi_area']
        labels = {'run_mode': '播放与分析优先级'}
        help_texts = {'run_mode': '只影响播放流畅度和分析速度，车牌、头盔和人车检测始终同时开启。'}
        widgets = {
            'source_address': forms.TextInput(attrs={'placeholder': '例如：rtsp://admin:password@192.168.1.10:554/...'}),
            'roi_area': forms.TextInput(attrs={'placeholder': 'x,y,w,h (例如: 100,100,640,480)'}),
        }

    def clean_roi_area(self):
        value = self.cleaned_data.get('roi_area')
        if not value:
            return value
        try:
            x, y, width, height = map(int, value.split(','))
            if min(x, y) < 0 or min(width, height) <= 0:
                raise ValueError
        except ValueError as exc:
            raise forms.ValidationError('ROI 格式为 x,y,w,h，宽高须大于 0') from exc
        return f'{x},{y},{width},{height}'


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
