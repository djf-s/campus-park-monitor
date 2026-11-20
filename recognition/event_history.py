import csv
from types import SimpleNamespace

from django import forms
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Case, CharField, F, Value, When
from django.db.models.functions import Coalesce
from django.http import HttpResponseBadRequest, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from .models import AlarmEvent, HelmetViolation, MonitorCamera, RecognitionEvent


EVENT_TYPES = {
    'plate': '车牌识别',
    'helmet': '未戴头盔',
    'alarm': '告警',
}
STATUSES = {
    'pending': '待复核',
    'confirmed': '确认',
    'false_positive': '误报',
    'new': '待处理',
    'processed': '已处理',
}
REVIEW_VALUES = {'confirmed': True, 'false_positive': False, 'pending': None}
REVIEW_MODELS = {'plate': RecognitionEvent, 'helmet': HelmetViolation}


class EventFilters(forms.Form):
    type = forms.ChoiceField(required=False, label='类型', choices=[('', '全部类型'), *EVENT_TYPES.items()], widget=forms.Select(attrs={'class': 'form-select'}))
    camera_id = forms.ModelChoiceField(required=False, label='设备', queryset=MonitorCamera.objects.order_by('name', 'pk'), empty_label='全部设备', widget=forms.Select(attrs={'class': 'form-select'}))
    plate = forms.CharField(required=False, max_length=20, label='车牌', widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': '输入完整或部分车牌'}))
    status = forms.ChoiceField(required=False, label='状态', choices=[('', '全部状态'), *STATUSES.items()], widget=forms.Select(attrs={'class': 'form-select'}))
    date_from = forms.DateField(required=False, label='起始日期', input_formats=['%Y-%m-%d'], widget=forms.DateInput(attrs={'class': 'form-control', 'type': 'date'}))
    date_to = forms.DateField(required=False, label='结束日期', input_formats=['%Y-%m-%d'], widget=forms.DateInput(attrs={'class': 'form-control', 'type': 'date'}))

    def clean(self):
        data = super().clean()
        date_from, date_to = data.get('date_from'), data.get('date_to')
        if date_from and date_to and date_from > date_to:
            self.add_error('date_to', '结束日期不能早于起始日期。')
        return data


class EventQuery:
    """Apply the same filters and ordering to the page and export."""

    def __init__(self, params):
        self.form = EventFilters(params)
        self.valid = self.form.is_valid()
        self.data = self.form.cleaned_data

    def _filter(self, rows):
        camera = self.data.get('camera_id')
        if camera:
            rows = rows.filter(source_id=camera.pk)
        if self.data['date_from']:
            rows = rows.filter(occurred_at__date__gte=self.data['date_from'])
        if self.data['date_to']:
            rows = rows.filter(occurred_at__date__lte=self.data['date_to'])
        if self.data['plate']:
            rows = rows.filter(event_plate__icontains=self.data['plate'])
        if self.data['status']:
            rows = rows.filter(event_status=self.data['status'])
        return rows

    def rows(self):
        if not self.valid:
            return []

        text_empty = Value('', output_field=CharField())
        review_status = Case(
            When(is_correct=True, then=Value('confirmed')),
            When(is_correct=False, then=Value('false_positive')),
            default=Value('pending'),
            output_field=CharField(),
        )
        sources = {
            'plate': (RecognitionEvent, F('timestamp'), F('camera_id'), F('camera__name'),
                      F('plate_number'), F('car_color'), text_empty, F('snapshot_path'), review_status),
            'helmet': (HelmetViolation, F('timestamp'), F('camera_id'), F('camera__name'),
                       text_empty, text_empty, text_empty, F('snapshot_path'), review_status),
            'alarm': (AlarmEvent, F('created_at'), Coalesce('camera_id', 'recognition_event__camera_id'),
                      Coalesce('camera__name', 'recognition_event__camera__name'),
                      F('recognition_event__plate_number'), F('recognition_event__car_color'),
                      F('message'), F('recognition_event__snapshot_path'), F('status')),
        }
        branches = []
        for kind in [self.data['type']] if self.data['type'] else sources:
            model, when, source_id, device, plate, color, message, snapshot, status = sources[kind]
            # Django 4.2 groups concrete fields and annotations in SELECT. Project
            # annotations only, in the same order for all three tables.
            fields = dict(event_id=F('pk'), event_type=Value(kind), occurred_at=when,
                          device_name=device, event_plate=plate, event_color=color,
                          event_message=message, event_snapshot=snapshot, event_status=status)
            rows = model.objects.order_by().alias(source_id=source_id).annotate(**fields)
            branches.append(self._filter(rows).values(*fields))

        rows = branches[0].union(*branches[1:], all=True) if len(branches) > 1 else branches[0]
        return rows.order_by('-occurred_at', 'event_type', '-event_id')


def _filter_query(params, include_page=False):
    query = params.copy()
    allowed = set(EventFilters.base_fields)
    if include_page:
        allowed.add('page')
    for key in list(query):
        if key not in allowed or not query[key]:
            del query[key]
    return query.urlencode()


@login_required
@require_GET
def history_view(request):
    events = EventQuery(request.GET)
    page = Paginator(events.rows(), 25).get_page(request.GET.get('page'))
    for event in page:
        event['type_label'] = EVENT_TYPES[event['event_type']]
        event['status_label'] = STATUSES.get(event['event_status'], '—')
    return render(request, 'recognition/history.html', {
        'filters': events.form,
        'filter_query': _filter_query(request.GET),
        'return_query': _filter_query(request.GET, include_page=True),
        'page_obj': page,
        'media_url': settings.MEDIA_URL,
    })


@login_required
@require_POST
def update_event(request, kind, pk):
    status = request.POST.get('status')
    if kind == 'alarm' and status == 'processed':
        event = get_object_or_404(AlarmEvent, pk=pk)
        AlarmEvent.objects.filter(pk=event.pk, status='new').update(status=status, processed_at=timezone.now())
    elif kind in REVIEW_MODELS and status in REVIEW_VALUES:
        event = get_object_or_404(REVIEW_MODELS[kind], pk=pk)
        event.is_correct = REVIEW_VALUES[status]
        event.save(update_fields=['is_correct'])
    else:
        return HttpResponseBadRequest('无效的事件类型或状态。')

    query = _filter_query(request.GET, include_page=True)
    return redirect(f"{reverse('history')}?{query}" if query else reverse('history'))


def _csv_cell(value):
    if value is None:
        return ''
    if isinstance(value, str) and value.lstrip('\t\r\n ').startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


@login_required
@require_GET
def export_history_csv(request):
    events = EventQuery(request.GET)
    if not events.valid:
        return HttpResponseBadRequest('筛选参数无效。')

    def rows():
        writer = csv.writer(SimpleNamespace(write=lambda value: value))
        yield '\ufeff'
        yield writer.writerow(['时间', '类型', '来源设备', '车牌', '车身颜色', '事件说明', '状态'])
        for event in events.rows().iterator(chunk_size=500):
            values = (
                event['occurred_at'].isoformat(sep=' ', timespec='seconds'),
                EVENT_TYPES[event['event_type']], event['device_name'], event['event_plate'],
                event['event_color'], event['event_message'], STATUSES.get(event['event_status']),
            )
            yield writer.writerow(map(_csv_cell, values))

    return StreamingHttpResponse(rows(), content_type='text/csv; charset=utf-8', headers={
        'Content-Disposition': f'attachment; filename="campus_events_{timezone.now():%Y%m%d}.csv"',
    })
