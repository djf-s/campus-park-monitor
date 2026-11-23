"""Duty event queries, evidence delivery, and review workflow."""
import csv
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urlsplit

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Case, CharField, F, Q, Value, When
from django.db.models.functions import Coalesce
from django.http import FileResponse, Http404, HttpResponse, HttpResponseBadRequest, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import NoReverseMatch, reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from .models import AlarmEvent, EventStatus, EventType, HelmetViolation, MonitorCamera, RecognitionEvent


PAGE_SIZE = 25
PENDING = (EventStatus.NEW, EventStatus.CONFIRMED)
MODELS = {'alarm': AlarmEvent, 'helmet': HelmetViolation, 'plate': RecognitionEvent}
ACTIONS = {
    'confirm': (EventStatus.NEW, EventStatus.CONFIRMED),
    'false': (EventStatus.NEW, EventStatus.FALSE_POSITIVE),
    'close': (EventStatus.CONFIRMED, EventStatus.CLOSED),
}
LEGACY_TYPES = {'plate': EventType.WATCHLIST, 'static': EventType.DWELL}
EVIDENCE_TYPES = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp'}


def _key(dedupe_key):
    if not isinstance(dedupe_key, str) or not dedupe_key.strip() or len(dedupe_key) > 160:
        raise ValueError('dedupe_key must contain 1–160 characters')
    return dedupe_key.strip()


def record_alarm(*, event_type, message, dedupe_key, camera=None, recognition_event=None,
                 rule=None, reason='', snapshot_path='', plate_number=''):
    """Return (event, created). The producer owns the stable occurrence key."""
    event_type = EventType(event_type)
    if event_type in (EventType.HELMET, EventType.UNCLASSIFIED):
        raise ValueError('Use record_helmet for helmet events; specify a business type for alarms')
    return AlarmEvent.objects.get_or_create(dedupe_key=_key(dedupe_key), defaults={
        'event_type': event_type, 'message': message, 'reason': reason,
        'camera': camera or (recognition_event.camera if recognition_event else None),
        'recognition_event': recognition_event, 'rule': rule,
        'snapshot_path': snapshot_path or (recognition_event.snapshot_path if recognition_event else '') or '',
        'plate_number': plate_number or (recognition_event.plate_number if recognition_event else '') or '',
    })


def record_helmet(*, confidence, dedupe_key, camera=None, snapshot_path=''):
    """Persist a suspected no-helmet occurrence, not an undetermined detection."""
    return HelmetViolation.objects.get_or_create(dedupe_key=_key(dedupe_key), defaults={
        'camera': camera, 'confidence': confidence, 'snapshot_path': snapshot_path,
    })


def _text(value):
    return Value(value, output_field=CharField())


def _alarm_type():
    # Rules still identify alarms written by older producers during rollout.
    return Case(
        *(When(event_type=EventType.UNCLASSIFIED, rule__rule_type=rule_type, then=_text(event_type))
          for rule_type, event_type in LEGACY_TYPES.items()),
        default=F('event_type'), output_field=CharField(),
    )


def _alarm_source(field):
    return Coalesce(F(f'camera{field}'), F(f'recognition_event__camera{field}'))


def _projection(kind):
    is_alarm, is_plate = kind == 'alarm', kind == 'plate'
    data = dict(
        kind=_text(kind), event_id=F('pk'), event_time=F('created_at' if is_alarm else 'timestamp'),
        device_id=_alarm_source('_id') if is_alarm else F('camera_id'),
        device_name=_alarm_source('__name') if is_alarm else F('camera__name'),
        plate=Coalesce(Case(When(plate_number='', then=F('recognition_event__plate_number')),
                            default=F('plate_number'), output_field=CharField()), _text('')) if is_alarm
              else F('plate_number') if is_plate else _text(''),
        business_type=_alarm_type() if is_alarm else _text('plate' if is_plate else EventType.HELMET),
        event_status=_text('') if is_plate else F('status'),
        capture=Coalesce(Case(When(snapshot_path='', then=F('recognition_event__snapshot_path')),
                              default=F('snapshot_path'), output_field=CharField()), _text('')) if is_alarm
                else F('snapshot_path'),
        description=F('message') if is_alarm else _text(''),
    )
    return MODELS[kind].objects.order_by().annotate(**data)


FIELDS = ('kind', 'event_id', 'event_time', 'device_id', 'device_name', 'plate', 'business_type',
          'event_status', 'capture', 'description')


def _day(params, field):
    try:
        return date.fromisoformat(params.get(field, ''))
    except ValueError:
        return None


def _validate(params, tab):
    if params.get('type') and (tab == 'plates' or params['type'] not in EventType.values):
        raise ValueError('事件类型无效')
    if params.get('status') and (tab == 'plates' or params['status'] not in EventStatus.values):
        raise ValueError('状态无效')
    device = params.get('device', '')
    if device and not (device.isascii() and device.isdecimal() and len(device) <= 10):
        raise ValueError('设备编号无效')
    start, end = (_day(params, key) for key in ('start', 'end'))
    if (params.get('start') and not start) or (params.get('end') and not end):
        raise ValueError('日期无效')
    if start and end and start > end:
        raise ValueError('开始日期不得晚于结束日期')


def _rows(tab, params=None):
    params = params or {}
    kinds = ('plate',) if tab == 'plates' else ('helmet', 'alarm')
    sources = []
    for kind in kinds:
        qs = _projection(kind)
        if tab == 'pending':
            qs = qs.filter(event_status__in=PENDING)
        if tab != 'plates':
            if params.get('type') in EventType.values:
                qs = qs.filter(business_type=params['type'])
            if params.get('status') in EventStatus.values:
                qs = qs.filter(event_status=params['status'])
        device = params.get('device', '')
        if isinstance(device, str) and device.isascii() and device.isdecimal() and len(device) <= 10:
            qs = qs.filter(device_id=int(device))
        plate = params.get('plate', '').strip()[:32]
        if plate:
            qs = qs.filter(plate__icontains=plate)
        if start := _day(params, 'start'):
            qs = qs.filter(event_time__date__gte=start)
        if end := _day(params, 'end'):
            qs = qs.filter(event_time__date__lte=end)
        sources.append(qs.values(*FIELDS))
    result = sources[0].union(*sources[1:], all=True) if len(sources) > 1 else sources[0]
    return result.order_by('-event_time', 'kind', '-event_id')


def _tab(request):
    tab = request.GET.get('tab', 'pending')
    return tab if tab in ('pending', 'events', 'plates') else 'pending'


def _url(name, kind, pk):
    try:
        return reverse(name, kwargs={'kind': kind, 'pk': pk})
    except NoReverseMatch:
        # The parent integration owns these routes.
        return ''


def _capture_file(value):
    if not value:
        return None
    try:
        root = Path(settings.MEDIA_ROOT).resolve(strict=True)
        path = Path(value)
        if path.is_absolute() and path.is_file() and path.resolve().is_relative_to(root):
            candidate = path.resolve(strict=True)
        else:
            parsed = urlsplit(value.replace('\\', '/'))
            if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
                return None
            media_prefix = urlsplit(settings.MEDIA_URL).path.rstrip('/') + '/'
            raw = unquote(parsed.path)
            if raw.startswith(media_prefix):
                raw = raw[len(media_prefix):]
            relative = Path(raw)
            if relative.is_absolute() or relative.drive or '..' in relative.parts:
                return None
            candidate = (root / relative).resolve(strict=True)
        if candidate.is_relative_to(root) and candidate.is_file() and candidate.suffix.lower() in EVIDENCE_TYPES:
            return candidate
    except (OSError, RuntimeError, TypeError, ValueError):
        pass
    return None


def _decorate(row):
    kind, pk = row['kind'], row['event_id']
    row['type_label'] = '车牌记录' if kind == 'plate' else EventType(row['business_type']).label
    row['status'] = row['event_status']
    row['status_label'] = EventStatus(row['status']).label if row['status'] in EventStatus.values else ''
    row['device_name'] = row['device_name'] or '未关联设备'
    row['detail_url'] = _url('history_detail', kind, pk)
    row['evidence_url'] = _url('history_evidence', kind, pk) if _capture_file(row['capture']) else ''
    row.pop('capture', None)
    return row


def pending_events(limit=8):
    """Read-only live-desk feed; ordinary plates never become todos."""
    return [_decorate(row) for row in _rows('pending')[:max(0, min(int(limit), 100))]]


def pending_count():
    return sum(model.objects.filter(status__in=PENDING).count() for model in (AlarmEvent, HelmetViolation))


@login_required
@require_GET
def history_view(request):
    tab = _tab(request)
    try:
        _validate(request.GET, tab)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))
    paginator = Paginator(_rows(tab, request.GET), PAGE_SIZE)
    page = paginator.get_page(request.GET.get('page'))
    items = [_decorate(row) for row in page.object_list]
    query = request.GET.copy()
    query['tab'] = tab
    query.pop('page', None)
    return render(request, 'recognition/history.html', {
        'tab': tab, 'page': page, 'items': items, 'query': query.urlencode(),
        'filters': request.GET, 'devices': MonitorCamera.objects.order_by('name', 'pk'),
        'event_types': EventType.choices,
        'statuses': [(value, label) for value, label in EventStatus.choices if tab != 'pending' or value in PENDING],
    })


class _CSVBuffer:
    def write(self, value):
        return value


def _csv_value(value):
    text = str(value or '')
    if text.lstrip().startswith(('=', '+', '-', '@')) or text.startswith(('\t', '\r', '\n')):
        return "'" + text
    return text


@login_required
@require_GET
def export_history_csv(request):
    tab = _tab(request)

    try:
        _validate(request.GET, tab)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))

    def content():
        writer = csv.writer(_CSVBuffer())
        yield '\ufeff'
        yield writer.writerow(('发生时间', '事件类型', '设备', '车牌', '状态', '说明'))
        for row in _rows(tab, request.GET).iterator(chunk_size=500):
            kind = row['kind']
            status = row['event_status']
            yield writer.writerow(map(_csv_value, (
                timezone.localtime(row['event_time']).isoformat(timespec='seconds') if settings.USE_TZ
                else row['event_time'].isoformat(timespec='seconds'),
                '车牌记录' if kind == 'plate' else EventType(row['business_type']).label,
                row['device_name'], row['plate'], EventStatus(status).label if status in EventStatus.values else '',
                row['description'],
            )))

    response = StreamingHttpResponse(content(), content_type='text/csv; charset=utf-8')
    response['Content-Disposition'] = f'attachment; filename="{tab}.csv"'
    response['Cache-Control'] = 'private, no-store'
    return response


def _get_event(kind, pk):
    if kind not in MODELS:
        raise Http404
    related = ['camera']
    if kind != 'plate':
        related += ['reviewed_by', 'closed_by']
    if kind == 'alarm':
        related += ['recognition_event__camera', 'rule']
    event = get_object_or_404(MODELS[kind].objects.select_related(*related), pk=pk)
    linked = event.recognition_event if kind == 'alarm' else None
    return event, linked


def _capture(event, linked):
    return event.snapshot_path or (linked.snapshot_path if linked else '')


@login_required
@require_GET
def history_evidence(request, kind, pk):
    event, linked = _get_event(kind, pk)
    capture = _capture_file(_capture(event, linked))
    if not capture:
        raise Http404
    try:
        file = capture.open('rb')
    except OSError as exc:
        raise Http404 from exc
    response = FileResponse(file, content_type=EVIDENCE_TYPES[capture.suffix.lower()])
    response['Cache-Control'] = 'private, no-store'
    response['X-Content-Type-Options'] = 'nosniff'
    return response


@login_required
@require_GET
def history_detail(request, kind, pk):
    event, linked = _get_event(kind, pk)
    row = _decorate(_projection(kind).filter(pk=pk).values(*FIELDS).get())
    camera = event.camera or (linked.camera if linked else None)
    reason = event.reason if kind == 'alarm' else ''
    if kind == 'helmet':
        reason = '模型检出疑似未戴头盔，需要人工核对抓拍。'
    elif kind == 'alarm' and not reason:
        reason = event.message
    return render(request, 'recognition/event_detail.html', {
        'event': event, 'row': row, 'camera': camera, 'reason': reason,
        'closed_at': event.processed_at if kind == 'alarm' else getattr(event, 'closed_at', None),
        'can_review': row['status'] == EventStatus.NEW, 'can_close': row['status'] == EventStatus.CONFIRMED,
        'update_url': _url('update_event', kind, pk),
    })


@login_required
@require_POST
def update_event(request, kind, pk):
    if kind not in ('helmet', 'alarm'):
        raise Http404
    action = request.POST.get('action')
    if action not in ACTIONS:
        return HttpResponseBadRequest('未知处理操作。')
    model = MODELS[kind]
    get_object_or_404(model, pk=pk)
    previous, current = ACTIONS[action]
    now = timezone.now()
    changes = {'status': current}
    if action == 'close':
        changes.update(closed_by=request.user)
        changes['processed_at' if kind == 'alarm' else 'closed_at'] = now
    else:
        changes.update(reviewed_by=request.user, reviewed_at=now)
        if kind == 'helmet':
            changes['is_correct'] = action == 'confirm'
    if not model.objects.filter(pk=pk, status=previous).update(**changes):
        return HttpResponse('记录状态已经变化，请返回详情刷新后再操作。', status=409)
    return redirect(_url('history_detail', kind, pk) or reverse('history'))
