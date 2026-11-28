"""On-site reports by device, parking lot, and time."""
import csv
from collections import Counter
from datetime import timedelta
import re

from django.contrib.auth.decorators import login_required
from django.db.models import Avg, Count, F, Sum
from django.db.models.functions import Substr, TruncDate, TruncHour, TruncMonth
from django.http import HttpResponseBadRequest, StreamingHttpResponse
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.http import require_GET

from .models import MonitorCamera, ParkingHistory, ParkingLot, RecognitionEvent, TrafficFlowStat


PERIODS = {'today': '今日', '7d': '近7天', '30d': '近30天', '1y': '近12个月'}
REPORTS = {'vehicle', 'flow', 'parking'}
PROVINCE_PREFIXES = frozenset('京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新港澳')


def _selected_id(query, field, model):
    value = query.get(field, '')
    if not value:
        return None
    if not re.fullmatch(r'[0-9]{1,19}', value) or not 0 < int(value) <= 2**63 - 1:
        raise ValueError('筛选编号无效')
    if not model.objects.filter(pk=value).exists():
        raise ValueError('筛选对象不存在')
    return int(value)


def _scope(query):
    period = query.get('period', 'today')
    if period not in PERIODS:
        raise ValueError('时段无效')
    device = _selected_id(query, 'device', MonitorCamera)
    lot = _selected_id(query, 'lot', ParkingLot)
    now = timezone.now()
    if timezone.is_aware(now):
        now = timezone.localtime(now)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == '1y':
        years, month = divmod(start.month - 12, 12)
        start = start.replace(year=start.year + years, month=month + 1, day=1)
    elif period != 'today':
        start -= timedelta(days=int(period[:-1]) - 1)
    return period, device, lot, now, start


def _device_rows(model, device, field, start, now):
    rows = model.objects.filter(camera__is_temporary=False, **{f'{field}__gte': start, f'{field}__lt': now})
    if device is not None:
        rows = rows.filter(camera_id=device)
    return rows


def _parking_history(lot, start, now):
    history = ParkingHistory.objects.filter(timestamp__gte=start, timestamp__lt=now)
    return history.filter(parking_lot_id=lot) if lot is not None else history


def _bucket_rows(queryset, field, period, start, now, **aggregates):
    trunc, label_format = {
        'today': (TruncHour, '%H:%M'),
        '1y': (TruncMonth, '%Y-%m'),
    }.get(period, (TruncDate, '%m-%d'))
    buckets = {
        row['bucket']: tuple(row[key] for key in aggregates)
        for row in queryset.order_by().annotate(bucket=trunc(field)).values('bucket').annotate(**aggregates)
    }
    rows = []
    while start < now:
        rows.append({
            'label': start.strftime(label_format),
            'sample': buckets.get(start.date() if trunc is TruncDate else start),
        })
        if trunc is TruncMonth:
            start = (start + timedelta(days=32)).replace(day=1)
        else:
            start += timedelta(hours=1) if trunc is TruncHour else timedelta(days=1)
    return rows


def _series(rows, *missing_values):
    return {
        'labels': [row['label'] for row in rows],
        'values': [
            [row['sample'][index] if row['sample'] is not None else missing for row in rows]
            for index, missing in enumerate(missing_values)
        ],
    }


def _categories(counts):
    return {'labels': [label for label, _ in counts], 'values': [[count for _, count in counts]]}


def _vehicle_report(device, period, start, now):
    events = _device_rows(RecognitionEvent, device, 'timestamp', start, now)
    rows = _bucket_rows(events, 'timestamp', period, start, now, count=Count('pk'))
    colors = Counter()
    for row in events.order_by().values('car_color').annotate(count=Count('pk')):
        label = (row['car_color'] or '').strip()
        if not label or label.casefold() in {'unknown', '未知'}:
            label = '未知'
        colors[label] += row['count']
    prefixes = (events.order_by().annotate(prefix=Substr('plate_number', 1, 1))
                .values('prefix').annotate(count=Count('pk')).order_by('-count', 'prefix'))
    top_prefixes = [(row['prefix'], row['count']) for row in prefixes if row['prefix'] in PROVINCE_PREFIXES][:10]
    return {
        'charts': {
            'dailyChart': _series(rows, 0),
            'colorChart': _categories(sorted(colors.items(), key=lambda item: (-item[1], item[0]))),
            'plateChart': _categories(top_prefixes),
        },
        'vehicle_count': sum(colors.values()),
    }


def _flow_report(device, period, start, now):
    flow = _device_rows(TrafficFlowStat, device, 'start_time', start, now)
    rows = _bucket_rows(flow, 'start_time', period, start, now, people=Sum('person_count'),
                        vehicles=Sum('vehicle_count'))
    return {
        'charts': {'flowChart': _series(rows, None, None)},
        'rows': rows,
        'missing': sum(row['sample'] is None for row in rows),
    }


def _parking_report(lot, lots, period, start, now):
    history = _parking_history(lot, start, now)
    rows = _bucket_rows(history, 'timestamp', period, start, now, occupied=Avg('occupied_count'),
                        available=Avg('available_count'))
    for row in rows:
        if row['sample'] is not None:
            row['sample'] = tuple(round(value, 1) for value in row['sample'])
    selected_lots = lots.filter(pk=lot) if lot is not None else lots
    bound = {}
    gates = MonitorCamera.objects.filter(
        parking_lot__in=selected_lots, is_deleted=False, role__in=['entry', 'exit'],
    ).order_by('name', 'pk')
    for gate in gates:
        bound.setdefault(gate.parking_lot_id, []).append(gate)
    cards = [{
        'lot': item, 'available': item.available, 'gates': bound.get(item.pk, []),
    } for item in selected_lots]
    return {
        'charts': {
            'parkingTrendChart': _series(rows, None, None),
            'parkingDistChart': _categories([
                ('已占用', sum(card['lot'].current_count for card in cards)),
                ('剩余', sum(card['available'] for card in cards)),
            ] if cards else []),
        },
        'parking_cards': cards,
        'changes': history.select_related('parking_lot').order_by('-timestamp', '-pk')[:10],
        'parking_sampled': any(row['sample'] is not None for row in rows),
    }


@login_required
@require_GET
def statistics_view(request):
    try:
        period, device, lot, now, start = _scope(request.GET)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))
    # Keep direct links from the previous combined report working.
    default_mode = 'parking' if lot is not None else 'flow' if device is not None else 'vehicle'
    mode = request.GET.get('mode', default_mode)
    if mode not in REPORTS:
        return HttpResponseBadRequest('报表类型无效')

    lots = ParkingLot.objects.annotate(available=F('total_capacity') - F('current_count')).order_by('name', 'pk')
    if mode == 'vehicle':
        report = _vehicle_report(device, period, start, now)
    elif mode == 'flow':
        report = _flow_report(device, period, start, now)
    else:
        report = _parking_report(lot, lots, period, start, now)
    user = request.user
    return render(request, 'recognition/operations_statistics.html', {
        'mode': mode, 'periods': PERIODS, 'period': period, 'device': device, 'lot_id': lot,
        'cameras': MonitorCamera.objects.filter(is_temporary=False).order_by('name', 'pk'),
        'lots': lots,
        'can_manage_parking': user.is_active and (user.is_superuser or user.role == 'admin'),
        **report,
    })


class _CSVBuffer:
    def write(self, value):
        return value


def _csv_text(value):
    value = value or ''
    if value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t', '\r', '\n')):
        return "'" + value
    return value


@login_required
@require_GET
def export_statistics_data(request):
    try:
        period, device, lot, now, start = _scope(request.GET)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))
    mode = request.GET.get('kind', request.GET.get('mode', 'flow'))
    if mode not in REPORTS:
        return HttpResponseBadRequest('导出类型无效')

    def content():
        writer = csv.writer(_CSVBuffer())
        yield '\ufeff'
        if mode == 'vehicle':
            yield writer.writerow(['识别时间', '设备', '车牌号', '车辆颜色', '车牌颜色'])
            events = _device_rows(RecognitionEvent, device, 'timestamp', start, now)
            for event in events.select_related('camera').order_by('timestamp', 'pk').iterator(chunk_size=500):
                yield writer.writerow([event.timestamp, _csv_text(event.camera.name), _csv_text(event.plate_number),
                                       _csv_text(event.car_color), _csv_text(event.plate_color)])
        elif mode == 'flow':
            yield writer.writerow(['区间开始', '区间结束', '设备', '行人轨迹数', '车辆轨迹数'])
            flow = _device_rows(TrafficFlowStat, device, 'start_time', start, now)
            for stat in flow.select_related('camera').order_by('start_time', 'pk').iterator(chunk_size=500):
                yield writer.writerow([stat.start_time, stat.end_time, _csv_text(stat.camera.name),
                                       stat.person_count, stat.vehicle_count])
        else:
            yield writer.writerow(['记录时间', '停车场', '已用车位', '可用车位'])
            history = _parking_history(lot, start, now)
            for item in history.select_related('parking_lot').order_by('timestamp', 'pk').iterator(chunk_size=500):
                yield writer.writerow([item.timestamp, _csv_text(item.parking_lot.name), item.occupied_count,
                                       item.available_count])

    response = StreamingHttpResponse(content(), content_type='text/csv; charset=utf-8')
    response['Content-Disposition'] = f'attachment; filename="{mode}-{period}-{now:%Y-%m-%d}.csv"'
    response['Cache-Control'] = 'private, no-store'
    return response
