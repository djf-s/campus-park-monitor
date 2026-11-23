"""On-site counts by device and time; private uploads are never a data source."""
import csv
from datetime import timedelta
import re

from django.contrib.auth.decorators import login_required
from django.db.models import Sum
from django.db.models.functions import TruncDate, TruncHour
from django.http import HttpResponseBadRequest, StreamingHttpResponse
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.http import require_GET

from .models import MonitorCamera, ParkingHistory, ParkingLot, TrafficFlowStat


PERIODS = {'today': '今天', '7d': '最近 7 天', '30d': '最近 30 天'}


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
    devices = _selected_id(query, 'device', MonitorCamera)
    lot = _selected_id(query, 'lot', ParkingLot)
    now = timezone.now()
    if timezone.is_aware(now):
        now = timezone.localtime(now)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    days = int(period[:-1]) if period != 'today' else 1
    start = midnight - timedelta(days=days - 1)
    flow = TrafficFlowStat.objects.filter(camera__isnull=False, start_time__gte=start, start_time__lt=now)
    parking = ParkingHistory.objects.filter(timestamp__gte=start, timestamp__lt=now)
    lots = ParkingLot.objects.order_by('name', 'pk')
    if devices is not None:
        flow = flow.filter(camera_id=devices)
    if lot is not None:
        lots = lots.filter(pk=lot)
        parking = parking.filter(parking_lot_id=lot)
    return period, devices, lot, now, start, flow, parking, lots


def _flow_rows(now, start, flow, hourly):
    bucket = TruncHour('start_time') if hourly else TruncDate('start_time')
    totals = {
        row['bucket']: (row['people'], row['vehicles'])
        for row in flow.order_by().annotate(bucket=bucket).values('bucket')
        .annotate(people=Sum('person_count'), vehicles=Sum('vehicle_count'))
    }
    step = timedelta(hours=1) if hourly else timedelta(days=1)
    ceiling = max((max(row) for row in totals.values()), default=0) or 1
    labels = []
    while start < now:
        sample = totals.get(start if hourly else start.date())
        labels.append({
            'label': start.strftime('%H:%M' if hourly else '%m-%d'),
            'sample': sample,
            'people_bar': round(100 * sample[0] / ceiling) if sample else 0,
            'vehicle_bar': round(100 * sample[1] / ceiling) if sample else 0,
        })
        start += step
    return labels


@login_required
@require_GET
def statistics_view(request):
    try:
        period, device, lot, now, start, flow, parking, lots = _scope(request.GET)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))
    rows = _flow_rows(now, start, flow, period == 'today')
    cameras = MonitorCamera.objects.order_by('name', 'pk')
    parking_cards = []
    bound = {}
    for cam in cameras.filter(parking_lot__in=lots, is_deleted=False, role__in=['entry', 'exit']):
        bound.setdefault(cam.parking_lot_id, []).append(cam)
    for item in lots:
        parking_cards.append({
            'lot': item, 'available': item.total_capacity - item.current_count,
            'gates': bound.get(item.pk, []),
        })
    return render(request, 'recognition/operations_statistics.html', {
        'periods': PERIODS, 'period': period, 'device': device, 'lot_id': lot,
        'cameras': cameras, 'lots': ParkingLot.objects.order_by('name', 'pk'),
        'rows': rows, 'missing': sum(row['sample'] is None for row in rows),
        'parking_cards': parking_cards, 'changes': parking.select_related('parking_lot').order_by('-timestamp', '-pk')[:10],
        'query': request.GET.urlencode(),
    })


class _CSVBuffer:
    def write(self, value):
        return value


def _csv_text(value):
    return "'" + value if value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(tuple(map(chr, (9, 13, 10)))) else value


@login_required
@require_GET
def export_statistics_data(request):
    try:
        period, _, _, now, start, flow, parking, _ = _scope(request.GET)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))
    mode = request.GET.get('kind', 'flow')
    if mode not in {'flow', 'parking'}:
        return HttpResponseBadRequest('导出类型无效')

    def content():
        writer = csv.writer(_CSVBuffer())
        yield '﻿'
        if mode == 'flow':
            yield writer.writerow(['区间开始', '区间结束', '设备', '行人轨迹数', '车辆轨迹数'])
            for stat in flow.select_related('camera').order_by('start_time', 'pk').iterator(chunk_size=500):
                yield writer.writerow([stat.start_time, stat.end_time, _csv_text(stat.camera.name),
                                       stat.person_count, stat.vehicle_count])
        else:
            yield writer.writerow(['记录时间', '停车场', '已用车位', '可用车位'])
            for item in parking.select_related('parking_lot').order_by('timestamp', 'pk').iterator(chunk_size=500):
                yield writer.writerow([item.timestamp, _csv_text(item.parking_lot.name), item.occupied_count,
                                       item.available_count])

    response = StreamingHttpResponse(content(), content_type='text/csv; charset=utf-8')
    response['Content-Disposition'] = f'attachment; filename="{mode}-{period}-{now:%Y-%m-%d}.csv"'
    response['Cache-Control'] = 'private, no-store'
    return response
