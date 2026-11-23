from django.db import migrations


def classify(apps, schema_editor):
    db = schema_editor.connection.alias
    alarms = apps.get_model('recognition', 'AlarmEvent').objects.using(db)
    helmets = apps.get_model('recognition', 'HelmetViolation').objects.using(db)
    unclassified = alarms.filter(event_type='unclassified')
    unclassified.filter(rule__rule_type='plate').update(event_type='watchlist')
    unclassified.filter(rule__rule_type='static').update(event_type='dwell')
    unclassified.filter(message__startswith='设备连接失败:').update(event_type='device')
    unclassified.filter(message__startswith='设备运行异常:').update(event_type='device')
    helmets.filter(status='new', is_correct=True).update(status='processed')
    helmets.filter(status='new', is_correct=False).update(status='false_positive')


class Migration(migrations.Migration):
    dependencies = [('recognition', '0035_event_center')]
    operations = [migrations.RunPython(classify, reverse_code=migrations.RunPython.noop)]
