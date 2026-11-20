from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [('recognition', '0033_alter_monitorcamera_is_temporary')]

    operations = [migrations.RemoveField(model_name='monitorcamera', name='mode')]
