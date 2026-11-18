from django.apps import AppConfig
import os

class RecognitionConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'recognition'

    def ready(self):
        # Prevent running twice in dev mode (reloader)
        # RUN_MAIN is set by Django dev server
        if os.environ.get('RUN_MAIN') == 'true' or not os.environ.get('RUN_MAIN'):
            from .core.scheduler import CleanupScheduler
            CleanupScheduler().start()
