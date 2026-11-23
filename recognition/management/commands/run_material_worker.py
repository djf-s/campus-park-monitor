from django.core.management.base import BaseCommand, CommandError

from recognition.material_analysis import MaterialError, run_worker


class Command(BaseCommand):
    help = 'Process private material uploads without writing live operations data.'
    requires_system_checks = []

    def add_arguments(self, parser):
        parser.add_argument('--once', action='store_true', help='Process at most one queued job, then exit.')
        parser.add_argument('--poll-interval', type=float, default=2.0, help='Seconds between idle queue checks.')

    def handle(self, *args, **options):
        import math

        interval = options['poll_interval']
        if not math.isfinite(interval) or interval <= 0:
            raise CommandError('--poll-interval must be a positive finite number.')
        try:
            run_worker(once=options['once'], interval=interval)
        except MaterialError as exc:
            raise CommandError(str(exc)) from exc
        except KeyboardInterrupt:
            self.stdout.write('Material worker stopped.')
