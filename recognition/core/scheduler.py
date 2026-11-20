import threading
import time
import datetime
import logging
from django.core.management import call_command
from recognition.models import SystemConfig

logger = logging.getLogger(__name__)

class CleanupScheduler:
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super(CleanupScheduler, cls).__new__(cls)
                    cls._instance.running = False
                    cls._instance.thread = None
        return cls._instance

    def start(self):
        if self.running:
            return
            
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        logger.info("Auto-cleanup scheduler started")

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)
            logger.info("Auto-cleanup scheduler stopped")

    def _run_loop(self):
        """
        Main loop: check every hour if it's time to run cleanup (e.g., 03:00 AM)
        """
        self.last_run_date = None
        
        while self.running:
            try:
                now = datetime.datetime.now()
                
                # Check if it's 3 AM (or strictly, between 3 and 4 AM and haven't run today)
                # This simple logic ensures it runs once a day
                if now.hour == 3 and (self.last_run_date != now.date()):
                    logger.info(f"Starting scheduled tasks at {now}")
                    self.last_run_date = now.date()
                    
                    # 1. Run Cleanup
                    self._run_cleanup()

                
                # Sleep for 60 seconds before next check
                # Using short sleep allows quick shutdown
                for _ in range(60): 
                    if not self.running: break
                    time.sleep(1)
                    
            except Exception as e:
                logger.error(f"Scheduler loop error: {e}")
                time.sleep(60)

    def _run_cleanup(self):
        try:
            # Get retention days from config
            try:
                days = int(SystemConfig.get('retention_days', default=30))
            except Exception:
                days = 30
                
            logger.info(f"Running cleanup for records older than {days} days...")
            
            # Call the management command
            # We capture output to log it
            import io
            out = io.StringIO()
            call_command('cleanup_records', days=days, stdout=out)
            
            logger.info(f"Cleanup completed: {out.getvalue()}")
            
        except Exception as e:
            logger.error(f"Scheduled cleanup failed: {e}")
