"""Filesystem locations shared by upload and retention workflows."""

import tempfile
from pathlib import Path

from django.conf import settings


VIDEO_SUFFIXES = frozenset({'.mp4', '.avi', '.mov', '.mkv'})


def get_video_spool_dir(*, create=True) -> Path:
    """Return the video staging directory, creating it on demand."""
    base_dir = getattr(settings, 'BASE_DIR', None)
    drive = Path(base_dir).drive if base_dir else ''
    root = Path(f'{drive}/') if drive else Path(tempfile.gettempdir())
    configured = getattr(settings, 'VIDEO_SPOOL_DIR', None)
    spool_dir = Path(configured) if configured else root / 'lpr_media' / 'uploads' / 'videos'
    if create:
        spool_dir.mkdir(parents=True, exist_ok=True)
    return spool_dir


def resolve_video_path(path) -> Path | None:
    """Normalize a local device path so equivalent references compare equally."""
    if not path:
        return None
    try:
        return Path(path).resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def safe_delete_uploaded_video(path) -> bool:
    """Delete a managed video file. The caller must check device references."""
    resolved = resolve_video_path(path)
    if resolved is None or resolved.suffix.lower() not in VIDEO_SUFFIXES:
        return False
    try:
        candidate = Path(path)
        if candidate.suffix.lower() not in VIDEO_SUFFIXES or not resolved.is_file():
            return False
        roots = (
            Path(settings.MEDIA_ROOT) / 'uploads' / 'videos',
            get_video_spool_dir(create=False),
        )
        if not any(root in resolved.parents for root in map(resolve_video_path, roots)):
            return False
        candidate.unlink()
        return True
    except (OSError, ValueError):
        return False
