import logging
import os
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler


def setup_logging(log_level: str, log_file_path: str) -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()

    p = Path(log_file_path)
    if p.parent and str(p.parent) not in {".", ""}:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    log_to_stdout = os.getenv("LOG_TO_STDOUT", "1").strip().lower() in {"1", "true", "yes", "y", "on"}

    handlers = [
        RotatingFileHandler(log_file_path, maxBytes=100 * 1024 * 1024, backupCount=10, encoding="utf-8"),
    ]
    if log_to_stdout:
        handlers.insert(0, logging.StreamHandler(sys.stdout))

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(process)d - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for n in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(n)
        lg.handlers.clear()
        lg.propagate = True
        lg.setLevel(root.level)
    return logging.getLogger("om_server")
