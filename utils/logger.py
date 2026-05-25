# utils/logger.py

import json
import logging
import sys
from datetime import datetime, timezone

# all built-in LogRecord attributes — never overwrite these with extra fields
_RESERVED = frozenset({
    "args", "asctime", "created", "exc_info", "exc_text",
    "filename", "funcName", "id", "levelname", "levelno",
    "lineno", "message", "module", "msecs", "msg", "name",
    "pathname", "process", "processName", "relativeCreated",
    "stack_info", "thread", "threadName", "taskName",
})


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level":     record.levelname.lower(),
            "logger":    record.name,
            "message":   record.getMessage(),
        }
        # only merge keys that don't clash with built-in LogRecord fields
        for key, val in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                log_obj[key] = val

        return json.dumps(log_obj, default=str)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())

    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    return logger