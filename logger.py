import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


LOGS_DIR = "logs"
DEFAULT_LOG_LEVEL = "INFO"


@dataclass(frozen=True)
class RunLogContext:
    run_id: str
    log_file: Path


class _RunIdFilter(logging.Filter):
    def __init__(self, run_id: str):
        super().__init__()
        self.run_id = run_id

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = self.run_id
        return True


def setup_logger(log_dir: str = LOGS_DIR, level: str = DEFAULT_LOG_LEVEL) -> RunLogContext:
    logs_path = Path(log_dir)
    logs_path.mkdir(parents=True, exist_ok=True)

    normalized_level = getattr(logging, str(level).upper(), logging.INFO)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_file = logs_path / f"run_{run_id}.log"

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        handler.close()

    run_filter = _RunIdFilter(run_id)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [run_id=%(run_id)s] %(name)s:%(lineno)d %(message)s"
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(normalized_level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(run_filter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(run_filter)

    root_logger.setLevel(normalized_level)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    logging.captureWarnings(True)

    root_logger.info("Logger initialized. Log file: %s", log_file)
    return RunLogContext(run_id=run_id, log_file=log_file)
