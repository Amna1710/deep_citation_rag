
import logging
from logging.handlers import RotatingFileHandler

from deep_citation_rag.core.config import settings


def configure_logging() -> None:
    """Configure application-wide console and rotating file logging."""

    log_level = getattr(
        logging,
        settings.LOG_LEVEL,
        logging.INFO
    )

    settings.LOG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s | "
            "%(levelname)-8s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Console handler
    console_exists = any(
        getattr(handler, "_deep_citation_console", False)
        for handler in root_logger.handlers
    )

    if not console_exists:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        console_handler._deep_citation_console = True

        root_logger.addHandler(console_handler)

    # Rotating file handler
    file_exists = any(
        getattr(handler, "_deep_citation_file", False)
        for handler in root_logger.handlers
    )

    if not file_exists:
        file_handler = RotatingFileHandler(
            filename=settings.LOG_FILE_PATH,
            maxBytes=settings.LOG_MAX_BYTES,
            backupCount=settings.LOG_BACKUP_COUNT,
            encoding="utf-8"
        )

        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        file_handler._deep_citation_file = True

        root_logger.addHandler(file_handler)

    logging.getLogger(__name__).info(
        "Logging initialized | level=%s | file=%s",
        settings.LOG_LEVEL,
        settings.LOG_FILE_PATH
    )
