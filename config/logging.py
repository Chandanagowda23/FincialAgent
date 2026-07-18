from __future__ import annotations

import logging
import os
from logging import Logger
from typing import cast

import structlog
from config.settings import Settings


def init_logging(settings: Settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=level,
    )
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
    )
    os.environ.setdefault("LOG_LEVEL", settings.log_level.upper())


def get_logger(name: str | None = None) -> Logger:
    return cast(Logger, structlog.get_logger(name))
