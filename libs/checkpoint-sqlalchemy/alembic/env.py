"""Alembic environment configuration for langgraph-checkpoint-sqlalchemy.

This module configures how Alembic runs migrations. It supports both
online (direct database connection) and offline (SQL script generation) modes.

For production deployments, you can either:
1. Run migrations directly: alembic upgrade head
2. Generate SQL scripts: alembic upgrade head --sql > migration.sql
"""

from __future__ import annotations

from logging import getLogger

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from dotenv import load_dotenv

# Import the metadata and constants from the checkpoint-sqlalchemy package
from langgraph.checkpoint.sqlalchemy.base import (
    SQLALCHEMY_URL_ENV_VAR,
    metadata as target_metadata,
)

load_dotenv()

log = getLogger("alembic.runtime.migration")

# this is the Alembic Config object
config = context.config

# Interpret the config file for Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)


def get_url() -> str:
    """Get database URL from environment or config."""
    # Allow override via environment variable
    url = os.environ.get(SQLALCHEMY_URL_ENV_VAR)
    if not url:
        url = config.get_main_option("sqlalchemy.url", "sqlite:///./checkpoints.db")
    log.info(f"Using database URL: {url}")
    return url

def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL and not an Engine,
    which allows generating SQL scripts without a database connection.

    Example:
        alembic upgrade head --sql > migration.sql
    """
    url = get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    This creates an actual database connection and runs migrations
    directly against the database.
    """
    url = get_url()

    connectable = create_engine(
        url,
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
