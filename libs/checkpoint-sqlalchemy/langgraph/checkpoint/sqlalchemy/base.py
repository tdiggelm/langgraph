"""Base classes and utilities for SQLAlchemy checkpoint saver."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Any, cast

from langchain_core.runnables import RunnableConfig

# Default environment variable name for the database connection string
SQLALCHEMY_URL_ENV_VAR = "LANGGRAPH_CHECKPOINT_URL"

from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    get_checkpoint_id,
)
from langgraph.checkpoint.serde.types import TASKS
from sqlalchemy import (
    JSON,
    Column,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
)

MetadataInput = dict[str, Any] | None

# Create a metadata instance for the tables
metadata = MetaData()

# Define the checkpoint_migrations table for tracking schema versions
checkpoint_migrations = Table(
    "checkpoint_migrations",
    metadata,
    Column("v", Integer, primary_key=True),
)

# Define the checkpoints table
checkpoints = Table(
    "checkpoints",
    metadata,
    Column("thread_id", String(255), nullable=False, primary_key=True),
    Column("checkpoint_ns", String(255), nullable=False, default="", primary_key=True),
    Column("checkpoint_id", String(255), nullable=False, primary_key=True),
    Column("parent_checkpoint_id", String(255), nullable=True),
    Column("type", String(255), nullable=True),
    Column("checkpoint", JSON, nullable=False),
    Column("metadata_", JSON, nullable=False, default={}),
    Index("ix_checkpoints_thread_id", "thread_id"),
)

# Define the checkpoint_blobs table for storing channel values
checkpoint_blobs = Table(
    "checkpoint_blobs",
    metadata,
    Column("thread_id", String(255), nullable=False, primary_key=True),
    Column("checkpoint_ns", String(255), nullable=False, default="", primary_key=True),
    Column("channel", String(255), nullable=False, primary_key=True),
    Column("version", String(255), nullable=False, primary_key=True),
    Column("type", String(255), nullable=False),
    Column("blob", LargeBinary, nullable=True),
    Index("ix_checkpoint_blobs_thread_id", "thread_id"),
)

# Define the checkpoint_writes table for storing intermediate writes
checkpoint_writes = Table(
    "checkpoint_writes",
    metadata,
    Column("thread_id", String(255), nullable=False, primary_key=True),
    Column("checkpoint_ns", String(255), nullable=False, default="", primary_key=True),
    Column("checkpoint_id", String(255), nullable=False, primary_key=True),
    Column("task_id", String(255), nullable=False, primary_key=True),
    Column("idx", Integer, nullable=False, primary_key=True),
    Column("channel", String(255), nullable=False),
    Column("type", String(255), nullable=True),
    Column("blob", LargeBinary, nullable=False),
    Column("task_path", Text, nullable=False, default=""),
    Index("ix_checkpoint_writes_thread_id", "thread_id"),
)


class BaseSQLAlchemySaver(BaseCheckpointSaver[str]):
    """Base class for SQLAlchemy checkpoint savers.

    This class provides common functionality shared between sync and async
    implementations, including serialization helpers and query building.
    """

    def _migrate_pending_sends(
        self,
        pending_sends: list[tuple[bytes, bytes]],
        checkpoint: dict[str, Any],
        channel_values: list[tuple[bytes, bytes, bytes]],
    ) -> None:
        """Migrate pending sends from old checkpoint format."""
        if not pending_sends:
            return
        # add to values
        enc, blob = self.serde.dumps_typed(
            [self.serde.loads_typed((c.decode(), b)) for c, b in pending_sends],
        )
        channel_values.append((TASKS.encode(), enc.encode(), blob))
        # add to versions
        checkpoint["channel_versions"][TASKS] = (
            max(checkpoint["channel_versions"].values())
            if checkpoint["channel_versions"]
            else self.get_next_version(None, None)
        )

    def _load_blobs(
        self, blob_values: list[tuple[bytes, bytes, bytes]] | None
    ) -> dict[str, Any]:
        """Deserialize blob values from the database."""
        if not blob_values:
            return {}
        return {
            k.decode() if isinstance(k, bytes) else k: self.serde.loads_typed(
                (t.decode() if isinstance(t, bytes) else t, v)
            )
            for k, t, v in blob_values
            if (t.decode() if isinstance(t, bytes) else t) != "empty"
        }

    def _dump_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        values: dict[str, Any],
        versions: ChannelVersions,
    ) -> list[tuple[str, str, str, str, str, bytes | None]]:
        """Serialize channel values to blob format for storage."""
        if not versions:
            return []

        return [
            (
                thread_id,
                checkpoint_ns,
                k,
                cast(str, ver),
                *(
                    self.serde.dumps_typed(values[k])
                    if k in values
                    else ("empty", None)
                ),
            )
            for k, ver in versions.items()
        ]

    def _load_writes(
        self, writes: list[tuple[str, str, str, bytes]] | None
    ) -> list[tuple[str, str, Any]]:
        """Deserialize writes from the database."""
        return (
            [
                (
                    tid,
                    channel,
                    self.serde.loads_typed((t, v)),
                )
                for tid, channel, t, v in writes
            ]
            if writes
            else []
        )

    def _dump_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        task_path: str,
        writes: Sequence[tuple[str, Any]],
    ) -> list[tuple[str, str, str, str, str, int, str, str, bytes]]:
        """Serialize writes for storage in the database."""
        return [
            (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                task_id,
                task_path,
                WRITES_IDX_MAP.get(channel, idx),
                channel,
                *self.serde.dumps_typed(value),
            )
            for idx, (channel, value) in enumerate(writes)
        ]

    def get_next_version(self, current: str | None, channel: None) -> str:
        """Generate the next version identifier for a channel.

        This creates a monotonically increasing version string that includes
        a random component to prevent collisions in concurrent writes.

        Args:
            current: The current version identifier.
            channel: Deprecated parameter, kept for backwards compatibility.

        Returns:
            A new version string in format "{version:032}.{random:016}".
        """
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    def _search_where(
        self,
        config: RunnableConfig | None,
        filter: MetadataInput,
        before: RunnableConfig | None = None,
    ) -> tuple[list[Any], list[Any]]:
        """Build WHERE clause conditions for checkpoint queries.

        This method constructs filter conditions for listing checkpoints
        based on thread ID, checkpoint namespace, checkpoint ID, metadata
        filters, and before constraints.

        Args:
            config: Configuration with thread_id, checkpoint_ns, checkpoint_id.
            filter: Metadata filter criteria (key-value pairs to match).
            before: Configuration specifying the upper bound checkpoint.

        Returns:
            A tuple of (conditions, values) where conditions is a list of
            SQLAlchemy filter expressions and values contains any parameters.
        """
        conditions = []
        param_values: list[Any] = []

        # construct predicate for config filter
        if config:
            conditions.append(checkpoints.c.thread_id == config["configurable"]["thread_id"])
            checkpoint_ns = config["configurable"].get("checkpoint_ns")
            if checkpoint_ns is not None:
                conditions.append(checkpoints.c.checkpoint_ns == checkpoint_ns)

            if checkpoint_id := get_checkpoint_id(config):
                conditions.append(checkpoints.c.checkpoint_id == checkpoint_id)

        # construct predicate for metadata filter
        # Note: JSON containment varies by database, handled in subclasses
        if filter:
            # Store filter for use in subclass-specific handling
            param_values.append(("metadata_filter", filter))

        # construct predicate for `before`
        if before is not None:
            before_id = get_checkpoint_id(before)
            if before_id:
                conditions.append(checkpoints.c.checkpoint_id < before_id)

        return conditions, param_values

    def _serialize_metadata(self, config: RunnableConfig, metadata_: dict[str, Any]) -> str:
        """Serialize metadata to JSON string."""
        from langgraph.checkpoint.base import get_checkpoint_metadata
        checkpoint_metadata = get_checkpoint_metadata(config, metadata_)
        if "writes" in checkpoint_metadata:
            checkpoint_metadata.pop("writes")
        return json.dumps(checkpoint_metadata, ensure_ascii=False)
