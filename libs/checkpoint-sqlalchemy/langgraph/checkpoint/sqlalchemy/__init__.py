"""SQLAlchemy checkpoint saver for LangGraph.

This module provides a SQLAlchemy-based checkpoint saver that supports
PostgreSQL, SQLite, and MySQL databases through a unified interface.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Union

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
from langgraph.checkpoint.serde.base import SerializerProtocol
from sqlalchemy import (
    Engine,
    and_,
    create_engine,
    delete,
    func,
    literal_column,
    select,
    text,
)
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.orm import Session, sessionmaker

from langgraph.checkpoint.sqlalchemy.base import (
    SQLALCHEMY_URL_ENV_VAR,
    BaseSQLAlchemySaver,
    checkpoint_blobs,
    checkpoint_migrations,
    checkpoint_writes,
    checkpoints,
    metadata,
)

_AIO_ERROR_MSG = (
    "The SQLAlchemySaver does not support async methods. "
    "Consider using AsyncSQLAlchemySaver instead.\n"
    "from langgraph.checkpoint.sqlalchemy.aio import AsyncSQLAlchemySaver\n"
)


class SQLAlchemySaver(BaseSQLAlchemySaver):
    """A checkpoint saver that stores checkpoints using SQLAlchemy.

    This checkpointer supports PostgreSQL, SQLite, and MySQL databases
    through SQLAlchemy's database-agnostic interface.

    Args:
        engine: A SQLAlchemy Engine or connection string.
        serde: Optional serializer for checkpoints.

    Examples:
        Using with SQLite:

            >>> from langgraph.checkpoint.sqlalchemy import SQLAlchemySaver
            >>> from langgraph.graph import StateGraph
            >>>
            >>> builder = StateGraph(int)
            >>> builder.add_node("add_one", lambda x: x + 1)
            >>> builder.set_entry_point("add_one")
            >>> builder.set_finish_point("add_one")
            >>> memory = SQLAlchemySaver.from_conn_string("sqlite:///checkpoints.db")
            >>> memory.setup()
            >>> graph = builder.compile(checkpointer=memory)
            >>> config = {"configurable": {"thread_id": "1"}}
            >>> result = graph.invoke(3, config)

        Using with PostgreSQL:

            >>> memory = SQLAlchemySaver.from_conn_string(
            ...     "postgresql://user:pass@localhost/db"
            ... )
            >>> memory.setup()

        Using with MySQL:

            >>> memory = SQLAlchemySaver.from_conn_string(
            ...     "mysql+pymysql://user:pass@localhost/db"
            ... )
            >>> memory.setup()
    """

    engine: Engine
    is_setup: bool

    def __init__(
        self,
        engine: Engine,
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self.engine = engine
        self.is_setup = False
        self.lock = threading.RLock()
        self._Session = sessionmaker(bind=engine)

    @classmethod
    def from_conn_string(
        cls,
        conn_string: str,
        *,
        serde: SerializerProtocol | None = None,
    ) -> SQLAlchemySaver:
        """Create a new SQLAlchemySaver from a connection string.

        Args:
            conn_string: Database connection string (SQLAlchemy format).
            serde: Optional serializer.

        Returns:
            A new SQLAlchemySaver instance.

        Examples:
            SQLite:
                >>> saver = SQLAlchemySaver.from_conn_string("sqlite:///checkpoints.db")

            PostgreSQL:
                >>> saver = SQLAlchemySaver.from_conn_string(
                ...     "postgresql://user:pass@localhost/db"
                ... )

            MySQL:
                >>> saver = SQLAlchemySaver.from_conn_string(
                ...     "mysql+pymysql://user:pass@localhost/db"
                ... )
        """
        engine = create_engine(conn_string)
        return cls(engine, serde=serde)

    @classmethod
    def from_env(
        cls,
        *,
        env_var: str = SQLALCHEMY_URL_ENV_VAR,
        serde: SerializerProtocol | None = None,
    ) -> SQLAlchemySaver:
        """Create a new SQLAlchemySaver from an environment variable.

        This factory method reads the database connection string from an
        environment variable, making it easy to configure the checkpointer
        in production environments without hardcoding credentials.

        Args:
            env_var: Name of the environment variable containing the connection
                string. Defaults to LANGGRAPH_CHECKPOINT_URL.
            serde: Optional serializer.

        Returns:
            A new SQLAlchemySaver instance.

        Raises:
            ValueError: If the environment variable is not set.

        Examples:
            Using the default environment variable:

                >>> import os
                >>> os.environ["LANGGRAPH_CHECKPOINT_URL"] = "postgresql://user:pass@localhost/db"
                >>> saver = SQLAlchemySaver.from_env()
                >>> saver.setup()

            Using a custom environment variable:

                >>> os.environ["MY_DB_URL"] = "sqlite:///checkpoints.db"
                >>> saver = SQLAlchemySaver.from_env(env_var="MY_DB_URL")
                >>> saver.setup()
        """
        conn_string = os.environ.get(env_var)
        if not conn_string:
            raise ValueError(
                f"Environment variable '{env_var}' is not set. "
                f"Please set it to a valid SQLAlchemy connection string."
            )
        return cls.from_conn_string(conn_string, serde=serde)

    def setup(self) -> None:
        """Set up the checkpoint database.

        This method creates the necessary tables in the database if they don't
        already exist. It should be called once before using the checkpointer.
        """
        if self.is_setup:
            return

        with self.lock:
            if self.is_setup:
                return
            metadata.create_all(self.engine)
            self.is_setup = True

    @contextmanager
    def _session(self) -> Iterator[Session]:
        """Create a database session as a context manager."""
        with self.lock:
            self.setup()
            session = self._Session()
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()

    def _get_dialect_name(self) -> str:
        """Get the database dialect name."""
        return self.engine.dialect.name

    def _build_metadata_filter(self, filter_dict: dict[str, Any]) -> Any:
        """Build a metadata filter expression for the current dialect."""
        dialect = self._get_dialect_name()

        if dialect == "postgresql":
            # PostgreSQL supports @> containment operator for JSONB
            return checkpoints.c.metadata_.op("@>")(json.dumps(filter_dict))
        elif dialect == "mysql":
            # MySQL uses JSON_CONTAINS for complex types, direct comparison for primitives
            conditions = []
            for key, value in filter_dict.items():
                if isinstance(value, (dict, list)):
                    # For complex types, use JSON_CONTAINS
                    conditions.append(
                        func.json_contains(
                            checkpoints.c.metadata_,
                            json.dumps({key: value}),
                        )
                    )
                else:
                    # For primitives, json_extract returns raw values
                    conditions.append(
                        func.json_extract(checkpoints.c.metadata_, f"$.{key}") == value
                    )
            return and_(*conditions) if conditions else True
        else:
            # SQLite uses json_extract, which returns raw values for primitives
            conditions = []
            for key, value in filter_dict.items():
                # json_extract returns the raw value, not JSON-encoded
                conditions.append(
                    func.json_extract(checkpoints.c.metadata_, f"$.{key}") == value
                )
            return and_(*conditions) if conditions else True

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Get a checkpoint tuple from the database.

        Args:
            config: Configuration specifying which checkpoint to retrieve.

        Returns:
            The checkpoint tuple, or None if not found.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = get_checkpoint_id(config)
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")

        with self._session() as session:
            # Build query for checkpoint
            query = select(
                checkpoints.c.thread_id,
                checkpoints.c.checkpoint_ns,
                checkpoints.c.checkpoint_id,
                checkpoints.c.parent_checkpoint_id,
                checkpoints.c.type,
                checkpoints.c.checkpoint,
                checkpoints.c.metadata_,
            ).where(
                checkpoints.c.thread_id == thread_id,
                checkpoints.c.checkpoint_ns == checkpoint_ns,
            )

            if checkpoint_id:
                query = query.where(checkpoints.c.checkpoint_id == checkpoint_id)
            else:
                query = query.order_by(checkpoints.c.checkpoint_id.desc()).limit(1)

            result = session.execute(query).fetchone()
            if result is None:
                return None

            (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                parent_checkpoint_id,
                type_,
                checkpoint_data,
                metadata_data,
            ) = result

            # Get channel blobs
            channel_values = self._get_channel_values(
                session, thread_id, checkpoint_ns, checkpoint_data
            )

            # Get pending writes
            writes_query = (
                select(
                    checkpoint_writes.c.task_id,
                    checkpoint_writes.c.channel,
                    checkpoint_writes.c.type,
                    checkpoint_writes.c.blob,
                )
                .where(
                    checkpoint_writes.c.thread_id == thread_id,
                    checkpoint_writes.c.checkpoint_ns == checkpoint_ns,
                    checkpoint_writes.c.checkpoint_id == checkpoint_id,
                )
                .order_by(checkpoint_writes.c.task_id, checkpoint_writes.c.idx)
            )
            writes_result = session.execute(writes_query).fetchall()
            pending_writes = [
                (row[0], row[1], self.serde.loads_typed((row[2], row[3])))
                for row in writes_result
            ]

            # Build checkpoint with channel values
            checkpoint_dict = checkpoint_data if isinstance(checkpoint_data, dict) else json.loads(checkpoint_data)
            checkpoint_dict["channel_values"] = {
                **(checkpoint_dict.get("channel_values") or {}),
                **channel_values,
            }

            return CheckpointTuple(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": checkpoint_id,
                    }
                },
                checkpoint_dict,
                metadata_data if isinstance(metadata_data, dict) else json.loads(metadata_data) if metadata_data else {},
                (
                    {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": parent_checkpoint_id,
                        }
                    }
                    if parent_checkpoint_id
                    else None
                ),
                pending_writes,
            )

    def _get_channel_values(
        self,
        session: Session,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_data: dict[str, Any] | str,
    ) -> dict[str, Any]:
        """Get channel values from the blobs table."""
        checkpoint_dict = checkpoint_data if isinstance(checkpoint_data, dict) else json.loads(checkpoint_data)
        channel_versions = checkpoint_dict.get("channel_versions", {})

        if not channel_versions:
            return {}

        # Build a query to get all relevant blobs
        channel_values = {}
        for channel, version in channel_versions.items():
            blob_query = select(
                checkpoint_blobs.c.channel,
                checkpoint_blobs.c.type,
                checkpoint_blobs.c.blob,
            ).where(
                checkpoint_blobs.c.thread_id == thread_id,
                checkpoint_blobs.c.checkpoint_ns == checkpoint_ns,
                checkpoint_blobs.c.channel == channel,
                checkpoint_blobs.c.version == str(version),
            )
            blob_result = session.execute(blob_query).fetchone()
            if blob_result and blob_result[1] != "empty":
                channel_values[blob_result[0]] = self.serde.loads_typed(
                    (blob_result[1], blob_result[2])
                )

        return channel_values

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints from the database.

        Args:
            config: Configuration for filtering checkpoints.
            filter: Additional metadata filtering criteria.
            before: Only return checkpoints before this one.
            limit: Maximum number of checkpoints to return.

        Yields:
            Checkpoint tuples matching the criteria.
        """
        conditions, param_values = self._search_where(config, filter, before)

        # Handle metadata filter separately
        metadata_filter = None
        for pv in param_values:
            if isinstance(pv, tuple) and pv[0] == "metadata_filter":
                metadata_filter = pv[1]
                break

        with self._session() as session:
            query = select(
                checkpoints.c.thread_id,
                checkpoints.c.checkpoint_ns,
                checkpoints.c.checkpoint_id,
                checkpoints.c.parent_checkpoint_id,
                checkpoints.c.type,
                checkpoints.c.checkpoint,
                checkpoints.c.metadata_,
            )

            if conditions:
                query = query.where(and_(*conditions))

            if metadata_filter:
                query = query.where(self._build_metadata_filter(metadata_filter))

            query = query.order_by(checkpoints.c.checkpoint_id.desc())

            if limit:
                query = query.limit(limit)

            results = session.execute(query).fetchall()

            for row in results:
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    parent_checkpoint_id,
                    type_,
                    checkpoint_data,
                    metadata_data,
                ) = row

                # Get channel values
                channel_values = self._get_channel_values(
                    session, thread_id, checkpoint_ns, checkpoint_data
                )

                # Get pending writes
                writes_query = (
                    select(
                        checkpoint_writes.c.task_id,
                        checkpoint_writes.c.channel,
                        checkpoint_writes.c.type,
                        checkpoint_writes.c.blob,
                    )
                    .where(
                        checkpoint_writes.c.thread_id == thread_id,
                        checkpoint_writes.c.checkpoint_ns == checkpoint_ns,
                        checkpoint_writes.c.checkpoint_id == checkpoint_id,
                    )
                    .order_by(checkpoint_writes.c.task_id, checkpoint_writes.c.idx)
                )
                writes_result = session.execute(writes_query).fetchall()
                pending_writes = [
                    (r[0], r[1], self.serde.loads_typed((r[2], r[3])))
                    for r in writes_result
                ]

                # Build checkpoint
                checkpoint_dict = checkpoint_data if isinstance(checkpoint_data, dict) else json.loads(checkpoint_data)
                checkpoint_dict["channel_values"] = {
                    **(checkpoint_dict.get("channel_values") or {}),
                    **channel_values,
                }

                yield CheckpointTuple(
                    {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": checkpoint_id,
                        }
                    },
                    checkpoint_dict,
                    metadata_data if isinstance(metadata_data, dict) else json.loads(metadata_data) if metadata_data else {},
                    (
                        {
                            "configurable": {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                                "checkpoint_id": parent_checkpoint_id,
                            }
                        }
                        if parent_checkpoint_id
                        else None
                    ),
                    pending_writes,
                )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata_: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Save a checkpoint to the database.

        Args:
            config: Configuration for the checkpoint.
            checkpoint: The checkpoint to save.
            metadata_: Metadata for the checkpoint.
            new_versions: New channel versions.

        Returns:
            Updated configuration with the new checkpoint ID.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")

        # Separate blob values from inline values
        copy = checkpoint.copy()
        copy["channel_values"] = copy["channel_values"].copy()
        blob_values = {}
        for k, v in checkpoint["channel_values"].items():
            if v is None or isinstance(v, (str, int, float, bool)):
                pass
            else:
                blob_values[k] = copy["channel_values"].pop(k)

        with self._session() as session:
            # Insert blobs
            blob_versions = {k: v for k, v in new_versions.items() if k in blob_values}
            for channel, version in blob_versions.items():
                type_, blob = self.serde.dumps_typed(blob_values[channel])
                self._upsert_blob(
                    session,
                    thread_id,
                    checkpoint_ns,
                    channel,
                    str(version),
                    type_,
                    blob,
                )

            # Insert checkpoint
            serialized_metadata = self._serialize_metadata(config, metadata_)
            self._upsert_checkpoint(
                session,
                thread_id,
                checkpoint_ns,
                checkpoint["id"],
                parent_checkpoint_id,
                copy,
                json.loads(serialized_metadata),
            )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def _upsert_blob(
        self,
        session: Session,
        thread_id: str,
        checkpoint_ns: str,
        channel: str,
        version: str,
        type_: str,
        blob: bytes | None,
    ) -> None:
        """Upsert a blob into the checkpoint_blobs table."""
        dialect = self._get_dialect_name()

        if dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as pg_insert
            stmt = pg_insert(checkpoint_blobs).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                channel=channel,
                version=version,
                type=type_,
                blob=blob,
            ).on_conflict_do_nothing()
        elif dialect == "mysql":
            from sqlalchemy.dialects.mysql import insert as mysql_insert
            stmt = mysql_insert(checkpoint_blobs).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                channel=channel,
                version=version,
                type=type_,
                blob=blob,
            )
            stmt = stmt.on_duplicate_key_update(
                type=stmt.inserted.type,
                blob=stmt.inserted.blob,
            )
        else:
            # SQLite - use INSERT OR REPLACE
            stmt = sqlite.insert(checkpoint_blobs).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                channel=channel,
                version=version,
                type=type_,
                blob=blob,
            ).on_conflict_do_nothing()

        session.execute(stmt)

    def _upsert_checkpoint(
        self,
        session: Session,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        parent_checkpoint_id: str | None,
        checkpoint_data: dict[str, Any],
        metadata_data: dict[str, Any],
    ) -> None:
        """Upsert a checkpoint into the checkpoints table."""
        dialect = self._get_dialect_name()

        if dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as pg_insert
            stmt = pg_insert(checkpoints).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                checkpoint_id=checkpoint_id,
                parent_checkpoint_id=parent_checkpoint_id,
                checkpoint=checkpoint_data,
                metadata_=metadata_data,
            ).on_conflict_do_update(
                index_elements=["thread_id", "checkpoint_ns", "checkpoint_id"],
                set_={
                    "checkpoint": checkpoint_data,
                    "metadata_": metadata_data,
                },
            )
        elif dialect == "mysql":
            from sqlalchemy.dialects.mysql import insert as mysql_insert
            stmt = mysql_insert(checkpoints).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                checkpoint_id=checkpoint_id,
                parent_checkpoint_id=parent_checkpoint_id,
                checkpoint=checkpoint_data,
                metadata_=metadata_data,
            )
            stmt = stmt.on_duplicate_key_update(
                checkpoint=stmt.inserted.checkpoint,
                metadata_=stmt.inserted.metadata_,
            )
        else:
            # SQLite
            stmt = sqlite.insert(checkpoints).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                checkpoint_id=checkpoint_id,
                parent_checkpoint_id=parent_checkpoint_id,
                checkpoint=checkpoint_data,
                metadata_=metadata_data,
            ).on_conflict_do_update(
                index_elements=["thread_id", "checkpoint_ns", "checkpoint_id"],
                set_={
                    "checkpoint": checkpoint_data,
                    "metadata_": metadata_data,
                },
            )

        session.execute(stmt)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store intermediate writes linked to a checkpoint.

        Args:
            config: Configuration of the related checkpoint.
            writes: List of writes to store.
            task_id: Identifier for the task creating the writes.
            task_path: Path of the task creating the writes.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        with self._session() as session:
            for idx, (channel, value) in enumerate(writes):
                type_, blob = self.serde.dumps_typed(value)
                write_idx = WRITES_IDX_MAP.get(channel, idx)
                self._upsert_write(
                    session,
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    task_id,
                    task_path,
                    write_idx,
                    channel,
                    type_,
                    blob,
                    upsert=channel in WRITES_IDX_MAP,
                )

    def _upsert_write(
        self,
        session: Session,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        task_path: str,
        idx: int,
        channel: str,
        type_: str,
        blob: bytes,
        upsert: bool = False,
    ) -> None:
        """Upsert a write into the checkpoint_writes table."""
        dialect = self._get_dialect_name()

        if dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as pg_insert
            stmt = pg_insert(checkpoint_writes).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                checkpoint_id=checkpoint_id,
                task_id=task_id,
                task_path=task_path,
                idx=idx,
                channel=channel,
                type=type_,
                blob=blob,
            )
            if upsert:
                stmt = stmt.on_conflict_do_update(
                    index_elements=["thread_id", "checkpoint_ns", "checkpoint_id", "task_id", "idx"],
                    set_={
                        "channel": channel,
                        "type": type_,
                        "blob": blob,
                    },
                )
            else:
                stmt = stmt.on_conflict_do_nothing()
        elif dialect == "mysql":
            from sqlalchemy.dialects.mysql import insert as mysql_insert
            stmt = mysql_insert(checkpoint_writes).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                checkpoint_id=checkpoint_id,
                task_id=task_id,
                task_path=task_path,
                idx=idx,
                channel=channel,
                type=type_,
                blob=blob,
            )
            if upsert:
                stmt = stmt.on_duplicate_key_update(
                    channel=stmt.inserted.channel,
                    type=stmt.inserted.type,
                    blob=stmt.inserted.blob,
                )
            # For MySQL, on_duplicate_key_update with no changes acts like ignore
        else:
            # SQLite
            stmt = sqlite.insert(checkpoint_writes).values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                checkpoint_id=checkpoint_id,
                task_id=task_id,
                task_path=task_path,
                idx=idx,
                channel=channel,
                type=type_,
                blob=blob,
            )
            if upsert:
                stmt = stmt.on_conflict_do_update(
                    index_elements=["thread_id", "checkpoint_ns", "checkpoint_id", "task_id", "idx"],
                    set_={
                        "channel": channel,
                        "type": type_,
                        "blob": blob,
                    },
                )
            else:
                stmt = stmt.on_conflict_do_nothing()

        session.execute(stmt)

    def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints and writes for a thread.

        Args:
            thread_id: The thread ID to delete.
        """
        with self._session() as session:
            session.execute(
                delete(checkpoints).where(checkpoints.c.thread_id == thread_id)
            )
            session.execute(
                delete(checkpoint_blobs).where(checkpoint_blobs.c.thread_id == thread_id)
            )
            session.execute(
                delete(checkpoint_writes).where(checkpoint_writes.c.thread_id == thread_id)
            )

    # Async methods - raise NotImplementedError
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Async get_tuple is not supported. Use AsyncSQLAlchemySaver."""
        raise NotImplementedError(_AIO_ERROR_MSG)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ):
        """Async list is not supported. Use AsyncSQLAlchemySaver."""
        raise NotImplementedError(_AIO_ERROR_MSG)
        yield

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata_: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Async put is not supported. Use AsyncSQLAlchemySaver."""
        raise NotImplementedError(_AIO_ERROR_MSG)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Async put_writes is not supported. Use AsyncSQLAlchemySaver."""
        raise NotImplementedError(_AIO_ERROR_MSG)

    async def adelete_thread(self, thread_id: str) -> None:
        """Async delete_thread is not supported. Use AsyncSQLAlchemySaver."""
        raise NotImplementedError(_AIO_ERROR_MSG)


__all__ = ["SQLAlchemySaver"]
