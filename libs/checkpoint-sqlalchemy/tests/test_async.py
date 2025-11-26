# type: ignore
"""Tests for async SQLAlchemy checkpoint saver."""

import tempfile
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    EXCLUDED_METADATA_KEYS,
    Checkpoint,
    CheckpointMetadata,
    create_checkpoint,
    empty_checkpoint,
)

from langgraph.checkpoint.sqlalchemy.aio import AsyncSQLAlchemySaver


def _exclude_keys(config: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in config.items() if k not in EXCLUDED_METADATA_KEYS}


@asynccontextmanager
async def _saver():
    """Create an async SQLite-based checkpoint saver for testing."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    conn_string = f"sqlite+aiosqlite:///{db_path}"
    saver = AsyncSQLAlchemySaver.from_conn_string(conn_string)
    await saver.setup()
    try:
        yield saver
    finally:
        import os
        try:
            os.unlink(db_path)
        except Exception:
            pass


@pytest.fixture
def test_data():
    """Fixture providing test data for checkpoint tests."""
    config_1: RunnableConfig = {
        "configurable": {
            "thread_id": "thread-1",
            "checkpoint_id": "1",
            "checkpoint_ns": "",
        }
    }
    config_2: RunnableConfig = {
        "configurable": {
            "thread_id": "thread-2",
            "checkpoint_id": "2",
            "checkpoint_ns": "",
        }
    }
    config_3: RunnableConfig = {
        "configurable": {
            "thread_id": "thread-2",
            "checkpoint_id": "2-inner",
            "checkpoint_ns": "inner",
        }
    }

    chkpnt_1: Checkpoint = empty_checkpoint()
    chkpnt_2: Checkpoint = create_checkpoint(chkpnt_1, {}, 1)
    chkpnt_3: Checkpoint = empty_checkpoint()

    metadata_1: CheckpointMetadata = {
        "source": "input",
        "step": 2,
        "score": 1,
    }
    metadata_2: CheckpointMetadata = {
        "source": "loop",
        "step": 1,
        "score": None,
    }
    metadata_3: CheckpointMetadata = {}

    return {
        "configs": [config_1, config_2, config_3],
        "checkpoints": [chkpnt_1, chkpnt_2, chkpnt_3],
        "metadata": [metadata_1, metadata_2, metadata_3],
    }


@pytest.mark.asyncio
async def test_put_get(test_data) -> None:
    """Test basic put and get operations."""
    async with _saver() as saver:
        config = test_data["configs"][0]
        checkpoint = test_data["checkpoints"][0]
        metadata = test_data["metadata"][0]

        # Put a checkpoint
        saved_config = await saver.aput(config, checkpoint, metadata, {})

        # Verify the returned config
        assert saved_config["configurable"]["thread_id"] == config["configurable"]["thread_id"]
        assert saved_config["configurable"]["checkpoint_id"] == checkpoint["id"]

        # Get the checkpoint back
        result = await saver.aget_tuple(saved_config)
        assert result is not None
        assert result.checkpoint["id"] == checkpoint["id"]
        assert result.metadata["source"] == metadata["source"]
        assert result.metadata["step"] == metadata["step"]


@pytest.mark.asyncio
async def test_combined_metadata(test_data) -> None:
    """Test that metadata from config is combined with checkpoint metadata."""
    async with _saver() as saver:
        config = {
            "configurable": {
                "thread_id": "thread-2",
                "checkpoint_ns": "",
                "__super_private_key": "super_private_value",
            },
            "metadata": {"run_id": "my_run_id"},
        }
        chkpnt: Checkpoint = create_checkpoint(empty_checkpoint(), {}, 1)
        metadata: CheckpointMetadata = {
            "source": "loop",
            "step": 1,
            "score": None,
        }
        await saver.aput(config, chkpnt, metadata, {})
        checkpoint = await saver.aget_tuple(config)
        assert checkpoint.metadata == {
            **metadata,
            "run_id": "my_run_id",
        }


@pytest.mark.asyncio
async def test_search(test_data) -> None:
    """Test listing and filtering checkpoints."""
    async with _saver() as saver:
        configs = test_data["configs"]
        checkpoints = test_data["checkpoints"]
        metadata = test_data["metadata"]

        await saver.aput(configs[0], checkpoints[0], metadata[0], {})
        await saver.aput(configs[1], checkpoints[1], metadata[1], {})
        await saver.aput(configs[2], checkpoints[2], metadata[2], {})

        # Search by 1 key
        query_1 = {"source": "input"}
        search_results_1 = [item async for item in saver.alist(None, filter=query_1)]
        assert len(search_results_1) == 1
        assert search_results_1[0].metadata["source"] == "input"

        # Search by step
        query_2 = {"step": 1}
        search_results_2 = [item async for item in saver.alist(None, filter=query_2)]
        assert len(search_results_2) == 1
        assert search_results_2[0].metadata["step"] == 1

        # Search by no keys, return all checkpoints
        query_3: dict[str, Any] = {}
        search_results_3 = [item async for item in saver.alist(None, filter=query_3)]
        assert len(search_results_3) == 3

        # No match
        query_4 = {"source": "update", "step": 1}
        search_results_4 = [item async for item in saver.alist(None, filter=query_4)]
        assert len(search_results_4) == 0

        # Search by thread_id (defaults to checkpoints across all namespaces)
        search_results_5 = [
            item async for item in saver.alist({"configurable": {"thread_id": "thread-2"}})
        ]
        assert len(search_results_5) == 2
        assert {
            search_results_5[0].config["configurable"]["checkpoint_ns"],
            search_results_5[1].config["configurable"]["checkpoint_ns"],
        } == {"", "inner"}


@pytest.mark.asyncio
async def test_list_with_limit(test_data) -> None:
    """Test listing checkpoints with a limit."""
    async with _saver() as saver:
        configs = test_data["configs"]
        checkpoints = test_data["checkpoints"]
        metadata = test_data["metadata"]

        await saver.aput(configs[0], checkpoints[0], metadata[0], {})
        await saver.aput(configs[1], checkpoints[1], metadata[1], {})
        await saver.aput(configs[2], checkpoints[2], metadata[2], {})

        # List with limit
        results = [item async for item in saver.alist(None, limit=2)]
        assert len(results) == 2


@pytest.mark.asyncio
async def test_list_with_before(test_data) -> None:
    """Test listing checkpoints before a specific checkpoint."""
    async with _saver() as saver:
        # Create checkpoints with sequential IDs
        config = {
            "configurable": {
                "thread_id": "thread-1",
                "checkpoint_ns": "",
            }
        }

        chkpnt_1 = empty_checkpoint()
        config = await saver.aput(config, chkpnt_1, {"source": "input", "step": 0}, {})

        chkpnt_2 = create_checkpoint(chkpnt_1, {}, 1)
        config = await saver.aput(config, chkpnt_2, {"source": "loop", "step": 1}, {})

        chkpnt_3 = create_checkpoint(chkpnt_2, {}, 2)
        config = await saver.aput(config, chkpnt_3, {"source": "loop", "step": 2}, {})

        # List all checkpoints
        all_results = [
            item async for item in saver.alist({"configurable": {"thread_id": "thread-1"}})
        ]
        assert len(all_results) == 3

        # List checkpoints before the last one
        before_config = {"configurable": {"checkpoint_id": chkpnt_3["id"]}}
        before_results = [
            item
            async for item in saver.alist(
                {"configurable": {"thread_id": "thread-1"}}, before=before_config
            )
        ]
        assert len(before_results) == 2


@pytest.mark.asyncio
async def test_parent_config(test_data) -> None:
    """Test that parent config is correctly set."""
    async with _saver() as saver:
        config = {
            "configurable": {
                "thread_id": "thread-1",
                "checkpoint_ns": "",
            }
        }

        # First checkpoint has no parent
        chkpnt_1 = empty_checkpoint()
        config = await saver.aput(config, chkpnt_1, {"source": "input", "step": 0}, {})
        result_1 = await saver.aget_tuple(config)
        assert result_1.parent_config is None

        # Second checkpoint has first as parent
        chkpnt_2 = create_checkpoint(chkpnt_1, {}, 1)
        config = await saver.aput(config, chkpnt_2, {"source": "loop", "step": 1}, {})
        result_2 = await saver.aget_tuple(config)
        assert result_2.parent_config is not None
        assert result_2.parent_config["configurable"]["checkpoint_id"] == chkpnt_1["id"]


@pytest.mark.asyncio
async def test_put_writes(test_data) -> None:
    """Test storing intermediate writes."""
    async with _saver() as saver:
        config = {
            "configurable": {
                "thread_id": "thread-1",
                "checkpoint_ns": "",
            }
        }

        chkpnt = empty_checkpoint()
        config = await saver.aput(config, chkpnt, {"source": "input", "step": 0}, {})

        # Put some writes
        await saver.aput_writes(
            config,
            [("channel1", "value1"), ("channel2", {"key": "value"})],
            task_id="task-1",
        )

        # Get the checkpoint and verify writes are present
        result = await saver.aget_tuple(config)
        assert result.pending_writes is not None
        assert len(result.pending_writes) == 2

        # Verify write contents
        writes_dict = {w[1]: w[2] for w in result.pending_writes}
        assert writes_dict["channel1"] == "value1"
        assert writes_dict["channel2"] == {"key": "value"}


@pytest.mark.asyncio
async def test_delete_thread(test_data) -> None:
    """Test deleting all checkpoints for a thread."""
    async with _saver() as saver:
        configs = test_data["configs"]
        checkpoints = test_data["checkpoints"]
        metadata = test_data["metadata"]

        # Put checkpoints for different threads
        await saver.aput(configs[0], checkpoints[0], metadata[0], {})  # thread-1
        await saver.aput(configs[1], checkpoints[1], metadata[1], {})  # thread-2
        await saver.aput(configs[2], checkpoints[2], metadata[2], {})  # thread-2

        # Verify all checkpoints exist
        all_results = [item async for item in saver.alist(None)]
        assert len(all_results) == 3

        # Delete thread-2
        await saver.adelete_thread("thread-2")

        # Verify only thread-1 checkpoints remain
        remaining = [item async for item in saver.alist(None)]
        assert len(remaining) == 1
        assert remaining[0].config["configurable"]["thread_id"] == "thread-1"


@pytest.mark.asyncio
async def test_channel_values_with_blobs(test_data) -> None:
    """Test storing and retrieving complex channel values that require blob storage."""
    async with _saver() as saver:
        config = {
            "configurable": {
                "thread_id": "thread-1",
                "checkpoint_ns": "",
            }
        }

        # Create a checkpoint with complex channel values
        chkpnt = empty_checkpoint()
        chkpnt["channel_values"] = {
            "simple_string": "hello",
            "simple_int": 42,
            "complex_dict": {"nested": {"key": "value"}, "list": [1, 2, 3]},
            "complex_list": [{"a": 1}, {"b": 2}],
        }
        chkpnt["channel_versions"] = {
            "simple_string": "1.0",
            "simple_int": "1.0",
            "complex_dict": "1.0",
            "complex_list": "1.0",
        }

        # Store with new versions for the complex values
        new_versions = {
            "complex_dict": "1.0",
            "complex_list": "1.0",
        }
        config = await saver.aput(config, chkpnt, {"source": "input", "step": 0}, new_versions)

        # Retrieve and verify
        result = await saver.aget_tuple(config)
        assert result.checkpoint["channel_values"]["simple_string"] == "hello"
        assert result.checkpoint["channel_values"]["simple_int"] == 42
        assert result.checkpoint["channel_values"]["complex_dict"] == {
            "nested": {"key": "value"},
            "list": [1, 2, 3],
        }
        assert result.checkpoint["channel_values"]["complex_list"] == [{"a": 1}, {"b": 2}]


@pytest.mark.asyncio
async def test_get_nonexistent_checkpoint() -> None:
    """Test getting a checkpoint that doesn't exist."""
    async with _saver() as saver:
        config = {
            "configurable": {
                "thread_id": "nonexistent-thread",
                "checkpoint_ns": "",
            }
        }
        result = await saver.aget_tuple(config)
        assert result is None


@pytest.mark.asyncio
async def test_get_latest_checkpoint() -> None:
    """Test that aget_tuple returns the latest checkpoint when no checkpoint_id is specified."""
    async with _saver() as saver:
        config = {
            "configurable": {
                "thread_id": "thread-1",
                "checkpoint_ns": "",
            }
        }

        # Create multiple checkpoints
        chkpnt_1 = empty_checkpoint()
        await saver.aput(config, chkpnt_1, {"source": "input", "step": 0}, {})

        chkpnt_2 = create_checkpoint(chkpnt_1, {}, 1)
        await saver.aput(
            {
                "configurable": {
                    **config["configurable"],
                    "checkpoint_id": chkpnt_1["id"],
                }
            },
            chkpnt_2,
            {"source": "loop", "step": 1},
            {},
        )

        # Get without checkpoint_id should return latest
        result = await saver.aget_tuple(config)
        assert result.checkpoint["id"] == chkpnt_2["id"]


@pytest.mark.asyncio
async def test_checkpoint_namespace() -> None:
    """Test that checkpoints in different namespaces are isolated."""
    async with _saver() as saver:
        thread_id = "thread-1"

        # Create checkpoint in default namespace
        config_default = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
            }
        }
        chkpnt_default = empty_checkpoint()
        await saver.aput(config_default, chkpnt_default, {"source": "input", "step": 0}, {})

        # Create checkpoint in 'inner' namespace
        config_inner = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "inner",
            }
        }
        chkpnt_inner = empty_checkpoint()
        await saver.aput(config_inner, chkpnt_inner, {"source": "input", "step": 0}, {})

        # Verify they are separate
        result_default = await saver.aget_tuple(config_default)
        result_inner = await saver.aget_tuple(config_inner)

        assert result_default.checkpoint["id"] == chkpnt_default["id"]
        assert result_inner.checkpoint["id"] == chkpnt_inner["id"]
        assert result_default.checkpoint["id"] != result_inner.checkpoint["id"]
