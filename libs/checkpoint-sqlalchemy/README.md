# LangGraph Checkpoint SQLAlchemy

A SQLAlchemy-based checkpoint saver for LangGraph that supports PostgreSQL, SQLite, and MySQL databases through a unified interface.

## Installation

```bash
pip install langgraph-checkpoint-sqlalchemy
```

For specific database backends, install with optional dependencies:

```bash
# PostgreSQL support
pip install langgraph-checkpoint-sqlalchemy[postgres]

# MySQL support
pip install langgraph-checkpoint-sqlalchemy[mysql]

# SQLite async support
pip install langgraph-checkpoint-sqlalchemy[sqlite]

# All backends
pip install langgraph-checkpoint-sqlalchemy[all]
```

## Usage

### Synchronous Usage

```python
from langgraph.checkpoint.sqlalchemy import SQLAlchemySaver
from langgraph.graph import StateGraph

# Create checkpointer with SQLite
memory = SQLAlchemySaver.from_conn_string("sqlite:///checkpoints.db")
memory.setup()

# Or with PostgreSQL
memory = SQLAlchemySaver.from_conn_string(
    "postgresql://user:pass@localhost/db"
)
memory.setup()

# Or with MySQL
memory = SQLAlchemySaver.from_conn_string(
    "mysql+pymysql://user:pass@localhost/db"
)
memory.setup()

# Use with a graph
builder = StateGraph(int)
builder.add_node("add_one", lambda x: x + 1)
builder.set_entry_point("add_one")
builder.set_finish_point("add_one")

graph = builder.compile(checkpointer=memory)
config = {"configurable": {"thread_id": "1"}}
result = graph.invoke(3, config)
```

### Asynchronous Usage

```python
from langgraph.checkpoint.sqlalchemy.aio import AsyncSQLAlchemySaver
from langgraph.graph import StateGraph

# Create async checkpointer with SQLite (requires aiosqlite)
memory = AsyncSQLAlchemySaver.from_conn_string(
    "sqlite+aiosqlite:///checkpoints.db"
)
await memory.setup()

# Or with PostgreSQL (requires asyncpg)
memory = AsyncSQLAlchemySaver.from_conn_string(
    "postgresql+asyncpg://user:pass@localhost/db"
)
await memory.setup()

# Or with MySQL (requires aiomysql)
memory = AsyncSQLAlchemySaver.from_conn_string(
    "mysql+aiomysql://user:pass@localhost/db"
)
await memory.setup()

# Use with a graph
builder = StateGraph(int)
builder.add_node("add_one", lambda x: x + 1)
builder.set_entry_point("add_one")
builder.set_finish_point("add_one")

graph = builder.compile(checkpointer=memory)
config = {"configurable": {"thread_id": "1"}}
result = await graph.ainvoke(3, config)
```

## Database Schema

The checkpointer creates three tables:

1. **checkpoints** - Stores checkpoint data and metadata
2. **checkpoint_blobs** - Stores serialized channel values
3. **checkpoint_writes** - Stores intermediate writes

The tables are created automatically when `setup()` is called.

## Features

- **Multi-database support**: Works with PostgreSQL, SQLite, and MySQL
- **Sync and async**: Both synchronous and asynchronous APIs
- **Metadata filtering**: Filter checkpoints by metadata
- **Thread isolation**: Checkpoints are isolated by thread ID
- **Namespace support**: Support for checkpoint namespaces

## License

MIT
