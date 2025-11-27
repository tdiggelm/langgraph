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

### Using Environment Variables

For production environments, you can configure the database URL via environment variable:

```python
import os
from langgraph.checkpoint.sqlalchemy import SQLAlchemySaver

# Set the environment variable (or set it in your deployment config)
os.environ["LANGGRAPH_CHECKPOINT_URL"] = "postgresql://user:pass@localhost/db"

# Create checkpointer from environment
memory = SQLAlchemySaver.from_env()
memory.setup()

# Or use a custom environment variable name
os.environ["MY_DATABASE_URL"] = "postgresql://user:pass@localhost/db"
memory = SQLAlchemySaver.from_env(env_var="MY_DATABASE_URL")
memory.setup()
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

The checkpointer creates four tables:

1. **checkpoint_migrations** - Tracks schema versions
2. **checkpoints** - Stores checkpoint data and metadata
3. **checkpoint_blobs** - Stores serialized channel values
4. **checkpoint_writes** - Stores intermediate writes

### Development: Automatic Setup

For development and simple use cases, tables are created automatically when `setup()` is called:

```python
memory = SQLAlchemySaver.from_conn_string("sqlite:///checkpoints.db")
memory.setup()  # Creates tables automatically
```

### Production: Alembic Migrations

For production environments, we recommend using Alembic migrations for better control over schema changes.

Install with migration support:

```bash
pip install langgraph-checkpoint-sqlalchemy[migrations]
```

#### Running Migrations

1. Copy the alembic configuration to your project or reference it from the package:

```bash
# Set your database URL
export LANGGRAPH_CHECKPOINT_URL="postgresql://user:pass@localhost/db"

# Navigate to the package directory or copy alembic files to your project
cd /path/to/langgraph-checkpoint-sqlalchemy

# Run migrations
alembic upgrade head
```

2. Or generate SQL scripts for manual review:

```bash
# Generate SQL without executing
alembic upgrade head --sql > migration.sql

# Review and execute manually
psql -d yourdb -f migration.sql
```

#### Integrating with Your Project

To integrate the migrations into your own Alembic setup:

1. Copy the migration files from `alembic/versions/` to your project's migrations directory
2. Update the revision chain if you have existing migrations
3. Import the metadata in your `env.py`:

```python
from langgraph.checkpoint.sqlalchemy.base import metadata as checkpoint_metadata

# Combine with your own metadata if needed
target_metadata = checkpoint_metadata
```

## Features

- **Multi-database support**: Works with PostgreSQL, SQLite, and MySQL
- **Sync and async**: Both synchronous and asynchronous APIs
- **Metadata filtering**: Filter checkpoints by metadata
- **Thread isolation**: Checkpoints are isolated by thread ID
- **Namespace support**: Support for checkpoint namespaces

## License

MIT
