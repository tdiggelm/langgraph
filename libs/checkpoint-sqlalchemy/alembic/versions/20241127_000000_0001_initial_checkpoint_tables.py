"""Initial checkpoint tables.

Revision ID: 0001
Revises:
Create Date: 2024-11-27 00:00:00.000000

This migration creates the initial schema for the langgraph-checkpoint-sqlalchemy
checkpoint saver. It includes four tables:

1. checkpoint_migrations - Tracks schema versions
2. checkpoints - Stores checkpoint data with metadata
3. checkpoint_blobs - Stores channel values as binary blobs
4. checkpoint_writes - Stores intermediate writes during execution
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create checkpoint_migrations table
    op.create_table(
        "checkpoint_migrations",
        sa.Column("v", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("v"),
    )

    # Create checkpoints table
    op.create_table(
        "checkpoints",
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column("checkpoint_ns", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("checkpoint_id", sa.String(length=255), nullable=False),
        sa.Column("parent_checkpoint_id", sa.String(length=255), nullable=True),
        sa.Column("type", sa.String(length=255), nullable=True),
        sa.Column("checkpoint", sa.JSON(), nullable=False),
        sa.Column("metadata_", sa.JSON(), nullable=False, server_default="{}"),
        sa.PrimaryKeyConstraint("thread_id", "checkpoint_ns", "checkpoint_id"),
    )
    op.create_index(
        "ix_checkpoints_thread_id",
        "checkpoints",
        ["thread_id"],
        unique=False,
    )

    # Create checkpoint_blobs table
    op.create_table(
        "checkpoint_blobs",
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column("checkpoint_ns", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("channel", sa.String(length=255), nullable=False),
        sa.Column("version", sa.String(length=255), nullable=False),
        sa.Column("type", sa.String(length=255), nullable=False),
        sa.Column("blob", sa.LargeBinary(), nullable=True),
        sa.PrimaryKeyConstraint("thread_id", "checkpoint_ns", "channel", "version"),
    )
    op.create_index(
        "ix_checkpoint_blobs_thread_id",
        "checkpoint_blobs",
        ["thread_id"],
        unique=False,
    )

    # Create checkpoint_writes table
    op.create_table(
        "checkpoint_writes",
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column("checkpoint_ns", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("checkpoint_id", sa.String(length=255), nullable=False),
        sa.Column("task_id", sa.String(length=255), nullable=False),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("channel", sa.String(length=255), nullable=False),
        sa.Column("type", sa.String(length=255), nullable=True),
        sa.Column("blob", sa.LargeBinary(), nullable=False),
        sa.Column("task_path", sa.Text(), nullable=False, server_default=""),
        sa.PrimaryKeyConstraint("thread_id", "checkpoint_ns", "checkpoint_id", "task_id", "idx"),
    )
    op.create_index(
        "ix_checkpoint_writes_thread_id",
        "checkpoint_writes",
        ["thread_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_checkpoint_writes_thread_id", table_name="checkpoint_writes")
    op.drop_table("checkpoint_writes")
    op.drop_index("ix_checkpoint_blobs_thread_id", table_name="checkpoint_blobs")
    op.drop_table("checkpoint_blobs")
    op.drop_index("ix_checkpoints_thread_id", table_name="checkpoints")
    op.drop_table("checkpoints")
    op.drop_table("checkpoint_migrations")
