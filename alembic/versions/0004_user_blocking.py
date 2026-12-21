"""Allow administrators to block individual clients."""

import sqlalchemy as sa

from alembic import op

revision = "0004_user_blocking"
down_revision = "0003_user_memory_feedback"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("is_blocked", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    op.drop_column("users", "is_blocked")
