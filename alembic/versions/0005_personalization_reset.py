"""Add a consent-bound cutoff for automatic reading memory."""

import sqlalchemy as sa

from alembic import op

revision = "0005_personalization_reset"
down_revision = "0004_user_blocking"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("personalization_reset_at", sa.DateTime(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("users", "personalization_reset_at")
