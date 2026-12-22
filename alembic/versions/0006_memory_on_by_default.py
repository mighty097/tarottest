"""Enable reading personalization by default and backfill existing users."""

from alembic import op

revision = "0006_memory_on_by_default"
down_revision = "0005_personalization_reset"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("UPDATE users SET personalization_enabled = 1")


def downgrade() -> None:
    op.execute("UPDATE users SET personalization_enabled = 0")
