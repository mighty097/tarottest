"""Persist structured pipeline output with each draft version."""

import sqlalchemy as sa
from sqlalchemy import inspect

from alembic import op

revision = "0002_structured_interpretation"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    request_columns = {column["name"] for column in inspect(op.get_bind()).get_columns("requests")}
    if "sensitive_flag" not in request_columns:
        op.add_column(
            "requests",
            sa.Column("sensitive_flag", sa.Boolean(), nullable=False, server_default=sa.false()),
        )
    if "sensitive_reviewed" not in request_columns:
        op.add_column(
            "requests",
            sa.Column(
                "sensitive_reviewed", sa.Boolean(), nullable=False, server_default=sa.false()
            ),
        )
    existing = {column["name"] for column in inspect(op.get_bind()).get_columns("interpretations")}
    if "pipeline" not in existing:
        op.add_column(
            "interpretations",
            sa.Column("pipeline", sa.String(length=20), nullable=False, server_default="legacy"),
        )
    if "structured" not in existing:
        op.add_column("interpretations", sa.Column("structured", sa.JSON(), nullable=True))
    if "facts" not in existing:
        op.add_column("interpretations", sa.Column("facts", sa.JSON(), nullable=True))
    if "metrics" not in existing:
        op.add_column("interpretations", sa.Column("metrics", sa.JSON(), nullable=True))
    if "telegram_html" not in existing:
        op.add_column("interpretations", sa.Column("telegram_html", sa.JSON(), nullable=True))
    if "flag_details" not in existing:
        op.add_column("interpretations", sa.Column("flag_details", sa.JSON(), nullable=True))
    if "generated_text" not in existing:
        op.add_column("interpretations", sa.Column("generated_text", sa.Text(), nullable=True))
    if "edit_stats" not in existing:
        op.add_column("interpretations", sa.Column("edit_stats", sa.JSON(), nullable=True))


def downgrade() -> None:
    existing = {column["name"] for column in inspect(op.get_bind()).get_columns("interpretations")}
    for name in (
        "flag_details",
        "edit_stats",
        "generated_text",
        "telegram_html",
        "metrics",
        "facts",
        "structured",
        "pipeline",
    ):
        if name in existing:
            op.drop_column("interpretations", name)
    request_columns = {column["name"] for column in inspect(op.get_bind()).get_columns("requests")}
    for name in ("sensitive_reviewed", "sensitive_flag"):
        if name in request_columns:
            op.drop_column("requests", name)
