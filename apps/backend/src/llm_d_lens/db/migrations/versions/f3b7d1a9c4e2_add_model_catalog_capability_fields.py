"""add model catalog capability fields

Revision ID: f3b7d1a9c4e2
Revises: d4f9b2e6a8c1
Create Date: 2026-12-22

Additive model capability metadata on catalog entries. All four columns are
nullable so existing rows keep working without a backfill; built-in entries
receive their values from the shared metadata file.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "f3b7d1a9c4e2"
down_revision: str | Sequence[str] | None = "d4f9b2e6a8c1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "model_catalog_entries",
        sa.Column(
            "input_types",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
    )
    op.add_column(
        "model_catalog_entries",
        sa.Column(
            "output_types",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
    )
    op.add_column("model_catalog_entries", sa.Column("max_output_tokens", sa.Integer(), nullable=True))
    op.add_column("model_catalog_entries", sa.Column("parameters_b", sa.Float(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("model_catalog_entries", "parameters_b")
    op.drop_column("model_catalog_entries", "max_output_tokens")
    op.drop_column("model_catalog_entries", "output_types")
    op.drop_column("model_catalog_entries", "input_types")
