"""add lens namespace and component detections

Revision ID: d4f9b2e6a8c1
Revises: c3e8a1f5b7d2
Create Date: 2026-12-03

Phase 2 of the unified cluster namespace: one user-chosen namespace holds every
namespaced Lens component, and per-component detection results (skipped,
installed, version mismatch, admin required) are cached on the cluster. Both
columns are nullable so an existing row keeps working until it is re-registered.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "d4f9b2e6a8c1"
down_revision: str | Sequence[str] | None = "c3e8a1f5b7d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("clusters", sa.Column("lens_namespace", sa.String(length=63), nullable=True))
    op.add_column(
        "clusters",
        sa.Column(
            "component_detections",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("clusters", "component_detections")
    op.drop_column("clusters", "lens_namespace")
