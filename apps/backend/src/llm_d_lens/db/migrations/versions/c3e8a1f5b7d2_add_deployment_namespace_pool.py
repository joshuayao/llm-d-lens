"""add deployment namespace pool

Revision ID: c3e8a1f5b7d2
Revises: a93d7f20c461
Create Date: 2026-12-03

Additive table caching the per-cluster ``lens-deploy-NN`` namespace pool. The
Kubernetes Lease in each namespace stays authoritative for locking.

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c3e8a1f5b7d2"
down_revision: str | Sequence[str] | None = "a93d7f20c461"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "deployment_namespaces",
        sa.Column("cluster_id", sa.String(length=8), nullable=False),
        sa.Column("namespace", sa.String(length=63), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("state", sa.String(length=32), nullable=False),
        sa.Column("exists", sa.Boolean(), nullable=False),
        sa.Column("holder_draft_id", sa.String(length=64), nullable=True),
        sa.Column("owner_user_id", sa.String(length=36), nullable=True),
        sa.Column("detail", sa.Text(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["cluster_id"], ["clusters.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["owner_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("cluster_id", "namespace"),
    )
    op.create_index(op.f("ix_deployment_namespaces_state"), "deployment_namespaces", ["state"], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f("ix_deployment_namespaces_state"), table_name="deployment_namespaces")
    op.drop_table("deployment_namespaces")
