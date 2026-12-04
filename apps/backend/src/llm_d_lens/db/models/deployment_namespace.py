"""``deployment_namespaces`` table: per-cluster cache of the deployment namespace pool.

Backs ``llm_d_lens.deploy.contracts.DeploymentPoolNamespace``. The Kubernetes
Lease ``lens-namespace-claim`` inside each pool namespace is the source of
truth for locking; these rows only cache the last observed state, the Lens
draft that holds the lock and why a namespace cannot be allocated.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from llm_d_lens.db.base import Base, DeclarativeDtoMixin, UTCDateTime
from llm_d_lens.deploy.contracts import DeploymentPoolNamespace


class DeploymentNamespaceRow(Base, DeclarativeDtoMixin):
    __tablename__ = "deployment_namespaces"
    dto_type = DeploymentPoolNamespace
    column_map = {
        name: name
        for name in (
            "number",
            "state",
            "exists",
            "holder_draft_id",
            "owner_user_id",
            "detail",
            "updated_at",
        )
    }

    def to_dto(self) -> DeploymentPoolNamespace:
        return DeploymentPoolNamespace(
            cluster_id=self.cluster_id, namespace=self.namespace, **{key: getattr(self, key) for key in self.column_map}
        )

    cluster_id: Mapped[str] = mapped_column(String(8), ForeignKey("clusters.id", ondelete="CASCADE"), primary_key=True)
    namespace: Mapped[str] = mapped_column(String(63), primary_key=True)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    state: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    exists: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    holder_draft_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    owner_user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
