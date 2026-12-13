from __future__ import annotations

from logging.config import fileConfig
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alembic import context
from sqlalchemy import engine_from_config, pool, text

from app.core.config import settings
from app.models import Base
from app.intelligence import models as intelligence_models  # noqa: F401
from app.workflows import models as workflow_models  # noqa: F401 - register migration metadata
from app.factory import models as factory_models  # noqa: F401
from app.factory import telemetry as factory_telemetry  # noqa: F401
from app.gateway import models as gateway_models  # noqa: F401
from app.agent import models as agent_models  # noqa: F401
from app.agent.tools import models as agent_tool_models  # noqa: F401
from app.agent.verify import models as verification_models  # noqa: F401
from app.sandbox import models as sandbox_models  # noqa: F401

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
config.set_main_option("sqlalchemy.url", settings.database_url.replace("%", "%%"))
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(url=settings.database_url, target_metadata=target_metadata, literal_binds=True, dialect_opts={"paramstyle": "named"}, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(config.get_section(config.config_ini_section, {}), prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        if connection.dialect.name == "postgresql":
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            connection.commit()
        context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
