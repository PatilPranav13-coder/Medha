from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.models import Base

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


if settings.database_url.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
elif settings.database_url.startswith("postgresql"):
    @event.listens_for(engine, "connect")
    def _register_pgvector(dbapi_connection, _connection_record) -> None:
        from pgvector.psycopg2 import register_vector

        try:
            register_vector(dbapi_connection)
        except Exception:
            # The first local startup may create the extension after opening
            # this connection; init_db registers it again after CREATE EXTENSION.
            dbapi_connection.rollback()


def init_db() -> None:
    if settings.environment != "production":
        with engine.begin() as connection:
            if connection.dialect.name == "postgresql":
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                from pgvector.psycopg2 import register_vector

                register_vector(connection.connection.driver_connection)
        # Only bootstrap empty development databases. Creating new tables in an older
        # schema here would leave a partially applied upgrade for Alembic.
        if not inspect(engine).has_table("users"):
            Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    for table in Base.metadata.sorted_tables:
        if table.name not in tables:
            raise RuntimeError("Database schema is missing. Apply the Alembic migrations before startup.")
        actual = {column["name"] for column in inspector.get_columns(table.name)}
        if not set(table.columns.keys()).issubset(actual):
            raise RuntimeError("Database schema is outdated. Run: python -m alembic -c backend/alembic.ini upgrade head")
    if settings.environment == "production":
        if "alembic_version" not in inspector.get_table_names():
            raise RuntimeError("Apply the Alembic migrations before starting a production workspace.")
        with engine.connect() as connection:
            revisions = set(connection.execute(text("SELECT version_num FROM alembic_version")).scalars())
        if revisions != {"0017_unify_public_workspaces"}:
            raise RuntimeError("Apply all database migrations before starting the production workspace.")


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
