"""Both supported dialects can express the new durable worker schema."""
import pytest
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.schema import CreateTable

from app.agent.models import AgentEvent, AgentRun, AgentStep


@pytest.mark.parametrize("dialect", [postgresql.dialect(), sqlite.dialect()])
@pytest.mark.parametrize("model", [AgentRun, AgentStep, AgentEvent])
def test_agent_schema_has_portable_owner_and_sequence_constraints(dialect, model):
    ddl = str(CreateTable(model.__table__).compile(dialect=dialect))
    assert "CREATE TABLE " + model.__tablename__ in ddl
    assert "PRIMARY KEY" in ddl
    assert "FOREIGN KEY" in ddl
    if model is AgentStep:
        assert "UNIQUE (run_id, sequence)" in ddl
