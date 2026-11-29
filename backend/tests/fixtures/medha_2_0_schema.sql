-- Frozen SQLite schema from medha-2.0 commit 50758f9. No user data.
CREATE TABLE alembic_version (
	version_num VARCHAR(32) NOT NULL,
	CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num)
);
CREATE TABLE artifacts (
	id VARCHAR(36) NOT NULL,
	user_id VARCHAR(36) NOT NULL,
	project_id VARCHAR(36),
	conversation_id VARCHAR(36),
	name VARCHAR(180) NOT NULL,
	kind VARCHAR(48) NOT NULL,
	content TEXT NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE,
	FOREIGN KEY(project_id) REFERENCES projects (id) ON DELETE CASCADE,
	FOREIGN KEY(conversation_id) REFERENCES conversations (id) ON DELETE SET NULL
);
CREATE TABLE conversations (
	id VARCHAR(36) NOT NULL,
	user_id VARCHAR(36) NOT NULL,
	project_id VARCHAR(36),
	title VARCHAR(180) NOT NULL,
	mode VARCHAR(32) NOT NULL,
	model_name VARCHAR(160) NOT NULL,
	created_at DATETIME NOT NULL,
	updated_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE,
	FOREIGN KEY(project_id) REFERENCES projects (id) ON DELETE SET NULL
);
CREATE TABLE document_chunks (
	id VARCHAR(36) NOT NULL,
	document_id VARCHAR(36) NOT NULL,
	user_id VARCHAR(36) NOT NULL,
	project_id VARCHAR(36) NOT NULL,
	chunk_index INTEGER NOT NULL,
	page_number INTEGER,
	content TEXT NOT NULL,
	embedding JSON,
	PRIMARY KEY (id),
	FOREIGN KEY(document_id) REFERENCES documents (id) ON DELETE CASCADE,
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE,
	FOREIGN KEY(project_id) REFERENCES projects (id) ON DELETE CASCADE
);
CREATE TABLE documents (
	id VARCHAR(36) NOT NULL,
	user_id VARCHAR(36) NOT NULL,
	project_id VARCHAR(36) NOT NULL,
	filename VARCHAR(255) NOT NULL,
	extension VARCHAR(16) NOT NULL,
	size_bytes INTEGER NOT NULL,
	extracted_text TEXT NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE,
	FOREIGN KEY(project_id) REFERENCES projects (id) ON DELETE CASCADE
);
CREATE TABLE memories (
	id VARCHAR(36) NOT NULL,
	user_id VARCHAR(36) NOT NULL,
	project_id VARCHAR(36),
	label VARCHAR(120) NOT NULL,
	content TEXT NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE,
	FOREIGN KEY(project_id) REFERENCES projects (id) ON DELETE CASCADE
);
CREATE TABLE messages (
	id VARCHAR(36) NOT NULL,
	conversation_id VARCHAR(36) NOT NULL,
	role VARCHAR(16) NOT NULL,
	content TEXT NOT NULL,
	model_name VARCHAR(160) NOT NULL,
	input_tokens INTEGER,
	output_tokens INTEGER,
	sources JSON NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	FOREIGN KEY(conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
);
CREATE TABLE projects (
	id VARCHAR(36) NOT NULL,
	user_id VARCHAR(36) NOT NULL,
	name VARCHAR(120) NOT NULL,
	description TEXT NOT NULL,
	instructions TEXT NOT NULL,
	created_at DATETIME NOT NULL,
	updated_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE TABLE saved_papers (
	id VARCHAR(36) NOT NULL,
	project_id VARCHAR(36) NOT NULL,
	identity VARCHAR(64) NOT NULL,
	paper JSON NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	CONSTRAINT uq_saved_papers_project_identity UNIQUE (project_id, identity),
	FOREIGN KEY(project_id) REFERENCES projects (id) ON DELETE CASCADE
);
CREATE TABLE saved_searches (
	id VARCHAR(36) NOT NULL,
	project_id VARCHAR(36) NOT NULL,
	"query" VARCHAR(300) NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id),
	CONSTRAINT uq_saved_search_project_query UNIQUE (project_id, "query"),
	FOREIGN KEY(project_id) REFERENCES projects (id) ON DELETE CASCADE
);
CREATE TABLE users (
	id VARCHAR(36) NOT NULL,
	email VARCHAR(320) NOT NULL,
	password_hash VARCHAR(512) NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id)
);
CREATE INDEX ix_artifacts_conversation_id ON artifacts (conversation_id);
CREATE INDEX ix_artifacts_project_id ON artifacts (project_id);
CREATE INDEX ix_artifacts_user_id ON artifacts (user_id);
CREATE INDEX ix_conversations_project_id ON conversations (project_id);
CREATE INDEX ix_conversations_updated_at ON conversations (updated_at);
CREATE INDEX ix_conversations_user_id ON conversations (user_id);
CREATE INDEX ix_document_chunks_document_id ON document_chunks (document_id);
CREATE INDEX ix_document_chunks_project_id ON document_chunks (project_id);
CREATE INDEX ix_document_chunks_user_id ON document_chunks (user_id);
CREATE INDEX ix_documents_project_id ON documents (project_id);
CREATE INDEX ix_documents_user_id ON documents (user_id);
CREATE INDEX ix_memories_project_id ON memories (project_id);
CREATE INDEX ix_memories_user_id ON memories (user_id);
CREATE INDEX ix_messages_conversation_id ON messages (conversation_id);
CREATE INDEX ix_messages_created_at ON messages (created_at);
CREATE INDEX ix_projects_user_id ON projects (user_id);
CREATE INDEX ix_saved_papers_project_id ON saved_papers (project_id);
CREATE INDEX ix_saved_searches_project_id ON saved_searches (project_id);
CREATE UNIQUE INDEX ix_users_email ON users (email);
INSERT INTO alembic_version (version_num) VALUES ('0004_saved_searches');
