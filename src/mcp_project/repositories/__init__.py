"""Phase 6: SQLite repositories. Each module here owns the SQL for one
group of related tables (database.py's own schema) - no investigation or
business logic lives in this package, only persistence. Callers are
stores (finding_store.py/ai_investigation_store.py/verification_store.py),
services (project_investigation_orchestrator.py, fix_verification_engine.py
via server.py), and the investigation-history MCP tools - never a raw
sqlite3 call from anywhere outside repositories/ or database.py itself.
"""
