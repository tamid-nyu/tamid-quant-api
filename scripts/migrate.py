"""Apply studio/schema.sql to DATABASE_URL (idempotent). Usage: DATABASE_URL=... python scripts/migrate.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import db
db.migrate()
print('schema applied')
