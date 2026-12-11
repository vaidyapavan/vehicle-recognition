from alembic import context
from sqlalchemy import create_engine

from src.config import settings
from src.db.models import Base

with create_engine(settings().database_url).connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()
