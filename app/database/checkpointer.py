from functools import lru_cache

from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
from app.config.config import settings


@lru_cache(maxsize=1)
def get_checkpointer() -> PostgresSaver:
    """Create and initialize the PostgreSQL checkpointer."""

    database_url = settings.CHECKPOINT_DATABASE_URL

    pool: ConnectionPool[Connection[DictRow]] = ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=10,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        open=True,
    )

    checkpointer = PostgresSaver(pool)

    checkpointer.setup()

    return checkpointer
