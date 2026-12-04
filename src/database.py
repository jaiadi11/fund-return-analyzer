"""Database engine, session management, and transaction handling."""

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Generator, Optional
from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.schema import Base

load_dotenv()


def get_default_database_path() -> Path:
    """Return default SQLite database file path in the project root."""
    return Path(__file__).resolve().parent.parent / "analyzer.db"


def get_database_url(custom_url: Optional[str] = None) -> str:
    """
    Resolve database connection URL.
    Order of precedence:
    1. custom_url argument
    2. DATABASE_URL environment variable
    3. Default SQLite file in project root
    """
    if custom_url:
        return custom_url
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    default_path = get_default_database_path()
    return f"sqlite:///{default_path.as_posix()}"


def create_db_engine(db_url: Optional[str] = None) -> Engine:
    """Create SQLAlchemy engine with SQLite foreign key enforcement."""
    url = get_database_url(db_url)
    engine = create_engine(
        url,
        echo=False,
        future=True,
    )

    # Enable foreign keys for SQLite connections
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Initialize schema by creating all defined tables."""
    Base.metadata.create_all(bind=engine)


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a configured sessionmaker bound to the given engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


@contextmanager
def get_session(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Provide a transactional scope around a series of operations."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
