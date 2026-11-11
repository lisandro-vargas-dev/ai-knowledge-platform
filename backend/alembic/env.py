import asyncio
from logging.config import fileConfig
import os
import socket
import sys
from pathlib import Path

from sqlalchemy import engine_from_config, pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

if sys.platform == "win32":
    def _loopback_socketpair_permitted() -> bool:
        """Return True if loopback TCP connections are permitted in this environment."""
        lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        csock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            lsock.bind(("127.0.0.1", 0))
            lsock.listen(1)
            csock.settimeout(0.2)
            csock.connect(lsock.getsockname())
            return True
        except OSError:
            return False
        finally:
            csock.close()
            lsock.close()

    if _loopback_socketpair_permitted():
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    else:
        import _overlapped

        class _DummyWakeupSocket:
            """No-op socket placeholder when loopback TCP self-pipes are blocked."""

            def fileno(self) -> int:
                return -1

            def close(self) -> None:
                pass

        class _SandboxSafeProactorEventLoop(asyncio.ProactorEventLoop):
            """ProactorEventLoop that uses IOCP wakeup instead of socket.socketpair()."""

            def _make_self_pipe(self) -> None:
                self._wakeup_ov = _overlapped.Overlapped(0)
                self._ssock = _DummyWakeupSocket()  # type: ignore[assignment]
                self._csock = _DummyWakeupSocket()  # type: ignore[assignment]
                self._internal_fds += 1

            def _close_self_pipe(self) -> None:
                super()._close_self_pipe()
                self._wakeup_ov = None

            def _loop_self_reading(self, f=None) -> None:
                return

            def _write_to_self(self) -> None:
                proactor = self._proactor
                ov = getattr(self, "_wakeup_ov", None)
                if proactor is not None and ov is not None:
                    _overlapped.PostQueuedCompletionStatus(
                        proactor._iocp, 0, 0, ov.address
                    )

        class _SandboxSafeProactorPolicy(asyncio.WindowsProactorEventLoopPolicy):
            """Event loop policy returning IOCP-wakeup ProactorEventLoop instances."""

            def new_event_loop(self) -> asyncio.AbstractEventLoop:
                return _SandboxSafeProactorEventLoop()

        asyncio.set_event_loop_policy(_SandboxSafeProactorPolicy())

# Ensure backend root is on sys.path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from app.config import get_settings
from app.db.base import Base
import app.models  # noqa: F401

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Set database URL dynamically from application settings
settings = get_settings()
config.set_main_option("sqlalchemy.url", settings.database_url)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url") or ""
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=url.startswith("sqlite"),
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=(connection.dialect.name == "sqlite"),
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """In this scenario we need to create an Engine
    and associate a connection with the context.

    """

    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    url = config.get_main_option("sqlalchemy.url") or ""
    if "+aiosqlite" not in url and "+asyncpg" not in url:
        connectable = engine_from_config(
            config.get_section(config.config_ini_section, {}),
            prefix="sqlalchemy.",
            poolclass=pool.NullPool,
        )
        with connectable.connect() as connection:
            do_run_migrations(connection)
        connectable.dispose()
        return

    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
