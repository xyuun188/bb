from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from config.settings import settings
from core.runtime_data_retention_contract import (
    RUNTIME_DATA_RETENTION_SOURCE,
    RUNTIME_DATA_RETENTION_VERSION,
)
from core.training_contracts import (
    AUTHORITATIVE_EXPERT_MEMORY_SOURCE,
    AUTHORITATIVE_TRADE_OUTCOME_AUTHORITY,
    AUTHORITATIVE_TRADE_OUTCOME_VERSION,
    SHADOW_LABEL_HORIZONS_MINUTES,
    SHADOW_LABEL_VERSION,
)
from core.training_feature_snapshot import (
    TRAINING_FEATURE_SNAPSHOT_VERSION,
    postgres_training_feature_snapshot_functions,
)
from models.base import Base

_engine = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None
_session_gate: asyncio.Semaphore | None = None
_session_gate_limit: int | None = None
logger = structlog.get_logger(__name__)
# A version bump must re-project every stored snapshot, so the repair key is
# derived from the target compaction version instead of a frozen date string.
_SHADOW_TRAINING_REPAIR_KEY = f"shadow-training-provenance.v{TRAINING_FEATURE_SNAPSHOT_VERSION}"
SHADOW_EXECUTABLE_TRAINING_INDEX_NAME = "idx_shadow_backtests_executable_training"
SHADOW_EXECUTABLE_TRAINING_INDEX_DDL = (
    f"CREATE INDEX IF NOT EXISTS {SHADOW_EXECUTABLE_TRAINING_INDEX_NAME} "
    "ON shadow_backtests (label_version, horizon_minutes, created_at DESC, id DESC) "
    "INCLUDE (decision_id) "
    "WHERE status = 'completed' "
    "AND long_return_pct IS NOT NULL AND short_return_pct IS NOT NULL "
    "AND ((training_feature_snapshot->>'historical_market_path_only')::boolean IS NULL "
    "OR (training_feature_snapshot->>'historical_market_path_only')::boolean IS FALSE)"
)
# v2 also carries label_version and horizon_minutes, which every training
# count filters on.  Without them in the predicate the planner used the index
# but still de-toasted all 560k matching JSON documents to evaluate those two
# conditions (19.45 s on production), so the 12-second scheduler read budget
# cancelled every automatic retraining run.
SHADOW_CRYPTO_TRAINING_INDEX_NAME = "idx_shadow_backtests_crypto_training_v2"
# The query predicate must match the index predicate exactly; otherwise the
# planner still chooses the index but must de-toast every matching row's
# JSON document to evaluate the extra filter, which took 51 seconds.
SHADOW_CRYPTO_TRAINING_INDEX_DDL = (
    f"CREATE INDEX IF NOT EXISTS {SHADOW_CRYPTO_TRAINING_INDEX_NAME} "
    "ON shadow_backtests (label_version, horizon_minutes, created_at DESC, id DESC) "
    "INCLUDE (decision_id) "
    "WHERE status = 'completed' "
    "AND long_return_pct IS NOT NULL AND short_return_pct IS NOT NULL "
    f"AND label_version = '{SHADOW_LABEL_VERSION}' "
    f"AND horizon_minutes IN ({', '.join(str(value) for value in SHADOW_LABEL_HORIZONS_MINUTES)}) "
    "AND (CAST(jsonb_extract_path_text(training_feature_snapshot, 'historical_market_path_only') AS BOOLEAN) IS NULL "
    "OR CAST(jsonb_extract_path_text(training_feature_snapshot, 'historical_market_path_only') AS BOOLEAN) IS FALSE) "
    "AND jsonb_extract_path_text(training_feature_snapshot, 'market_fact', 'native_identity', "
    "'contract_spec', 'inst_category') = '1'"
)


def _session_gate_capacity() -> int:
    """Return the per-process database concurrency budget.

    SQLAlchemy's pool capacity is shared by several independent background
    workers.  Letting every worker race directly for ``pool_size +
    max_overflow`` turns a short burst into pool timeouts, which then drops
    training samples and authoritative sync work.  Keep a smaller cooperative
    budget in front of the pool so callers wait in asyncio instead of
    consuming overflow connections.
    """

    try:
        raw_pool_capacity = max(
            int(settings.database_pool_size or 0),
            1,
        ) + max(
            int(settings.database_max_overflow or 0),
            0,
        )
    except (TypeError, ValueError):
        raw_pool_capacity = 1
    configured = getattr(settings, "database_session_concurrency", None)
    try:
        value = int(configured)
    except (TypeError, ValueError):
        value = 0
    if value <= 0:
        try:
            pool_size = max(int(settings.database_pool_size or 0), 1)
        except (TypeError, ValueError):
            pool_size = 1
        try:
            max_overflow = max(int(settings.database_max_overflow or 0), 0)
        except (TypeError, ValueError):
            max_overflow = 0
        value = min(pool_size + max_overflow, 24)
    return max(1, min(value, raw_pool_capacity))


def _get_session_gate() -> asyncio.Semaphore:
    """Return the lazily-created process-wide session concurrency gate."""

    global _session_gate, _session_gate_limit
    limit = _session_gate_capacity()
    if _session_gate is None or _session_gate_limit != limit:
        _session_gate = asyncio.Semaphore(limit)
        _session_gate_limit = limit
    return _session_gate


async def _acquire_session_slot() -> asyncio.Semaphore:
    gate = _get_session_gate()
    await gate.acquire()
    return gate


async def _close_session_uncancelled(session: AsyncSession) -> None:
    """Finish an AsyncSession close even when the owning task is cancelled."""

    close = getattr(session, "close", None)
    if not callable(close):
        # A few unit tests intentionally use a minimal session double that
        # only models execute/rollback.  There is no underlying connection to
        # close in that case.
        return
    current = asyncio.current_task()
    cancellation_count = int(current.cancelling()) if current is not None else 0
    if current is not None and cancellation_count:
        # A task cancelled while leaving an async context can immediately
        # re-raise CancelledError at every following await.  Temporarily clear
        # the count so the database driver's close handshake can finish.
        uncancel = getattr(current, "uncancel", None)
        if callable(uncancel):
            for _ in range(cancellation_count):
                uncancel()
    try:
        await close()
    except Exception as exc:
        logger.debug("async session close failed", error=type(exc).__name__)
    finally:
        if current is not None and cancellation_count:
            # Preserve the caller's cancellation semantics after the resource
            # has been released.  The next await/return observes CancelledError
            # as it would have without this cleanup guard.
            for _ in range(cancellation_count):
                current.cancel()


async def get_engine():
    global _engine
    if _engine is None:
        is_sqlite = "sqlite" in settings.database_url
        engine_kwargs: dict[str, Any] = {"echo": False}
        if is_sqlite:
            engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30.0}
            # SQLite is used by tests and one-shot maintenance jobs.  A pooled
            # aiosqlite connection can outlive the event loop by a callback turn
            # and emit a ResourceWarning during teardown.  NullPool closes each
            # connection with its owning session, which is the lifecycle these
            # short-lived processes actually need.
            engine_kwargs["poolclass"] = NullPool
        else:
            # Market, position, training, and reconciliation work concurrently.
            # The old implicit 5+10 pool could queue a simple open-position read
            # for SQLAlchemy's default 30 seconds during a busy round.
            engine_kwargs["pool_size"] = max(int(settings.database_pool_size or 0), 1)
            engine_kwargs["max_overflow"] = max(int(settings.database_max_overflow or 0), 0)
            engine_kwargs["pool_timeout"] = max(
                float(settings.database_pool_timeout_seconds or 0.0),
                5.0,
            )
            # Production PostgreSQL connections can be closed by the server or
            # network while they are idle. Probe a connection before handing it
            # back to a request and recycle older connections before that happens.
            engine_kwargs["pool_pre_ping"] = True
            engine_kwargs["pool_recycle"] = 300
        _engine = create_async_engine(settings.database_url, **engine_kwargs)
        if is_sqlite:
            _configure_sqlite_engine(_engine)
    return _engine


def _configure_sqlite_engine(engine: Any) -> None:
    """Apply SQLite pragmas to every pooled connection."""

    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA busy_timeout = 30000")
            cursor.execute("PRAGMA journal_mode = WAL")
        finally:
            cursor.close()


async def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    global _sessionmaker
    if _sessionmaker is None:
        engine = await get_engine()
        _sessionmaker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return _sessionmaker


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    gate = await _acquire_session_slot()
    try:
        maker = await get_sessionmaker()
        async with maker() as session:
            try:
                yield session
                await session.commit()
            except BaseException:
                await session.rollback()
                raise
            finally:
                # Cancellation can interrupt AsyncSession.__aexit__ before the
                # aiosqlite connection has been returned.  Shield the final
                # close so short-lived workers cannot leak a connection into
                # loop teardown.
                await _close_session_uncancelled(session)
    finally:
        gate.release()


@asynccontextmanager
async def get_session_ctx() -> AsyncGenerator[AsyncSession, None]:
    gate = await _acquire_session_slot()
    try:
        maker = await get_sessionmaker()
        async with maker() as session:
            try:
                yield session
                await session.commit()
            except BaseException:
                await session.rollback()
                raise
            finally:
                await _close_session_uncancelled(session)
    finally:
        gate.release()


@asynccontextmanager
async def get_read_session_ctx(
    *,
    statement_timeout_ms: int = 12_000,
    idle_transaction_timeout_ms: int = 15_000,
    transaction_isolation: str | None = None,
) -> AsyncGenerator[AsyncSession, None]:
    """Open a bounded read-only transaction and always release it promptly."""

    # Long-running, read-only training exports may scan the immutable history
    # view.  They opt in through an environment variable so ordinary API and
    # dashboard reads keep the strict 12-second cancellation budget.
    if statement_timeout_ms == 12_000:
        try:
            statement_timeout_ms = int(
                os.environ.get("BB_TRAINING_READ_STATEMENT_TIMEOUT_MS", "12000")
            )
        except (TypeError, ValueError):
            statement_timeout_ms = 12_000
    if idle_transaction_timeout_ms == 15_000:
        try:
            idle_transaction_timeout_ms = int(
                os.environ.get("BB_TRAINING_IDLE_TRANSACTION_TIMEOUT_MS", "15000")
            )
        except (TypeError, ValueError):
            idle_transaction_timeout_ms = 15_000

    gate = await _acquire_session_slot()
    try:
        maker = await get_sessionmaker()
        async with maker() as session:
            try:
                if "postgresql" in settings.database_url:
                    normalized_isolation = str(transaction_isolation or "").strip().upper()
                    if normalized_isolation:
                        # This must be the first statement in the transaction.  Keep
                        # the accepted values explicit so a caller cannot inject SQL.
                        allowed_isolations = {
                            "REPEATABLE READ READ ONLY",
                            "SERIALIZABLE READ ONLY",
                        }
                        if normalized_isolation not in allowed_isolations:
                            raise ValueError(
                                f"unsupported read transaction isolation: {transaction_isolation!r}"
                            )
                        await session.execute(
                            text(f"SET TRANSACTION ISOLATION LEVEL {normalized_isolation}")
                        )
                        session.info["bb_consistent_read_snapshot_started"] = True
                    statement_timeout = max(int(statement_timeout_ms), 100)
                    idle_timeout = max(int(idle_transaction_timeout_ms), 100)
                    # Transaction-local limits protect the shared pool from a
                    # cancelled browser request without constraining writes,
                    # migrations, or model training connections.
                    await session.execute(
                        text("SELECT set_config('statement_timeout', :value, true)"),
                        {"value": f"{statement_timeout}ms"},
                    )
                    await session.execute(
                        text(
                            "SELECT set_config('idle_in_transaction_session_timeout', :value, true)"
                        ),
                        {"value": f"{idle_timeout}ms"},
                    )
                yield session
            finally:
                # SELECT starts a transaction in PostgreSQL.  Roll it back even
                # after a successful response, and especially after cancellation,
                # so a pooled connection is never left idle in transaction.
                # Detach already-loaded ORM rows first: rollback expires them, but
                # callers intentionally build response/strategy state after the
                # context closes.
                expunge_all = getattr(session, "expunge_all", None)
                if callable(expunge_all):
                    expunge_all()
                try:
                    await session.rollback()
                except Exception as exc:
                    # A dropped connection is already unusable; do not mask the
                    # original request error while returning it to the pool.
                    logger.debug(
                        "database session rollback skipped",
                        error=type(exc).__name__,
                    )
                finally:
                    await _close_session_uncancelled(session)
    finally:
        gate.release()


async def init_db(*, migrate_schema: bool = True) -> None:
    """Initialize database access and, by default, apply the owned schema migration.

    Read-only services such as the Dashboard must verify that PostgreSQL is
    reachable, but they do not own schema changes.  Keeping their startup out
    of the migration lock prevents a Dashboard restart from waiting behind a
    concurrent trading-service migration.
    """
    import models.account  # noqa: F401 - register account tables in metadata
    import models.dashboard_auth  # noqa: F401 - register dashboard auth tables
    import models.decision  # noqa: F401 - register decision tables in metadata
    import models.experiment  # noqa: F401 - register immutable experiment tables
    import models.learning  # noqa: F401 - register learning tables in metadata
    import models.market_data  # noqa: F401 - register market tables in metadata
    import models.news  # noqa: F401 - register news/social tables in metadata
    import models.promotion  # noqa: F401 - register promotion evidence tables
    import models.risk  # noqa: F401 - register risk tables in metadata
    import models.runtime_config  # noqa: F401 - register runtime configuration snapshots
    import models.secure_config  # noqa: F401 - register encrypted config tables
    import models.trade  # noqa: F401 - register trade tables in metadata
    import models.trading_control  # noqa: F401 - register cross-process operator commands

    engine = await get_engine()
    if not migrate_schema:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return

    async with engine.begin() as conn:
        await _lock_schema_migration_if_needed(conn)
        await conn.run_sync(Base.metadata.create_all)
        if "sqlite" in settings.database_url:
            await conn.execute(text("PRAGMA busy_timeout = 30000"))
            await conn.execute(text("PRAGMA journal_mode = WAL"))
            result = await conn.execute(text("PRAGMA table_info(ai_decisions)"))
            columns = {row[1] for row in result.fetchall()}
            if "execution_reason" not in columns:
                await conn.execute(
                    text("ALTER TABLE ai_decisions ADD COLUMN execution_reason TEXT")
                )
            if "analysis_type" not in columns:
                await conn.execute(
                    text("ALTER TABLE ai_decisions ADD COLUMN analysis_type VARCHAR(20)")
                )
            await conn.execute(
                text("""
                    UPDATE ai_decisions
                    SET execution_reason = CASE
                        WHEN action = 'hold' THEN 'AI 选择观望，未提交订单。'
                        ELSE execution_reason
                    END
                    WHERE was_executed = 0
                      AND (execution_reason IS NULL OR execution_reason = '')
                    """)
            )
            await conn.execute(
                text("""
                    UPDATE ai_decisions
                    SET analysis_type = CASE
                        WHEN lower(coalesce(json_extract(raw_llm_response, '$.analysis_type'), '')) IN
                             ('position', 'position_review', 'holding', 'holdings')
                             THEN 'position'
                        WHEN lower(coalesce(json_extract(raw_llm_response, '$.analysis_type'), '')) IN
                             ('market', 'market_scan', 'symbol_scan')
                             THEN 'market'
                        WHEN json_type(raw_llm_response, '$.position_review_policy') IS NOT NULL
                             OR json_type(raw_llm_response, '$.position_review') IS NOT NULL
                             OR action IN ('close_long', 'close_short')
                             THEN 'position'
                        ELSE 'market'
                    END
                    WHERE model_name = 'ensemble_trader'
                      AND (analysis_type IS NULL OR analysis_type = '')
                    """)
            )
            result = await conn.execute(text("PRAGMA table_info(trade_reflections)"))
            reflection_columns = {row[1] for row in result.fetchall()}
            if "closed_at" not in reflection_columns:
                await conn.execute(
                    text("ALTER TABLE trade_reflections ADD COLUMN closed_at DATETIME")
                )
            await conn.execute(
                text("""
                    UPDATE trade_reflections
                    SET closed_at = (
                        SELECT positions.closed_at
                        FROM positions
                        WHERE positions.id = trade_reflections.position_id
                    )
                    WHERE closed_at IS NULL
                      AND position_id IS NOT NULL
                    """)
            )
        elif "postgresql" in settings.database_url:
            # PostgreSQL deployments must receive the same historical
            # analysis-type normalization as SQLite.  Without this backfill,
            # the opening funnel's canonical query silently drops all rows
            # written before analysis_type became mandatory.
            await conn.execute(
                text("""
                    UPDATE ai_decisions
                    SET analysis_type = CASE
                        WHEN lower(coalesce(raw_llm_response->>'analysis_type', '')) IN
                             ('position', 'position_review', 'holding', 'holdings')
                             THEN 'position'
                        WHEN lower(coalesce(raw_llm_response->>'analysis_type', '')) IN
                             ('market', 'market_scan', 'symbol_scan', 'entry_candidate')
                             THEN 'market'
                        WHEN raw_llm_response->'position_review_policy' IS NOT NULL
                             OR raw_llm_response->'position_review' IS NOT NULL
                             OR action IN ('close_long', 'close_short', 'reduce',
                                           'partial_close', 'full_close')
                             THEN 'position'
                        ELSE 'market'
                    END
                    WHERE model_name = 'ensemble_trader'
                      AND (analysis_type IS NULL OR analysis_type = '')
                    """)
            )
        await _ensure_trade_fact_columns(conn)
        await _drop_removed_expert_memory_policy_columns(conn)
        await _delete_non_authoritative_expert_memories(conn)
        await _drop_removed_model_performance_snapshots_table(conn)
        await _ensure_ai_decision_model_health_columns(conn)
        await _ensure_ai_decision_idempotency_column(conn)
        await _ensure_shadow_backtest_training_snapshot_columns(conn)
        await _ensure_runtime_data_retention_columns(conn)
        await _ensure_runtime_audit_indexes(conn)
        await _repair_duplicate_exchange_order_facts_once(conn)
        await _ensure_trade_fact_indexes(conn)
        await _ensure_okx_account_bill_indexes(conn)
        await _ensure_okx_position_history_column_widths(conn)
        await _ensure_okx_history_evidence_clock(conn)
        await _ensure_okx_position_history_indexes(conn)
        if "sqlite" in settings.database_url:
            for ddl in [
                "CREATE INDEX IF NOT EXISTS idx_ai_decisions_mode_created ON ai_decisions (is_paper, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_ai_decisions_model_mode_created ON ai_decisions (model_name, is_paper, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_ai_decisions_executed_mode_created ON ai_decisions (was_executed, is_paper, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_ai_decisions_analysis_mode_created ON ai_decisions (analysis_type, is_paper, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_orders_mode_created ON orders (execution_mode, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_orders_decision_id_created ON orders (decision_id, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_positions_mode_open_created ON positions (execution_mode, is_open, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_positions_mode_closed_created ON positions (execution_mode, is_open, closed_at DESC, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_positions_mode_symbol_side ON positions (execution_mode, symbol, side)",
                "CREATE INDEX IF NOT EXISTS idx_trade_reflections_closed_created ON trade_reflections (closed_at DESC, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_shadow_backtests_model_mode_created ON shadow_backtests (model_name, execution_mode, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_strategy_events_mode_created ON strategy_learning_events (execution_mode, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_strategy_events_profile_created ON strategy_learning_events (profile_id, execution_mode, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_strategy_events_type_status ON strategy_learning_events (event_type, event_status, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_strategy_events_symbol_action ON strategy_learning_events (symbol, action, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_strategy_profile_snapshots_profile ON strategy_profile_snapshots (execution_mode, profile_id, version)",
                "CREATE INDEX IF NOT EXISTS idx_strategy_profile_snapshots_active ON strategy_profile_snapshots (execution_mode, is_active, created_at DESC)",
                "CREATE INDEX IF NOT EXISTS idx_dashboard_users_username ON dashboard_users (username)",
                "CREATE INDEX IF NOT EXISTS idx_dashboard_users_email ON dashboard_users (email)",
                "CREATE INDEX IF NOT EXISTS idx_secure_settings_key ON secure_settings (key)",
                "CREATE INDEX IF NOT EXISTS idx_secure_setting_audit_key_created ON secure_setting_audit (key, created_at DESC)",
            ]:
                await conn.execute(text(ddl))


async def _lock_schema_migration_if_needed(conn: Any) -> None:
    """Serialize PostgreSQL startup DDL across split services.

    Paper trading, dashboard, and helper scripts can start at nearly the same
    time after deployment.  Each process calls init_db(), and PostgreSQL can
    deadlock when concurrent CREATE/ALTER/CREATE INDEX statements touch the same
    tables in different orders.  A transaction-level advisory lock keeps startup
    idempotent while preserving the normal SQLite path used by tests/local runs.
    """

    if "postgresql" not in settings.database_url:
        return
    await conn.execute(text("SELECT pg_advisory_xact_lock(hashtext('bb:init_db_schema'))"))


async def _drop_removed_expert_memory_policy_columns(conn: Any) -> None:
    """Permanently remove expert-memory fields that once changed live policy."""

    if "postgresql" in settings.database_url:
        existing = await _postgres_table_columns(conn, "expert_memories")
        for name in ("confidence_adjustment", "position_size_multiplier"):
            if name in existing:
                await conn.execute(text(f"ALTER TABLE expert_memories DROP COLUMN {name}"))
        return

    if "sqlite" not in settings.database_url:
        return
    result = await conn.execute(text("PRAGMA table_info(expert_memories)"))
    existing = {str(row[1]) for row in result.fetchall()}
    for name in ("confidence_adjustment", "position_size_multiplier"):
        if name in existing:
            await conn.execute(text(f"ALTER TABLE expert_memories DROP COLUMN {name}"))


async def _delete_non_authoritative_expert_memories(conn: Any) -> None:
    """Permanently remove expert memories not backed by a complete OKX outcome."""

    params = {
        "source": AUTHORITATIVE_EXPERT_MEMORY_SOURCE,
        "authority": AUTHORITATIVE_TRADE_OUTCOME_AUTHORITY,
        "version": AUTHORITATIVE_TRADE_OUTCOME_VERSION,
    }
    if "postgresql" in settings.database_url:
        await conn.execute(
            text("""
                DELETE FROM expert_memories
                WHERE NOT (
                    COALESCE(extra::jsonb ->> 'source', '') = :source
                    AND COALESCE(extra::jsonb ->> 'authority_level', '') = :authority
                    AND COALESCE(extra::jsonb ->> 'outcome_version', '') = :version
                    AND extra::jsonb -> 'production_evidence_eligible' = 'true'::jsonb
                    AND extra::jsonb -> 'cost_complete' = 'true'::jsonb
                    AND BTRIM(COALESCE(extra::jsonb ->> 'outcome_id', '')) <> ''
                    AND BTRIM(COALESCE(extra::jsonb ->> 'outcome_fingerprint', '')) <> ''
                )
                """),
            params,
        )
        return
    if "sqlite" in settings.database_url:
        await conn.execute(
            text("""
                DELETE FROM expert_memories
                WHERE NOT (
                    json_valid(extra)
                    AND COALESCE(json_extract(extra, '$.source'), '') = :source
                    AND COALESCE(json_extract(extra, '$.authority_level'), '') = :authority
                    AND COALESCE(json_extract(extra, '$.outcome_version'), '') = :version
                    AND json_type(extra, '$.production_evidence_eligible') = 'true'
                    AND json_type(extra, '$.cost_complete') = 'true'
                    AND TRIM(COALESCE(json_extract(extra, '$.outcome_id'), '')) <> ''
                    AND TRIM(COALESCE(json_extract(extra, '$.outcome_fingerprint'), '')) <> ''
                )
                """),
            params,
        )


async def _drop_removed_model_performance_snapshots_table(conn: Any) -> None:
    """Remove the obsolete single-model competition snapshot table."""

    await conn.execute(text("DROP TABLE IF EXISTS model_performance_snapshots"))


async def _ensure_trade_fact_columns(conn: Any) -> None:
    """Backfill lightweight trade fact linkage columns for existing databases."""

    if "sqlite" in settings.database_url:
        result = await conn.execute(text("PRAGMA table_info(positions)"))
        position_columns = {row[1] for row in result.fetchall()}
        sqlite_position_columns = {
            "okx_inst_id": "VARCHAR(64)",
            "okx_pos_id": "VARCHAR(100)",
            "entry_exchange_order_id": "VARCHAR(500)",
            "close_exchange_order_id": "VARCHAR(500)",
            "close_fill_pnl": "FLOAT",
            "entry_fee": "FLOAT",
            "close_fee": "FLOAT",
            "funding_fee": "FLOAT",
            "settlement_status": "VARCHAR(40)",
            "settlement_source": "VARCHAR(80)",
            "settlement_synced_at": "DATETIME",
            "settlement_raw": "JSON",
            "current_management_contract": "JSON",
        }
        for name, column_type in sqlite_position_columns.items():
            if name not in position_columns:
                await conn.execute(text(f"ALTER TABLE positions ADD COLUMN {name} {column_type}"))
        result = await conn.execute(text("PRAGMA table_info(orders)"))
        order_columns = {row[1] for row in result.fetchall()}
        sqlite_order_columns = {
            "okx_inst_id": "VARCHAR(64)",
            "okx_trade_ids": "TEXT",
            "okx_fill_contracts": "FLOAT",
            "okx_fill_pnl": "FLOAT",
            "okx_state": "VARCHAR(40)",
            "okx_sync_status": "VARCHAR(40)",
            "okx_synced_at": "DATETIME",
            "okx_last_error": "VARCHAR(500)",
            "okx_raw_fills": "JSON",
        }
        for name, column_type in sqlite_order_columns.items():
            if name not in order_columns:
                await conn.execute(text(f"ALTER TABLE orders ADD COLUMN {name} {column_type}"))
        return

    if "postgresql" in settings.database_url:
        position_columns = await _postgres_table_columns(conn, "positions")
        postgres_position_columns = {
            "okx_inst_id": "ALTER TABLE positions ADD COLUMN okx_inst_id VARCHAR(64)",
            "okx_pos_id": "ALTER TABLE positions ADD COLUMN okx_pos_id VARCHAR(100)",
            "entry_exchange_order_id": (
                "ALTER TABLE positions ADD COLUMN entry_exchange_order_id VARCHAR(500)"
            ),
            "close_exchange_order_id": (
                "ALTER TABLE positions ADD COLUMN close_exchange_order_id VARCHAR(500)"
            ),
            "close_fill_pnl": "ALTER TABLE positions ADD COLUMN close_fill_pnl DOUBLE PRECISION",
            "entry_fee": "ALTER TABLE positions ADD COLUMN entry_fee DOUBLE PRECISION",
            "close_fee": "ALTER TABLE positions ADD COLUMN close_fee DOUBLE PRECISION",
            "funding_fee": "ALTER TABLE positions ADD COLUMN funding_fee DOUBLE PRECISION",
            "settlement_status": "ALTER TABLE positions ADD COLUMN settlement_status VARCHAR(40)",
            "settlement_source": "ALTER TABLE positions ADD COLUMN settlement_source VARCHAR(80)",
            "settlement_synced_at": (
                "ALTER TABLE positions ADD COLUMN settlement_synced_at TIMESTAMP WITH TIME ZONE"
            ),
            "settlement_raw": "ALTER TABLE positions ADD COLUMN settlement_raw JSONB",
            "current_management_contract": (
                "ALTER TABLE positions ADD COLUMN current_management_contract JSONB"
            ),
        }
        for name, ddl in postgres_position_columns.items():
            if name not in position_columns:
                await conn.execute(text(ddl))
        if "entry_exchange_order_id" in position_columns:
            await conn.execute(
                text(
                    """
                    DO $$
                    BEGIN
                        IF EXISTS (
                            SELECT 1
                            FROM information_schema.columns
                            WHERE table_schema = current_schema()
                              AND table_name = 'positions'
                              AND column_name = 'entry_exchange_order_id'
                              AND (
                                  character_maximum_length IS NULL
                                  OR character_maximum_length < 500
                              )
                        ) THEN
                            ALTER TABLE positions
                            ALTER COLUMN entry_exchange_order_id TYPE VARCHAR(500);
                        END IF;
                    END $$;
                    """
                )
            )

        order_columns = await _postgres_table_columns(conn, "orders")
        postgres_order_columns = {
            "okx_inst_id": "ALTER TABLE orders ADD COLUMN okx_inst_id VARCHAR(64)",
            "okx_trade_ids": "ALTER TABLE orders ADD COLUMN okx_trade_ids TEXT",
            "okx_fill_contracts": (
                "ALTER TABLE orders ADD COLUMN okx_fill_contracts DOUBLE PRECISION"
            ),
            "okx_fill_pnl": "ALTER TABLE orders ADD COLUMN okx_fill_pnl DOUBLE PRECISION",
            "okx_state": "ALTER TABLE orders ADD COLUMN okx_state VARCHAR(40)",
            "okx_sync_status": "ALTER TABLE orders ADD COLUMN okx_sync_status VARCHAR(40)",
            "okx_synced_at": (
                "ALTER TABLE orders ADD COLUMN okx_synced_at TIMESTAMP WITH TIME ZONE"
            ),
            "okx_last_error": "ALTER TABLE orders ADD COLUMN okx_last_error VARCHAR(500)",
            "okx_raw_fills": "ALTER TABLE orders ADD COLUMN okx_raw_fills JSONB",
        }
        for name, ddl in postgres_order_columns.items():
            if name not in order_columns:
                await conn.execute(text(ddl))
        if "okx_trade_ids" in order_columns:
            await conn.execute(
                text(
                    """
                    DO $$
                    BEGIN
                        IF EXISTS (
                            SELECT 1
                            FROM information_schema.columns
                            WHERE table_schema = current_schema()
                              AND table_name = 'orders'
                              AND column_name = 'okx_trade_ids'
                              AND data_type <> 'text'
                        ) THEN
                            ALTER TABLE orders
                            ALTER COLUMN okx_trade_ids TYPE TEXT;
                        END IF;
                    END $$;
                    """
                )
            )


async def _ensure_trade_fact_indexes(conn: Any) -> None:
    index_ddls = (
        (
            "idx_positions_okx_inst_side",
            "CREATE INDEX IF NOT EXISTS idx_positions_okx_inst_side ON positions (okx_inst_id, side)",
        ),
        (
            "idx_positions_entry_exchange_order",
            "CREATE INDEX IF NOT EXISTS idx_positions_entry_exchange_order ON positions (entry_exchange_order_id)",
        ),
        (
            "idx_positions_close_exchange_order",
            "CREATE INDEX IF NOT EXISTS idx_positions_close_exchange_order ON positions (close_exchange_order_id)",
        ),
        (
            "idx_positions_closed_scan",
            "CREATE INDEX IF NOT EXISTS idx_positions_closed_scan ON positions (is_open, closed_at DESC, id DESC)",
        ),
        (
            "idx_positions_created_scan",
            "CREATE INDEX IF NOT EXISTS idx_positions_created_scan ON positions (created_at DESC, id DESC)",
        ),
        (
            "idx_positions_open_created_scan",
            "CREATE INDEX IF NOT EXISTS idx_positions_open_created_scan ON positions (is_open, created_at DESC, id DESC)",
        ),
        (
            "idx_orders_filled_exchange_scan",
            "CREATE INDEX IF NOT EXISTS idx_orders_filled_exchange_scan ON orders (status, filled_at DESC, id DESC)",
        ),
        (
            "idx_orders_decision_side_scan",
            "CREATE INDEX IF NOT EXISTS idx_orders_decision_side_scan ON orders (decision_id, side, status, filled_at DESC)",
        ),
        (
            "idx_orders_exchange_order_id",
            "CREATE INDEX IF NOT EXISTS idx_orders_exchange_order_id ON orders (exchange_order_id)",
        ),
        (
            "uq_orders_execution_exchange_fact",
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_orders_execution_exchange_fact "
            "ON orders (execution_mode, exchange_order_id) "
            "WHERE exchange_order_id IS NOT NULL "
            "AND trim(exchange_order_id) <> '' "
            "AND exchange_order_id NOT IN ('hold', 'rejected', 'no_position')",
        ),
        (
            "idx_ai_decisions_market_selection",
            "CREATE INDEX IF NOT EXISTS idx_ai_decisions_market_selection "
            "ON ai_decisions (model_name, analysis_type, symbol, created_at DESC, id DESC)",
        ),
        (
            "idx_ai_decisions_market_learning_recent",
            "CREATE INDEX IF NOT EXISTS idx_ai_decisions_market_learning_recent "
            "ON ai_decisions (analysis_type, decision_learning_snapshot_version, "
            "created_at DESC, id DESC)",
        ),
        (
            "idx_orders_okx_inst_id",
            "CREATE INDEX IF NOT EXISTS idx_orders_okx_inst_id ON orders (okx_inst_id)",
        ),
        (
            "idx_orders_okx_sync_status",
            "CREATE INDEX IF NOT EXISTS idx_orders_okx_sync_status ON orders (okx_sync_status, okx_synced_at DESC)",
        ),
        (
            "idx_ai_decisions_pending_entry_recent",
            "CREATE INDEX IF NOT EXISTS idx_ai_decisions_pending_entry_recent "
            "ON ai_decisions (was_executed, action, created_at DESC, id DESC)",
        ),
        (
            "idx_ai_decisions_recent_scan",
            "CREATE INDEX IF NOT EXISTS idx_ai_decisions_recent_scan "
            "ON ai_decisions (created_at DESC, id DESC)",
        ),
        (
            "idx_ai_decisions_strategy_learning_recent",
            "CREATE INDEX IF NOT EXISTS idx_ai_decisions_strategy_learning_recent "
            "ON ai_decisions (model_name, is_paper, created_at DESC, id DESC)",
        ),
        (
            "idx_shadow_backtests_training_completed",
            "CREATE INDEX IF NOT EXISTS idx_shadow_backtests_training_completed "
            "ON shadow_backtests (created_at DESC, id DESC) "
            "WHERE status = 'completed' "
            "AND long_return_pct IS NOT NULL AND short_return_pct IS NOT NULL",
        ),
    )
    if "postgresql" in settings.database_url:
        index_names = await _postgres_index_names(conn)
        for name, ddl in index_ddls:
            if name not in index_names:
                await conn.execute(text(ddl))
        if SHADOW_EXECUTABLE_TRAINING_INDEX_NAME not in index_names:
            await conn.execute(text(SHADOW_EXECUTABLE_TRAINING_INDEX_DDL))
        if SHADOW_CRYPTO_TRAINING_INDEX_NAME not in index_names:
            await conn.execute(text(SHADOW_CRYPTO_TRAINING_INDEX_DDL))
        return
    for _name, ddl in index_ddls:
        # SQLite remains a local/test backend and may intentionally contain
        # legacy duplicate fixtures; the PostgreSQL partial unique index is the
        # production enforcement boundary.
        if _name == "uq_orders_execution_exchange_fact":
            continue
        await conn.execute(text(ddl))


async def _repair_duplicate_exchange_order_facts(conn: Any) -> None:
    """Retire historical duplicate projections before enforcing fact uniqueness.

    An OKX order id is one exchange execution fact.  Older recovery and live
    execution paths could both persist that fact, producing duplicate orders
    and closed-position fragments.  This migration keeps the lowest-ranked
    projection as the canonical row, records the retirement in the duplicate's
    raw evidence, and clears its active exchange identity so it cannot enter
    training, settlement, or dashboard authoritative views.
    """

    if "postgresql" not in settings.database_url:
        return

    await conn.execute(
        text("""
            WITH canonical_orders AS (
                SELECT DISTINCT ON (o.execution_mode, o.exchange_order_id)
                    o.execution_mode,
                    o.exchange_order_id,
                    o.id AS canonical_order_id,
                    COALESCE(o.okx_fill_contracts, o.quantity, 0) AS canonical_contracts
                FROM orders o
                LEFT JOIN ai_decisions d ON d.id = o.decision_id
                WHERE o.exchange_order_id IS NOT NULL
                  AND btrim(o.exchange_order_id) <> ''
                  AND o.exchange_order_id NOT IN ('hold', 'rejected', 'no_position')
                ORDER BY
                    o.execution_mode,
                    o.exchange_order_id,
                    CASE
                        WHEN COALESCE(d.raw_llm_response::jsonb ->> 'system_sync', 'false') <> 'true'
                        THEN 0 ELSE 1
                    END,
                    CASE WHEN o.okx_fill_contracts IS NOT NULL THEN 0 ELSE 1 END,
                    o.id
            ),
            ranked AS (
                SELECT
                    p.id,
                    p.execution_mode,
                    p.close_exchange_order_id,
                    FIRST_VALUE(p.id) OVER (
                        PARTITION BY p.execution_mode, p.close_exchange_order_id
                        ORDER BY
                            ABS(
                                COALESCE(p.quantity, 0) -
                                o.canonical_contracts
                            ),
                            CASE WHEN p.settlement_status = 'settlement_quarantined' THEN 1 ELSE 0 END,
                            p.closed_at NULLS LAST,
                            p.id
                    ) AS canonical_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY p.execution_mode, p.close_exchange_order_id
                        ORDER BY
                            ABS(
                                COALESCE(p.quantity, 0) -
                                o.canonical_contracts
                            ),
                            CASE WHEN p.settlement_status = 'settlement_quarantined' THEN 1 ELSE 0 END,
                            p.closed_at NULLS LAST,
                            p.id
                    ) AS duplicate_rank
                FROM positions p
                JOIN canonical_orders o
                  ON o.execution_mode = p.execution_mode
                 AND o.exchange_order_id = p.close_exchange_order_id
                WHERE p.is_open = FALSE
                  AND p.close_exchange_order_id IS NOT NULL
                  AND btrim(p.close_exchange_order_id) <> ''
                  AND p.settlement_status IS DISTINCT FROM 'superseded_position_residual'
            )
            UPDATE positions p
            SET
                settlement_status = 'superseded_position_residual',
                settlement_source = 'okx_exchange_order_fact_deduplication',
                settlement_raw = COALESCE(p.settlement_raw::jsonb, '{}'::jsonb) || jsonb_build_object(
                    'reason', 'duplicate_local_closed_position_for_same_okx_close_order',
                    'canonical_position_id', ranked.canonical_id,
                    'retired_position_id', p.id,
                    'close_exchange_order_id', ranked.close_exchange_order_id,
                    'retired_at', CURRENT_TIMESTAMP
                )
            FROM ranked
            WHERE p.id = ranked.id
              AND ranked.duplicate_rank > 1
        """)
    )

    # Older settlement mirrors stored several exchange order ids as a comma
    # separated lifecycle.  The single-order pass above cannot match those
    # values to ``orders.exchange_order_id``.  Retire only exact duplicate
    # projections (same official posId, entry set, close set and quantity),
    # while leaving quantity-different partial fragments untouched.
    await conn.execute(
        text("""
            WITH keyed AS (
                SELECT
                    p.id,
                    p.execution_mode,
                    btrim(p.okx_pos_id) AS okx_pos_id,
                    lower(btrim(p.symbol)) AS symbol_key,
                    lower(btrim(p.side)) AS side_key,
                    round(COALESCE(p.quantity, 0)::numeric, 12) AS quantity_key,
                    ARRAY(
                        SELECT btrim(value)
                        FROM unnest(string_to_array(COALESCE(p.entry_exchange_order_id, ''), ',')) value
                        WHERE btrim(value) <> ''
                        ORDER BY btrim(value)
                    ) AS entry_order_ids,
                    ARRAY(
                        SELECT btrim(value)
                        FROM unnest(string_to_array(COALESCE(p.close_exchange_order_id, ''), ',')) value
                        WHERE btrim(value) <> ''
                        ORDER BY btrim(value)
                    ) AS close_order_ids,
                    p.settlement_status,
                    p.closed_at
                FROM positions p
                WHERE p.is_open = FALSE
                  AND btrim(COALESCE(p.okx_pos_id, '')) <> ''
                  AND btrim(COALESCE(p.entry_exchange_order_id, '')) <> ''
                  AND btrim(COALESCE(p.close_exchange_order_id, '')) <> ''
                  AND p.settlement_status IS DISTINCT FROM 'superseded_position_residual'
            ),
            ranked AS (
                SELECT
                    keyed.*,
                    FIRST_VALUE(keyed.id) OVER (
                        PARTITION BY
                            keyed.execution_mode,
                            keyed.okx_pos_id,
                            keyed.symbol_key,
                            keyed.side_key,
                            keyed.quantity_key,
                            keyed.entry_order_ids,
                            keyed.close_order_ids
                        ORDER BY
                            CASE WHEN keyed.settlement_status = 'reconciled' THEN 0 ELSE 1 END,
                            CASE WHEN keyed.settlement_status = 'okx_position_history' THEN 0 ELSE 1 END,
                            keyed.closed_at NULLS LAST,
                            keyed.id
                    ) AS canonical_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY
                            keyed.execution_mode,
                            keyed.okx_pos_id,
                            keyed.symbol_key,
                            keyed.side_key,
                            keyed.quantity_key,
                            keyed.entry_order_ids,
                            keyed.close_order_ids
                        ORDER BY
                            CASE WHEN keyed.settlement_status = 'reconciled' THEN 0 ELSE 1 END,
                            CASE WHEN keyed.settlement_status = 'okx_position_history' THEN 0 ELSE 1 END,
                            keyed.closed_at NULLS LAST,
                            keyed.id
                    ) AS duplicate_rank
                FROM keyed
                WHERE cardinality(keyed.entry_order_ids) > 0
                  AND cardinality(keyed.close_order_ids) > 0
            )
            UPDATE positions p
            SET
                settlement_status = 'superseded_position_residual',
                settlement_source = 'okx_exchange_order_fact_deduplication',
                settlement_raw = COALESCE(p.settlement_raw::jsonb, '{}'::jsonb) || jsonb_build_object(
                    'reason', 'duplicate_local_closed_position_for_same_okx_lifecycle_exact_projection',
                    'canonical_position_id', ranked.canonical_id,
                    'retired_position_id', p.id,
                    'okx_pos_id', ranked.okx_pos_id,
                    'retired_at', CURRENT_TIMESTAMP
                )
            FROM ranked
            WHERE p.id = ranked.id
              AND ranked.duplicate_rank > 1
        """)
    )

    # Keep this update after the position pass: duplicate closed fragments use
    # the order id as their join key when selecting the canonical fragment.
    await conn.execute(
        text("""
            WITH ranked AS (
                SELECT
                    o.id,
                    o.execution_mode,
                    o.exchange_order_id,
                    FIRST_VALUE(o.id) OVER (
                        PARTITION BY o.execution_mode, o.exchange_order_id
                        ORDER BY
                            CASE
                                WHEN COALESCE(d.raw_llm_response::jsonb ->> 'system_sync', 'false') <> 'true'
                                THEN 0 ELSE 1
                            END,
                            CASE WHEN o.okx_fill_contracts IS NOT NULL THEN 0 ELSE 1 END,
                            o.id
                    ) AS canonical_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY o.execution_mode, o.exchange_order_id
                        ORDER BY
                            CASE
                                WHEN COALESCE(d.raw_llm_response::jsonb ->> 'system_sync', 'false') <> 'true'
                                THEN 0 ELSE 1
                            END,
                            CASE WHEN o.okx_fill_contracts IS NOT NULL THEN 0 ELSE 1 END,
                            o.id
                    ) AS duplicate_rank
                FROM orders o
                LEFT JOIN ai_decisions d ON d.id = o.decision_id
                WHERE o.exchange_order_id IS NOT NULL
                  AND btrim(o.exchange_order_id) <> ''
                  AND o.exchange_order_id NOT IN ('hold', 'rejected', 'no_position')
            )
            UPDATE orders o
            SET
                status = 'superseded',
                okx_state = 'superseded',
                okx_sync_status = 'superseded_duplicate_exchange_order',
                okx_raw_fills = COALESCE(o.okx_raw_fills::jsonb, '{}'::jsonb) || jsonb_build_object(
                    'duplicate_exchange_order_retirement', jsonb_build_object(
                        'version', '2026-08-24.exchange-order-fact-idempotency.v1',
                        'reason', 'duplicate_local_order_for_same_okx_exchange_order',
                        'canonical_order_id', ranked.canonical_id,
                        'retired_order_id', o.id,
                        'exchange_order_id', ranked.exchange_order_id,
                        'retired_at', CURRENT_TIMESTAMP
                    )
                ),
                exchange_order_id = NULL
            FROM ranked
            WHERE o.id = ranked.id
              AND ranked.duplicate_rank > 1
        """)
    )


_DUPLICATE_EXCHANGE_FACT_REPAIR_MIGRATION = "2026-08-24.exchange-order-fact-idempotency.v1"


async def _repair_duplicate_exchange_order_facts_once(conn: Any) -> None:
    """Run the historical fact repair once, not on every service restart."""

    if "postgresql" not in settings.database_url:
        return
    await conn.execute(
        text("""
            CREATE TABLE IF NOT EXISTS bb_schema_migrations (
                migration_key VARCHAR(160) PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
    )
    result = await conn.execute(
        text("""
            SELECT migration_key
            FROM bb_schema_migrations
            WHERE migration_key = :migration_key
        """),
        {"migration_key": _DUPLICATE_EXCHANGE_FACT_REPAIR_MIGRATION},
    )
    if result.fetchall():
        return

    # The marker is written only after all repair statements succeed.  A failed
    # transaction therefore remains retryable on the next startup.
    await _repair_duplicate_exchange_order_facts(conn)
    await conn.execute(
        text("""
            INSERT INTO bb_schema_migrations (migration_key)
            VALUES (:migration_key)
            ON CONFLICT (migration_key) DO NOTHING
        """),
        {"migration_key": _DUPLICATE_EXCHANGE_FACT_REPAIR_MIGRATION},
    )


async def _ensure_runtime_data_retention_columns(conn: Any) -> None:
    """Persist compaction lifecycle state outside large TOAST JSON payloads."""

    table_specs = {
        "ai_decisions": (
            "idx_ai_decisions_payload_compaction",
            "CREATE INDEX IF NOT EXISTS idx_ai_decisions_payload_compaction "
            "ON ai_decisions (runtime_payload_compaction_version, created_at, id)",
        ),
        "shadow_backtests": (
            "idx_shadow_backtests_payload_compaction",
            "CREATE INDEX IF NOT EXISTS idx_shadow_backtests_payload_compaction "
            "ON shadow_backtests (runtime_payload_compaction_version, created_at, id)",
        ),
    }
    postgres_backfills = {
        "ai_decisions": """
            UPDATE ai_decisions
            SET runtime_payload_compaction_version = :version,
                runtime_payload_compacted_at = COALESCE(
                    updated_at,
                    created_at,
                    CURRENT_TIMESTAMP
                )
            WHERE raw_llm_response::JSONB #>> '{_retention,source}' = :source
        """,
        "shadow_backtests": """
            UPDATE shadow_backtests
            SET runtime_payload_compaction_version = :version,
                runtime_payload_compacted_at = COALESCE(
                    updated_at,
                    created_at,
                    CURRENT_TIMESTAMP
                )
            WHERE raw_llm_response::JSONB #>> '{_retention,source}' = :source
        """,
    }
    sqlite_backfills = {
        "ai_decisions": """
            UPDATE ai_decisions
            SET runtime_payload_compaction_version = :version,
                runtime_payload_compacted_at = COALESCE(
                    updated_at,
                    created_at,
                    CURRENT_TIMESTAMP
                )
            WHERE json_extract(raw_llm_response, '$._retention.source') = :source
        """,
        "shadow_backtests": """
            UPDATE shadow_backtests
            SET runtime_payload_compaction_version = :version,
                runtime_payload_compacted_at = COALESCE(
                    updated_at,
                    created_at,
                    CURRENT_TIMESTAMP
                )
            WHERE json_extract(raw_llm_response, '$._retention.source') = :source
        """,
    }
    if "postgresql" in settings.database_url:
        index_names = await _postgres_index_names(conn)
        for table_name, (index_name, index_ddl) in table_specs.items():
            existing = await _postgres_table_columns(conn, table_name)
            missing_version = "runtime_payload_compaction_version" not in existing
            missing_compacted_at = "runtime_payload_compacted_at" not in existing
            if missing_version:
                await conn.execute(
                    text(
                        f"ALTER TABLE {table_name} ADD COLUMN "
                        "runtime_payload_compaction_version VARCHAR(80)"
                    )
                )
            if missing_compacted_at:
                await conn.execute(
                    text(
                        f"ALTER TABLE {table_name} ADD COLUMN "
                        "runtime_payload_compacted_at TIMESTAMP WITH TIME ZONE"
                    )
                )
            if missing_version or missing_compacted_at:
                await conn.execute(
                    text(postgres_backfills[table_name]),
                    {
                        "version": RUNTIME_DATA_RETENTION_VERSION,
                        "source": RUNTIME_DATA_RETENTION_SOURCE,
                    },
                )
            if index_name not in index_names:
                await conn.execute(text(index_ddl))
        return

    if "sqlite" not in settings.database_url:
        return
    for table_name, (_index_name, index_ddl) in table_specs.items():
        result = await conn.execute(text(f"PRAGMA table_info({table_name})"))
        existing = {str(row[1]) for row in result.fetchall()}
        missing_version = "runtime_payload_compaction_version" not in existing
        missing_compacted_at = "runtime_payload_compacted_at" not in existing
        if missing_version:
            await conn.execute(
                text(
                    f"ALTER TABLE {table_name} ADD COLUMN "
                    "runtime_payload_compaction_version VARCHAR(80)"
                )
            )
        if missing_compacted_at:
            await conn.execute(
                text(f"ALTER TABLE {table_name} ADD COLUMN runtime_payload_compacted_at DATETIME")
            )
        if missing_version or missing_compacted_at:
            await conn.execute(
                text(sqlite_backfills[table_name]),
                {
                    "version": RUNTIME_DATA_RETENTION_VERSION,
                    "source": RUNTIME_DATA_RETENTION_SOURCE,
                },
            )
        await conn.execute(text(index_ddl))


async def _ensure_runtime_audit_indexes(conn: Any) -> None:
    """Keep bounded integrity scans off sequential sorts of runtime tables."""

    index_ddls = (
        (
            "idx_strategy_events_recent_scan",
            "CREATE INDEX IF NOT EXISTS idx_strategy_events_recent_scan "
            "ON strategy_learning_events (created_at DESC, id DESC)",
        ),
        (
            "idx_expert_memories_recent_scan",
            "CREATE INDEX IF NOT EXISTS idx_expert_memories_recent_scan "
            "ON expert_memories (created_at DESC, id DESC)",
        ),
        (
            "idx_trade_reflections_recent_scan",
            "CREATE INDEX IF NOT EXISTS idx_trade_reflections_recent_scan "
            "ON trade_reflections (created_at DESC, id DESC)",
        ),
        (
            "idx_shadow_backtests_recent_scan",
            "CREATE INDEX IF NOT EXISTS idx_shadow_backtests_recent_scan "
            "ON shadow_backtests (created_at DESC, id DESC)",
        ),
        (
            "idx_okx_position_history_opened_scan",
            "CREATE INDEX IF NOT EXISTS idx_okx_position_history_opened_scan "
            "ON okx_position_history (opened_at DESC, id DESC)",
        ),
        (
            "idx_ai_decisions_mode_created",
            "CREATE INDEX IF NOT EXISTS idx_ai_decisions_mode_created "
            "ON ai_decisions (is_paper, created_at DESC, id DESC)",
        ),
        (
            "idx_orders_mode_created",
            "CREATE INDEX IF NOT EXISTS idx_orders_mode_created "
            "ON orders (execution_mode, created_at DESC, id DESC)",
        ),
        (
            "idx_positions_mode_closed_created",
            "CREATE INDEX IF NOT EXISTS idx_positions_mode_closed_created "
            "ON positions (execution_mode, is_open, closed_at DESC, created_at DESC, id DESC)",
        ),
    )
    if "postgresql" in settings.database_url:
        index_names = await _postgres_index_names(conn)
        for name, ddl in index_ddls:
            if name not in index_names:
                await conn.execute(text(ddl))
        return
    for _name, ddl in index_ddls:
        await conn.execute(text(ddl))


async def _ensure_ai_decision_idempotency_column(conn: Any) -> None:
    """Add the durable per-round analysis key used to reject duplicate writes."""

    if "postgresql" in settings.database_url:
        existing = await _postgres_table_columns(conn, "ai_decisions")
        if "analysis_idempotency_key" not in existing:
            await conn.execute(
                text("ALTER TABLE ai_decisions ADD COLUMN analysis_idempotency_key VARCHAR(255)")
            )
    else:
        result = await conn.execute(text("PRAGMA table_info(ai_decisions)"))
        existing = {str(row[1]) for row in result.fetchall()}
        if "analysis_idempotency_key" not in existing:
            await conn.execute(
                text("ALTER TABLE ai_decisions ADD COLUMN analysis_idempotency_key VARCHAR(255)")
            )
    await conn.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_ai_decisions_analysis_idempotency "
            "ON ai_decisions (analysis_idempotency_key) "
            "WHERE analysis_idempotency_key IS NOT NULL"
        )
    )


async def _ensure_ai_decision_model_health_columns(conn: Any) -> None:
    """Persist compact health evidence alongside each large decision payload."""

    column_ddls = (
        ("model_health_timings", "ALTER TABLE ai_decisions ADD COLUMN model_health_timings JSONB"),
        (
            "model_health_fallback_timings",
            "ALTER TABLE ai_decisions ADD COLUMN model_health_fallback_timings JSONB",
        ),
        ("model_health_experts", "ALTER TABLE ai_decisions ADD COLUMN model_health_experts JSONB"),
        (
            "model_health_opinions",
            "ALTER TABLE ai_decisions ADD COLUMN model_health_opinions JSONB",
        ),
        (
            "model_health_has_ml_signal",
            "ALTER TABLE ai_decisions ADD COLUMN model_health_has_ml_signal BOOLEAN NOT NULL DEFAULT FALSE",
        ),
        (
            "model_health_has_local_ml_signal",
            "ALTER TABLE ai_decisions ADD COLUMN model_health_has_local_ml_signal BOOLEAN NOT NULL DEFAULT FALSE",
        ),
        (
            "model_health_has_local_ai_tools",
            "ALTER TABLE ai_decisions ADD COLUMN model_health_has_local_ai_tools BOOLEAN NOT NULL DEFAULT FALSE",
        ),
        (
            "model_health_snapshot_version",
            "ALTER TABLE ai_decisions ADD COLUMN model_health_snapshot_version INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "decision_learning_snapshot",
            "ALTER TABLE ai_decisions ADD COLUMN decision_learning_snapshot JSONB",
        ),
        (
            "decision_learning_snapshot_version",
            "ALTER TABLE ai_decisions ADD COLUMN decision_learning_snapshot_version INTEGER NOT NULL DEFAULT 0",
        ),
    )
    if "postgresql" in settings.database_url:
        existing = await _postgres_table_columns(conn, "ai_decisions")
        for name, ddl in column_ddls:
            if name not in existing:
                await conn.execute(text(ddl))
        await conn.execute(
            text(
                """
                CREATE OR REPLACE FUNCTION bb_compact_ai_decision_learning_value(
                    input_value JSONB,
                    depth INTEGER DEFAULT 0
                )
                RETURNS JSONB
                LANGUAGE plpgsql
                IMMUTABLE
                AS $$
                DECLARE
                    compacted JSONB;
                BEGIN
                    IF input_value IS NULL THEN
                        RETURN NULL;
                    END IF;
                    IF jsonb_typeof(input_value) IN ('null', 'number', 'boolean') THEN
                        RETURN input_value;
                    END IF;
                    IF jsonb_typeof(input_value) = 'string' THEN
                        RETURN CASE
                            WHEN length(input_value #>> '{}') <= 1024 THEN input_value
                            ELSE NULL
                        END;
                    END IF;
                    IF depth >= 3 THEN
                        RETURN NULL;
                    END IF;
                    IF jsonb_typeof(input_value) = 'object' THEN
                        SELECT jsonb_object_agg(projected.key, projected.value)
                        INTO compacted
                        FROM (
                            SELECT item.key,
                                   bb_compact_ai_decision_learning_value(
                                       item.value,
                                       depth + 1
                                   ) AS value
                            FROM jsonb_each(input_value) AS item
                        ) AS projected
                        WHERE projected.value IS NOT NULL;
                        RETURN compacted;
                    END IF;
                    IF jsonb_typeof(input_value) = 'array' THEN
                        IF jsonb_array_length(input_value) > 32 THEN
                            RETURN NULL;
                        END IF;
                        SELECT COALESCE(
                            jsonb_agg(projected.value ORDER BY projected.ordinality),
                            '[]'::JSONB
                        )
                        INTO compacted
                        FROM (
                            SELECT item.ordinality,
                                   bb_compact_ai_decision_learning_value(
                                       item.value,
                                       depth + 1
                                   ) AS value
                            FROM jsonb_array_elements(input_value)
                                 WITH ORDINALITY AS item(value, ordinality)
                        ) AS projected
                        WHERE projected.value IS NOT NULL;
                        RETURN compacted;
                    END IF;
                    RETURN NULL;
                END;
                $$
                """
            )
        )
        await conn.execute(
            text(
                """
                CREATE OR REPLACE FUNCTION bb_project_profit_risk_sizing_snapshot(
                    input_value JSONB
                )
                RETURNS JSONB
                LANGUAGE sql
                IMMUTABLE
                AS $$
                    SELECT COALESCE(
                        jsonb_object_agg(projected.key, projected.value),
                        '{}'::JSONB
                    )
                    FROM (
                        SELECT
                            item.key,
                            CASE item.key
                                WHEN 'portfolio_risk_snapshot' THEN jsonb_build_object(
                                    'scope', item.value -> 'scope',
                                    'current_stressed_loss_usdt',
                                        item.value -> 'current_stressed_loss_usdt',
                                    'current_margin_usdt',
                                        item.value -> 'current_margin_usdt',
                                    'gross_notional_usdt',
                                        item.value -> 'gross_notional_usdt',
                                    'same_side_notional_usdt',
                                        item.value -> 'same_side_notional_usdt',
                                    'direction_concentration',
                                        item.value -> 'direction_concentration'
                                )
                                WHEN 'leverage_tier_selection' THEN jsonb_build_object(
                                    'production_eligible',
                                        item.value -> 'production_eligible',
                                    'max_leverage', item.value -> 'max_leverage'
                                )
                                WHEN 'dynamic_leverage_decision' THEN jsonb_build_object(
                                    'version', item.value -> 'version'
                                )
                                WHEN 'entry_instrument_availability' THEN jsonb_build_object(
                                    'available', item.value -> 'available'
                                )
                                ELSE bb_compact_ai_decision_learning_value(
                                    item.value,
                                    0
                                )
                            END AS value
                        FROM jsonb_each(COALESCE(input_value, '{}'::JSONB)) AS item
                        WHERE item.key = ANY(ARRAY[
                            'account_equity_usdt',
                            'available_margin_usdt',
                            'blockers',
                            'contract_lifecycle',
                            'contract_version',
                            'current_portfolio_stressed_loss_usdt',
                            'current_training_portfolio_stressed_loss_usdt',
                            'decision_authority',
                            'dynamic_leverage_decision',
                            'entry_instrument_availability',
                            'estimated_fill_drift_reserve_fraction',
                            'exchange_min_notional_usdt',
                            'exchange_minimum_order',
                            'execution_scope',
                            'execution_reconciliations',
                            'expected_net_return_pct',
                            'expected_profit_usdt',
                            'fill_notional_ceiling_usdt',
                            'final_leverage',
                            'final_margin_usdt',
                            'final_notional_usdt',
                            'leverage_tier_selection',
                            'minimum_order_notional_usdt',
                            'model_can_influence',
                            'model_leverage_is_explicit',
                            'model_requested_leverage',
                            'planned_stressed_loss_usdt',
                            'policy_provenance',
                            'portfolio_risk_budget_usdt',
                            'portfolio_risk_limit_applied',
                            'portfolio_risk_snapshot',
                            'position_size_pct',
                            'production_eligible',
                            'production_permission',
                            'reason',
                            'remaining_portfolio_risk_budget_usdt',
                            'remaining_training_portfolio_risk_budget_usdt',
                            'return_lcb_pct',
                            'risk_budget_usdt',
                            'selected_contract_spec',
                            'paper_training_order_economics',
                            'paper_training_review_capacity',
                            'stressed_loss_fraction',
                            'single_trade_risk_budget_usdt',
                            'target_inst_id',
                            'target_notional_usdt',
                            'target_price'
                        ])
                    ) AS projected
                    WHERE projected.value IS NOT NULL
                      AND pg_column_size(projected.value) <= 16384
                $$
                """
            )
        )
        await conn.execute(
            text(
                """
                CREATE OR REPLACE FUNCTION bb_sync_ai_decision_model_health()
                RETURNS trigger
                LANGUAGE plpgsql
                AS $$
                DECLARE
                    raw JSONB := COALESCE(NEW.raw_llm_response::JSONB, '{}'::JSONB);
                    preserve_retained_projections BOOLEAN := (
                        raw #>> '{_retention,source}' = 'runtime_data_retention'
                        AND raw #>> '{_retention,preserve_ai_decision_projections}'
                            = 'true'
                    );
                BEGIN
                    IF preserve_retained_projections THEN
                        RETURN NEW;
                    END IF;
                    NEW.model_health_timings := CASE
                        WHEN jsonb_typeof(raw -> 'model_timings') = 'array'
                        THEN raw -> 'model_timings' ELSE NULL END;
                    NEW.model_health_fallback_timings := CASE
                        WHEN jsonb_typeof(raw -> '_model_timings') = 'array'
                        THEN raw -> '_model_timings' ELSE NULL END;
                    NEW.model_health_experts := CASE
                        WHEN jsonb_typeof(raw -> 'experts') = 'array'
                        THEN raw -> 'experts' ELSE NULL END;
                    NEW.model_health_opinions := CASE
                        WHEN jsonb_typeof(raw -> 'opinions') = 'array'
                        THEN raw -> 'opinions' ELSE NULL END;
                    NEW.model_health_has_ml_signal := CASE
                        WHEN raw -> 'ml_signal' IS NULL OR raw -> 'ml_signal' IN ('null'::JSONB, '{}'::JSONB, '[]'::JSONB)
                        THEN FALSE ELSE TRUE END;
                    NEW.model_health_has_local_ml_signal := CASE
                        WHEN raw -> 'local_ml_signal' IS NULL OR raw -> 'local_ml_signal' IN ('null'::JSONB, '{}'::JSONB, '[]'::JSONB)
                        THEN FALSE ELSE TRUE END;
                    NEW.model_health_has_local_ai_tools := CASE
                        WHEN raw -> 'local_ai_tools' IS NULL OR raw -> 'local_ai_tools' IN ('null'::JSONB, '{}'::JSONB, '[]'::JSONB)
                        THEN FALSE ELSE TRUE END;
                    NEW.model_health_snapshot_version := 1;
                    NEW.decision_learning_snapshot := COALESCE(
                        (
                            SELECT jsonb_object_agg(projected.key, projected.value)
                            FROM (
                                SELECT
                                    item.key,
                                    CASE
                                        WHEN jsonb_typeof(item.value)
                                            IN ('number', 'boolean', 'null')
                                        THEN item.value
                                        WHEN jsonb_typeof(item.value) = 'string'
                                             AND length(item.value #>> '{}') <= 1024
                                        THEN item.value
                                        WHEN item.key = 'profit_risk_sizing'
                                        THEN bb_project_profit_risk_sizing_snapshot(
                                            item.value
                                        )
                                        WHEN item.key = 'normal_paper_trade'
                                             AND jsonb_typeof(item.value) = 'object'
                                             AND pg_column_size(item.value) <= 16384
                                        THEN item.value
                                        WHEN item.key IN ('ml_signal', 'local_ml_signal')
                                             AND jsonb_typeof(item.value) = 'object'
                                             AND pg_column_size(item.value) <= 32768
                                        THEN item.value
                                        WHEN jsonb_typeof(item.value) IN ('object', 'array')
                                             AND pg_column_size(item.value) <= 16384
                                        THEN item.value
                                        WHEN item.key = 'opportunity_score'
                                        THEN bb_compact_ai_decision_learning_value(
                                            item.value,
                                            0
                                        )
                                        ELSE NULL
                                    END AS value
                                FROM jsonb_each(raw) AS item(key, value)
                            ) AS projected
                            WHERE projected.value IS NOT NULL
                              AND pg_column_size(projected.value) <= CASE
                                  WHEN projected.key IN ('ml_signal', 'local_ml_signal')
                                  THEN 32768 ELSE 16384 END
                        ),
                        '{}'::JSONB
                    );
                    NEW.decision_learning_snapshot_version := 7;
                    RETURN NEW;
                END;
                $$
                """
            )
        )
        await conn.execute(
            text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_trigger
                        WHERE tgname = 'trg_ai_decisions_model_health_snapshot'
                          AND tgrelid = 'ai_decisions'::regclass
                    ) THEN
                        CREATE TRIGGER trg_ai_decisions_model_health_snapshot
                        BEFORE INSERT OR UPDATE OF raw_llm_response ON ai_decisions
                        FOR EACH ROW EXECUTE FUNCTION bb_sync_ai_decision_model_health();
                    END IF;
                END;
                $$
                """
            )
        )
        # Historical JSON repair runs in bounded maintenance transactions,
        # outside the startup schema lock. New writes use the trigger above.
        return

    if "sqlite" not in settings.database_url:
        return
    result = await conn.execute(text("PRAGMA table_info(ai_decisions)"))
    existing = {str(row[1]) for row in result.fetchall()}
    sqlite_columns = (
        ("model_health_timings", "JSON"),
        ("model_health_fallback_timings", "JSON"),
        ("model_health_experts", "JSON"),
        ("model_health_opinions", "JSON"),
        ("model_health_has_ml_signal", "BOOLEAN NOT NULL DEFAULT 0"),
        ("model_health_has_local_ml_signal", "BOOLEAN NOT NULL DEFAULT 0"),
        ("model_health_has_local_ai_tools", "BOOLEAN NOT NULL DEFAULT 0"),
        ("model_health_snapshot_version", "INTEGER NOT NULL DEFAULT 0"),
        ("decision_learning_snapshot", "JSON"),
        ("decision_learning_snapshot_version", "INTEGER NOT NULL DEFAULT 0"),
    )
    for name, column_type in sqlite_columns:
        if name not in existing:
            await conn.execute(text(f"ALTER TABLE ai_decisions ADD COLUMN {name} {column_type}"))


async def _ensure_shadow_backtest_training_snapshot_columns(conn: Any) -> None:
    """Store a bounded training feature view beside every large shadow payload."""

    from core.training_contracts import SHADOW_LABEL_VERSION

    if "postgresql" in settings.database_url:
        specs = await _postgres_table_column_specs(conn, "shadow_backtests")
        column_ddls = (
            (
                "training_feature_snapshot",
                "ALTER TABLE shadow_backtests ADD COLUMN training_feature_snapshot JSONB",
            ),
            (
                "training_feature_snapshot_version",
                "ALTER TABLE shadow_backtests ADD COLUMN training_feature_snapshot_version "
                "INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "label_version",
                "ALTER TABLE shadow_backtests ADD COLUMN label_version VARCHAR(80)",
            ),
        )
        for name, ddl in column_ddls:
            if name not in specs:
                await conn.execute(text(ddl))
        await conn.execute(
            text(
                "UPDATE shadow_backtests "
                "SET label_version = 'legacy-row-' || id::text "
                "WHERE label_version IS NULL OR label_version = ''"
            )
        )
        label_spec = specs.get("label_version", {})
        label_added = "label_version" not in specs
        if label_added or SHADOW_LABEL_VERSION not in str(label_spec.get("column_default") or ""):
            await conn.execute(
                text(
                    "ALTER TABLE shadow_backtests "
                    f"ALTER COLUMN label_version SET DEFAULT '{SHADOW_LABEL_VERSION}'"
                )
            )
        if label_added or label_spec.get("is_nullable") != "NO":
            await conn.execute(
                text("ALTER TABLE shadow_backtests ALTER COLUMN label_version SET NOT NULL")
            )
        index_names = await _postgres_index_names(conn)
        if "uq_shadow_decision_horizon_label_version" not in index_names:
            await conn.execute(
                text(
                    "CREATE UNIQUE INDEX uq_shadow_decision_horizon_label_version "
                    "ON shadow_backtests (decision_id, horizon_minutes, label_version) "
                    "WHERE decision_id IS NOT NULL"
                )
            )
        for function_sql in postgres_training_feature_snapshot_functions():
            await conn.execute(text(function_sql))
        await conn.execute(
            text(
                f"""
                CREATE OR REPLACE FUNCTION bb_sync_shadow_training_feature_snapshot()
                RETURNS trigger
                LANGUAGE plpgsql
                AS $$
                BEGIN
                    NEW.training_feature_snapshot := bb_compact_training_feature_snapshot(
                        NEW.feature_snapshot::JSONB
                    );
                    NEW.training_feature_snapshot_version := {TRAINING_FEATURE_SNAPSHOT_VERSION};
                    RETURN NEW;
                END;
                $$
                """
            )
        )
        await conn.execute(
            text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_trigger
                        WHERE tgname = 'trg_shadow_backtests_training_feature_snapshot'
                          AND tgrelid = 'shadow_backtests'::regclass
                    ) THEN
                        CREATE TRIGGER trg_shadow_backtests_training_feature_snapshot
                        BEFORE INSERT OR UPDATE OF feature_snapshot ON shadow_backtests
                        FOR EACH ROW EXECUTE FUNCTION bb_sync_shadow_training_feature_snapshot();
                    END IF;
                END;
                $$
                """
            )
        )
        # Historical JSON must not be read under the startup schema lock.
        # The trading process resumes this finite repair in separate transactions.
        await conn.execute(
            text("""
            CREATE TABLE IF NOT EXISTS bb_shadow_training_repair_progress (
                repair_key VARCHAR(160) PRIMARY KEY,
                last_id BIGINT NOT NULL DEFAULT 0,
                upper_id BIGINT NOT NULL,
                completed BOOLEAN NOT NULL DEFAULT FALSE
            )
        """)
        )
        await conn.execute(
            text("""
                INSERT INTO bb_shadow_training_repair_progress (repair_key, upper_id)
                SELECT :repair_key, COALESCE(MAX(id), 0) FROM shadow_backtests
                ON CONFLICT (repair_key) DO NOTHING
            """),
            {"repair_key": _SHADOW_TRAINING_REPAIR_KEY},
        )
        return

    if "sqlite" not in settings.database_url:
        return
    result = await conn.execute(text("PRAGMA table_info(shadow_backtests)"))
    existing = {str(row[1]) for row in result.fetchall()}
    for name, column_type in (
        ("training_feature_snapshot", "JSON"),
        ("training_feature_snapshot_version", "INTEGER NOT NULL DEFAULT 0"),
        ("label_version", "VARCHAR(80)"),
    ):
        if name not in existing:
            await conn.execute(
                text(f"ALTER TABLE shadow_backtests ADD COLUMN {name} {column_type}")
            )
    await conn.execute(
        text(
            "UPDATE shadow_backtests "
            "SET label_version = 'legacy-row-' || id "
            "WHERE label_version IS NULL OR label_version = ''"
        )
    )
    await conn.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS "
            "uq_shadow_decision_horizon_label_version "
            "ON shadow_backtests (decision_id, horizon_minutes, label_version) "
            "WHERE decision_id IS NOT NULL"
        )
    )


async def _repair_shadow_training_snapshot_batch(
    conn: Any, *, batch_size: int = 100
) -> dict[str, Any]:
    """Advance one primary-key window atomically with its durable checkpoint."""

    batch_size = max(1, min(int(batch_size), 500))
    await conn.execute(text("SET LOCAL statement_timeout = '5s'"))
    await conn.execute(text("SET LOCAL lock_timeout = '1s'"))
    progress = await conn.execute(
        text("""
            SELECT last_id, upper_id, completed
            FROM bb_shadow_training_repair_progress
            WHERE repair_key = :repair_key
            FOR UPDATE SKIP LOCKED
        """),
        {"repair_key": _SHADOW_TRAINING_REPAIR_KEY},
    )
    rows = progress.fetchall()
    if not rows:
        return {"completed": False, "busy": True}
    last_id, upper_id, completed = rows[0]
    if completed:
        return {"completed": True, "scanned": 0, "repaired": 0}
    result = await conn.execute(
        text("""
            WITH scanned AS MATERIALIZED (
                SELECT id, feature_snapshot, training_feature_snapshot,
                       training_feature_snapshot_version
                FROM shadow_backtests
                WHERE id > :last_id AND id <= :upper_id
                ORDER BY id
                LIMIT :batch_size
            ), repaired AS (
                UPDATE shadow_backtests AS shadow
                SET feature_snapshot = shadow.feature_snapshot
                FROM scanned
                WHERE shadow.id = scanned.id
                  AND (
                    scanned.training_feature_snapshot_version < 1
                    OR (
                        scanned.training_feature_snapshot_version
                            < :target_version
                        AND scanned.feature_snapshot IS NOT NULL
                        AND (
                            (
                                (scanned.feature_snapshot::JSONB)
                                    ? 'local_ai_tools_shadow'
                                AND NOT COALESCE(
                                    (scanned.training_feature_snapshot)
                                        ? 'local_ai_tools_shadow',
                                    FALSE
                                )
                            )
                            OR (
                                (scanned.feature_snapshot::JSONB)
                                    ? 'local_ml_shadow'
                                AND NOT COALESCE(
                                    (scanned.training_feature_snapshot)
                                        ? 'local_ml_shadow',
                                    FALSE
                                )
                            )
                            OR (
                                (scanned.feature_snapshot::JSONB)
                                    ? 'shadow_settlement_cost_observation'
                                AND NOT COALESCE(
                                    (scanned.training_feature_snapshot)
                                        ? 'shadow_settlement_cost_observation',
                                    FALSE
                                )
                            )
                            OR (
                                scanned.training_feature_snapshot_version
                                    < :target_version
                                AND COALESCE(
                                    (scanned.feature_snapshot::JSONB)
                                        ->'market_fact'->'native_identity'
                                        ->'contract_spec',
                                    '{}'::JSONB
                                ) ?| ARRAY['inst_category', 'instCategory']
                                AND NOT (
                                    COALESCE(
                                        (scanned.training_feature_snapshot)
                                            ->'market_fact'->'native_identity'
                                            ->'contract_spec',
                                        '{}'::JSONB
                                    ) ? 'inst_category'
                                )
                            )
                        )
                    )
                    OR (
                        scanned.feature_snapshot IS NOT NULL
                        AND (
                            CASE WHEN COALESCE(scanned.training_feature_snapshot, '{}'::JSONB)
                                      ? 'training_market_fact_contract' THEN FALSE
                                 ELSE (scanned.feature_snapshot::JSONB)
                                      ? 'training_market_fact_contract' END
                            OR
                            CASE WHEN COALESCE(scanned.training_feature_snapshot, '{}'::JSONB)
                                      ? 'training_label_contract' THEN FALSE
                                 ELSE (scanned.feature_snapshot::JSONB)
                                      ? 'training_label_contract' END
                        )
                    )
                  )
                RETURNING shadow.id
            )
            SELECT COUNT(*), COALESCE(MAX(id), :last_id),
                   (SELECT COUNT(*) FROM repaired)
            FROM scanned
        """),
        {
            "last_id": last_id,
            "upper_id": upper_id,
            "batch_size": batch_size,
            "target_version": TRAINING_FEATURE_SNAPSHOT_VERSION,
        },
    )
    scanned, next_id, repaired = result.fetchall()[0]
    completed = scanned < batch_size or next_id >= upper_id
    await conn.execute(
        text("""
            UPDATE bb_shadow_training_repair_progress
            SET last_id = :last_id, completed = :completed
            WHERE repair_key = :repair_key
        """),
        {
            "repair_key": _SHADOW_TRAINING_REPAIR_KEY,
            "last_id": next_id,
            "completed": completed,
        },
    )
    return {
        "completed": completed,
        "scanned": scanned,
        "repaired": repaired,
        "last_id": next_id,
        "upper_id": upper_id,
    }


async def repair_shadow_training_snapshots() -> None:
    """Resume historical provenance repair without delaying trading startup."""

    if "postgresql" not in settings.database_url:
        return
    engine = await get_engine()
    batch_size = 100
    scanned_total = repaired_total = 0
    consecutive_failures = 0
    while True:
        try:
            async with engine.begin() as conn:
                report = await _repair_shadow_training_snapshot_batch(conn, batch_size=batch_size)
        except Exception as exc:
            # Rollback also preserves the cursor. Smaller retries allow large
            # historical payloads to make progress within the statement budget.
            consecutive_failures += 1
            batch_size = max(1, batch_size // 2)
            retry_delay = min(5 * (2 ** min(consecutive_failures - 1, 6)), 300)
            logger.warning(
                "shadow training snapshot repair deferred",
                error_type=type(exc).__name__,
                batch_size=batch_size,
                consecutive_failures=consecutive_failures,
                retry_delay_seconds=retry_delay,
            )
            await asyncio.sleep(retry_delay)
            continue
        consecutive_failures = 0
        scanned_total += int(report.get("scanned") or 0)
        repaired_total += int(report.get("repaired") or 0)
        if report["completed"]:
            logger.info(
                "shadow training snapshot repair complete",
                scanned=scanned_total,
                repaired=repaired_total,
            )
            return
        await asyncio.sleep(0.1 if not report.get("busy") else 5)


async def _ensure_okx_account_bill_indexes(conn: Any) -> None:
    index_ddls = (
        (
            "idx_okx_account_bills_mode_inst_ts",
            "CREATE INDEX IF NOT EXISTS idx_okx_account_bills_mode_inst_ts ON okx_account_bills (mode, inst_id, bill_ts DESC)",
        ),
        (
            "idx_okx_account_bills_mode_bill_ts",
            "CREATE INDEX IF NOT EXISTS idx_okx_account_bills_mode_bill_ts ON okx_account_bills (mode, bill_ts DESC)",
        ),
        (
            "idx_okx_account_bills_mode_type_ts",
            "CREATE INDEX IF NOT EXISTS idx_okx_account_bills_mode_type_ts ON okx_account_bills (mode, bill_type, bill_sub_type, bill_ts DESC)",
        ),
    )
    if "postgresql" in settings.database_url:
        index_names = await _postgres_index_names(conn)
        for name, ddl in index_ddls:
            if name not in index_names:
                await conn.execute(text(ddl))
        return
    for _name, ddl in index_ddls:
        await conn.execute(text(ddl))


async def _ensure_okx_position_history_column_widths(conn: Any) -> None:
    """Keep evolving OKX lifecycle status text from failing settlement writes."""

    if "postgresql" not in settings.database_url:
        return
    specs = await _postgres_table_column_specs(conn, "okx_position_history")
    match_status = specs.get("match_status")
    if not match_status:
        return
    current_length = match_status.get("character_maximum_length")
    if current_length is None or int(current_length) >= 160:
        return
    await conn.execute(
        text("ALTER TABLE okx_position_history ALTER COLUMN match_status TYPE VARCHAR(160)")
    )


async def _ensure_okx_history_evidence_clock(conn: Any) -> None:
    """Timestamp material mirror revisions independently of sync heartbeats."""
    if "postgresql" in settings.database_url:
        if "settlement_facts_known_at" not in await _postgres_table_columns(
            conn, "okx_position_history"
        ):
            await conn.execute(
                text(
                    "ALTER TABLE okx_position_history ADD COLUMN IF NOT EXISTS "
                    "settlement_facts_known_at TIMESTAMPTZ"
                )
            )
        await conn.execute(
            text("""
            CREATE OR REPLACE FUNCTION bb_stamp_history_settlement() RETURNS trigger
            LANGUAGE plpgsql AS $$
            DECLARE ignored text[] := ARRAY['synced_at','updated_at','sync_status',
                'last_sync_error','source','settlement_facts_known_at'];
            BEGIN
                IF TG_OP = 'INSERT' THEN
                    NEW.settlement_facts_known_at := clock_timestamp();
                ELSIF (to_jsonb(NEW) - ignored) IS DISTINCT FROM (to_jsonb(OLD) - ignored) THEN
                    NEW.settlement_facts_known_at := clock_timestamp();
                ELSE
                    NEW.settlement_facts_known_at := COALESCE(OLD.settlement_facts_known_at,
                        GREATEST(OLD.synced_at, OLD.updated_at, OLD.created_at), clock_timestamp());
                END IF;
                RETURN NEW;
            END; $$
        """)
        )
        await conn.execute(
            text("""
            CREATE OR REPLACE TRIGGER bb_history_settlement_clock
            BEFORE INSERT OR UPDATE ON okx_position_history
            FOR EACH ROW EXECUTE FUNCTION bb_stamp_history_settlement()
        """)
        )
        return
    cols = await conn.execute(text("PRAGMA table_info(okx_position_history)"))
    names = {row[1] for row in cols.fetchall()}
    if "settlement_facts_known_at" not in names:
        await conn.execute(
            text("ALTER TABLE okx_position_history ADD COLUMN settlement_facts_known_at DATETIME")
        )
    from models.trade import OkxPositionHistory

    ignored = {
        "settlement_facts_known_at",
        "updated_at",
        "synced_at",
        "sync_status",
        "last_sync_error",
        "source",
    }
    fields = [col.name for col in OkxPositionHistory.__table__.columns if col.name not in ignored]
    changed = " OR ".join(f'NEW."{field}" IS NOT OLD."{field}"' for field in fields)
    now = "strftime('%Y-%m-%d %H:%M:%f','now')"
    # The only interpolated identifiers below come from the ORM table definition.
    insert_sql = """
        CREATE TRIGGER IF NOT EXISTS bb_history_clock_insert AFTER INSERT ON okx_position_history
        BEGIN UPDATE okx_position_history SET settlement_facts_known_at=strftime('%Y-%m-%d %H:%M:%f','now')
        WHERE id=NEW.id; END
    """
    update_sql = f"""
        CREATE TRIGGER IF NOT EXISTS bb_history_clock_update AFTER UPDATE OF
        {",".join([*fields, "synced_at"])} ON okx_position_history
        WHEN OLD.settlement_facts_known_at IS NULL OR {changed}
        BEGIN UPDATE okx_position_history SET settlement_facts_known_at=CASE
            WHEN {changed} THEN {now} ELSE COALESCE(max(ifnull(OLD.updated_at,OLD.created_at),
                ifnull(OLD.synced_at,OLD.created_at), OLD.created_at),{now}) END WHERE id=NEW.id; END
    """  # noqa: S608
    await conn.execute(text(insert_sql))
    await conn.execute(text(update_sql))


async def _ensure_okx_position_history_indexes(conn: Any) -> None:
    index_ddls = (
        (
            "idx_okx_position_history_mode_updated",
            "CREATE INDEX IF NOT EXISTS idx_okx_position_history_mode_updated ON okx_position_history (mode, updated_at_okx DESC)",
        ),
        (
            "idx_okx_position_history_mode_inst_updated",
            "CREATE INDEX IF NOT EXISTS idx_okx_position_history_mode_inst_updated ON okx_position_history (mode, inst_id, updated_at_okx DESC)",
        ),
        (
            "idx_okx_position_history_mode_pos_id",
            "CREATE INDEX IF NOT EXISTS idx_okx_position_history_mode_pos_id ON okx_position_history (mode, pos_id)",
        ),
        (
            "idx_okx_position_history_mode_symbol",
            "CREATE INDEX IF NOT EXISTS idx_okx_position_history_mode_symbol ON okx_position_history (mode, symbol)",
        ),
    )
    if "postgresql" in settings.database_url:
        index_names = await _postgres_index_names(conn)
        for name, ddl in index_ddls:
            if name not in index_names:
                await conn.execute(text(ddl))
        return
    for _name, ddl in index_ddls:
        await conn.execute(text(ddl))


async def _postgres_table_columns(conn: Any, table_name: str) -> set[str]:
    result = await conn.execute(
        text(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = :table_name
            """
        ),
        {"table_name": table_name},
    )
    return {str(row[0]) for row in result.fetchall()}


async def _postgres_table_column_specs(
    conn: Any,
    table_name: str,
) -> dict[str, dict[str, Any]]:
    result = await conn.execute(
        text(
            """
            SELECT
                column_name,
                data_type,
                character_maximum_length,
                is_nullable,
                column_default
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = :table_name
            """
        ),
        {"table_name": table_name},
    )
    return {
        str(row[0]): {
            "data_type": row[1],
            "character_maximum_length": row[2],
            "is_nullable": row[3],
            "column_default": row[4],
        }
        for row in result.fetchall()
    }


async def _postgres_index_names(conn: Any) -> set[str]:
    result = await conn.execute(
        text(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE schemaname = current_schema()
            """
        )
    )
    return {str(row[0]) for row in result.fetchall()}


async def close_db() -> None:
    """Dispose engine. Called at application shutdown."""
    global _engine, _sessionmaker
    engine = _engine
    _engine = None
    _sessionmaker = None
    if engine is None:
        return
    try:
        await engine.dispose()
    finally:
        # Let aiosqlite worker callbacks scheduled by dispose run before the
        # caller closes its loop.  This is intentionally a single cooperative
        # turn rather than a sleep-based polling loop.
        await asyncio.sleep(0)
