from datetime import timedelta

import pytest
import re

from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql

from config.settings import settings
from core.market_facts import MARKET_FACT_SCHEMA_VERSION
from core.training_contracts import SHADOW_LABEL_VERSION
from db import session as session_module
from db.session import close_db, get_session_ctx, init_db
from models.learning import ShadowBacktest
from services import ml_signal_service, ml_training_dataset


def test_ml_training_dataset_owns_database_access_functions() -> None:
    owned = {
        "load_shadow_training_rows",
        "count_shadow_training_rows",
        "count_shadow_training_decision_groups",
        "load_authoritative_trade_training_samples",
        "probe_authoritative_trade_training_cursor",
        "select_shadow_training_rows",
    }

    assert owned <= ml_training_dataset.__dict__.keys()
    assert owned.isdisjoint(ml_signal_service.__dict__)


@pytest.mark.asyncio
async def test_crypto_training_scope_requires_frozen_asset_classification() -> None:
    filters = ml_training_dataset.crypto_shadow_candidate_filters()
    query = select(ShadowBacktest.id).where(*filters).compile()
    assert "training_feature_snapshot" in str(query)
    assert "inst_category" in query.params.values()


@pytest.mark.asyncio
async def test_crypto_scope_filter_matches_the_partial_index_predicate() -> None:
    # Production: jsonb-equality (``['inst_category'] = '1'``) could not be
    # matched to the text predicate of idx_shadow_backtests_crypto_training.
    # The planner chose a sequential scan over 1.2M rows (85 s), every
    # automatic retraining run hit the statement timeout, and the model was
    # never retrained.  Text extraction (``->>``) is index-usable.
    epoch = ml_training_dataset.load_training_data_start()
    # Compile what the two counters really execute, not a hand-built query.
    # The production failure: the counters ran WITHOUT the executable-feature
    # flag, so no index predicate implied them.  The planner chose a
    # sequential scan over 1.2M rows (19 s) and the 12-second scheduler read
    # budget cancelled every automatic retraining run.
    group_key = func.coalesce(func.nullif(ShadowBacktest.decision_id, 0), -ShadowBacktest.id)
    counter_queries = (
        select(func.count(ShadowBacktest.id)).where(
            *ml_training_dataset._trainable_candidate_filters(epoch)
        ),
        select(func.count(func.distinct(group_key))).where(
            *ml_training_dataset._trainable_candidate_filters(epoch)
        ),
    )
    compiled = [
        query.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
        for query in counter_queries
    ]
    assert "count(distinct(coalesce(nullif(shadow_backtests.decision_id, 0)" in str(compiled[1])
    postgres = compiled[0]
    normalized_sql = str(postgres).replace("shadow_backtests.", "").lower()
    sql = re.sub(r"\s+", "", normalized_sql)
    index = re.sub(r"\s+", "", session_module.SHADOW_CRYPTO_TRAINING_INDEX_DDL).lower()
    assert "jsonb_extract_path_text" in sql
    assert "['inst_category']=" not in sql
    # Every predicate of the count query must be implied by the partial
    # index predicate.  Otherwise the planner uses the index but still has to
    # de-toast and parse each matching row's JSON document (51 s on
    # production) instead of answering from the index alone.
    #
    # The list is derived from the compiled query instead of being written by
    # hand: a hand-written list once omitted label_version and horizon_minutes,
    # which cost 19.45 s per count and cancelled every scheduled retraining.
    predicates = [
        re.sub(r"\s+", "", predicate)
        for predicate in re.split(r"\s+and\s+", normalized_sql.split("where", 1)[1])
        if predicate.strip()
    ]
    assert len(predicates) >= 6
    # Every predicate except the time bound must be implied by the index
    # predicate.  created_at is a key column of the index, so its range is
    # evaluated from the index without touching the row.
    time_bounds = [predicate for predicate in predicates if predicate.startswith("created_at>=")]
    assert len(time_bounds) == 1
    assert "created_atdesc" in index.split("where", 1)[0]
    unmatched = [
        predicate
        for predicate in predicates
        if predicate not in index and predicate not in time_bounds
    ]
    assert unmatched == [], unmatched
    for fragment in (
        "label_version=",
        "horizon_minutesin(",
        "jsonb_extract_path_text(training_feature_snapshot,'market_fact','native_identity','contract_spec','inst_category')='1'",
    ):
        assert fragment in index


@pytest.mark.usefixtures("initialized_training_epoch")
@pytest.mark.asyncio
async def test_training_scope_counts_only_frozen_crypto_asset_class(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await close_db()
    database_path = tmp_path / "training-asset-class.db"
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{database_path.as_posix()}",
    )
    await init_db()
    created_at = ml_training_dataset.load_training_data_start() + timedelta(minutes=1)

    def sample(symbol: str, category: str | None, index: int) -> ShadowBacktest:
        spec = {"inst_category": category} if category is not None else {}
        return ShadowBacktest(
            decision_id=index,
            model_name="test",
            execution_mode="paper",
            symbol=symbol,
            analysis_type="market",
            decision_action="hold",
            decision_confidence=0.5,
            entry_price=100.0,
            feature_snapshot={
                "market_fact": {
                    "schema_version": MARKET_FACT_SCHEMA_VERSION,
                    "native_identity": {
                        "inst_id": symbol.replace("/", "-") + "-SWAP",
                        "inst_type": "SWAP",
                        "uly": symbol.replace("/", "-"),
                        "contract_spec": spec,
                    },
                },
            },
            status="completed",
            label_version=SHADOW_LABEL_VERSION,
            horizon_minutes=5,
            long_return_pct=-0.1 if category == "1" else 1.0,
            short_return_pct=0.1,
            created_at=created_at,
            due_at=created_at,
        )

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    sample("BTC/USDT", "1", 1),
                    sample("SOXL/USDT", "3", 2),
                    sample("UNKNOWN/USDT", None, 3),
                ]
            )
            await session.commit()

        filters = ml_training_dataset.crypto_shadow_candidate_filters()
        async with get_session_ctx() as session:
            selected = (
                (await session.execute(select(ShadowBacktest.symbol).where(*filters)))
                .scalars()
                .all()
            )

        assert selected == ["BTC/USDT"]
        assert await ml_training_dataset.count_shadow_training_rows() == 1
        assert await ml_training_dataset.count_shadow_training_decision_groups() == 1
    finally:
        await close_db()
