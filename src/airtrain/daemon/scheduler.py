"""Autonomous scheduler orchestrating research, dream consolidation, and training."""

from __future__ import annotations

import asyncio
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from airtrain.daemon.dreamer import DreamConsolidator
from airtrain.daemon.researcher import AutonomousResearcher
from airtrain.db.store import AirTrainStore
from airtrain.trainer.optimizer import WeightlessOptimizer


class AutonomyDaemon:
    """Runs scheduled self-directed research, dream consolidation, and training loops."""

    def __init__(
        self,
        store: AirTrainStore,
        researcher: AutonomousResearcher | None = None,
        dreamer: DreamConsolidator | None = None,
        optimizer: WeightlessOptimizer | None = None,
    ) -> None:
        self.store = store
        self.researcher = researcher or AutonomousResearcher(store)
        self.dreamer = dreamer or DreamConsolidator(store)
        self.optimizer = optimizer or WeightlessOptimizer(store)
        self.scheduler = AsyncIOScheduler()
        self._lock = asyncio.Lock()
        self._started = False

    def start(self) -> None:
        if self._started or self.store.settings.autonomy_mode == "off":
            return
        s = self.store.settings
        if s.autonomy_mode == "full":
            self.scheduler.add_job(
                self.run_research,
                "interval",
                minutes=s.research_interval_minutes,
                id="airtrain_research",
                replace_existing=True,
            )
        self.scheduler.add_job(
            self.run_dream,
            "interval",
            minutes=s.dream_interval_minutes,
            id="airtrain_dream",
            replace_existing=True,
        )
        self.scheduler.add_job(
            self.run_train_all,
            "interval",
            minutes=s.train_interval_minutes,
            id="airtrain_train",
            replace_existing=True,
        )
        self.scheduler.start()
        self._started = True

    def stop(self) -> None:
        if self._started:
            self.scheduler.shutdown(wait=False)
            self._started = False

    async def run_research(self) -> dict[str, Any]:
        async with self._lock:
            return await self.researcher.run_cycle()

    async def run_dream(self) -> dict[str, Any]:
        async with self._lock:
            return await self.dreamer.run_cycle()

    async def run_train_all(self) -> dict[str, Any]:
        async with self._lock:
            results = {}
            for family in ("claude", "gemini", "openai"):
                results[family] = await self.optimizer.train_model_family(family)
            return results

    async def run_once(self, job: str = "all") -> dict[str, Any]:
        out: dict[str, Any] = {}
        if job in ("all", "research"):
            out["research"] = await self.run_research()
        if job in ("all", "dream"):
            out["dream"] = await self.run_dream()
        if job in ("all", "train"):
            out["train"] = await self.run_train_all()
        return out
