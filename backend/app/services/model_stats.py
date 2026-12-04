"""模型统计领域服务：汇总意图预测准确率、复核占比等统计指标，为运营决策提供数据支撑。"""
from __future__ import annotations

from datetime import date
from typing import Any

from app.services.base import BaseModuleService
from app.services.stats_source import (
    KIND_LIVE,
    KIND_ROUND,
    build_source_checklist,
    read_stats_source,
    registry,
)
from app.store import store


def _safe_float(val: Any) -> float:
    """Safely convert a value to float, returning 0.0 on failure."""
    try:
        return float(str(val))
    except (ValueError, TypeError):
        return 0.0


class ModelStatsService(BaseModuleService):
    MODULE = "model_stats"
    ENTITY = "统计指标"
    OPERATION_TERM = "刷新统计"
    ACTION_HOLD = None
    LIST_FIELDS = ["统计日期", "总预测量", "准确率", "复核占比", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["统计日期", "总预测量", "准确率"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"刷新统计": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "刷新统计":
            # 与意图预测服务共用同一份有效预测/复核读法；本方法只保留模型统计
            # 自己的分母兜底（空集 total=1）、原始浮点口径与 .2% 展示舍入。
            source = read_stats_source()
            stats = self._stats_from_source(source)
            today = date.today().strftime("%Y-%m-%d")
            new_id = max((int(row.get("id", 0)) for row in store.rows(self.MODULE)), default=0) + 1
            new_entry = {
                "id": new_id,
                "统计日期": today,
                "总预测量": str(stats["total_predictions"]),
                "准确率": f"{stats['accuracy']:.2%}",
                "复核占比": f"{stats['review_ratio']:.2%}",
                "登记编号": f"MODE-{new_id:04d}",
                "负责人": entry.get("负责人", "系统"),
                "生效版本": "v1.0",
                "备注说明": f"自动刷新 {today}",
                "status": "已确认",
                "pending": False,
                "abnormal": False,
            }
            store.rows(self.MODULE).append(new_entry)

            # 登记轮次的统计来源核对单：冻结本次取数批次，凭受理编号（MODE-xxxx）
            # 即可回查这一轮实际使用的有效预测/复核材料。写入走当前编辑事务，
            # 与上面的统计行追加一起提交。
            checklist = build_source_checklist(
                source=source,
                kind=KIND_ROUND,
                round_ref=new_entry["登记编号"],
                model_stats_id=new_id,
            )
            checklist["统计输出"] = {
                "model_stats": stats,
                "登记行": {field_name: new_entry.get(field_name) for field_name in self.LIST_FIELDS},
                "展示舍入": {
                    "准确率": f"{stats['accuracy']:.2%}",
                    "复核占比": f"{stats['review_ratio']:.2%}",
                },
            }
            registry.save(checklist)
            return new_entry, f"{self.ENTITY}已刷新"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def _stats_from_source(self, source: Any) -> dict[str, Any]:
        """按模型统计既有口径从共享取数快照计算指标（不做四舍五入）。"""
        predictions = source.predictions
        total = source.prediction_count or 1
        reviewed = source.review_count
        correct = source.correct_count

        return {
            "total_predictions": total,
            "reviewed_count": reviewed,
            "correct_count": correct,
            "accuracy": correct / total if total else 0,
            "review_ratio": reviewed / total if total else 0,
            "high_confidence_ratio": sum(
                1 for p in predictions
                if _safe_float(p.get("置信度分数", 0)) >= 0.18
            ) / total if total else 0,
        }

    def compute_current_stats(self) -> dict[str, Any]:
        """实时计算当前模型准确率统计，并留一张实时查询批次的来源核对单。"""
        source = read_stats_source()
        stats = self._stats_from_source(source)
        checklist = build_source_checklist(source=source, kind=KIND_LIVE)
        checklist["统计输出"] = {
            "model_stats": stats,
            "展示舍入": {
                "准确率": f"{stats['accuracy']:.2%}",
                "复核占比": f"{stats['review_ratio']:.2%}",
            },
        }
        registry.save(checklist)
        return stats

    def get_daily_stats(self) -> list[dict[str, Any]]:
        """按日期分组统计。"""
        from collections import Counter
        by_date: dict[str, Counter] = {}
        for row in store.rows("intent_predict"):
            ptime = str(row.get("预测时间", ""))[:10]
            if ptime:
                by_date.setdefault(ptime, Counter())
                by_date[ptime]["total"] += 1
                conf = _safe_float(row.get("置信度分数", 0))
                by_date[ptime]["high_conf"] += 1 if conf >= 0.18 else 0
                by_date[ptime]["low_conf"] += 1 if conf < 0.18 else 0

        return [
            {"date": d, **dict(c)} for d, c in sorted(by_date.items())
        ]