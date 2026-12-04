"""统计来源核对单：意图预测与模型统计共用的“有效预测 / 有效复核”取数入口。

历史上 ``IntentPredictService.compute_model_stats`` 与
``ModelStatsService.compute_current_stats`` 各写了一遍相同的有效集筛选和配对规则。
本模块把这部分取数收拢为唯一读法，并在每次计算时形成一张可核对的来源核对单：

* 只读取 ``status == "已确认"`` 的预测与复核 —— 草稿 / 待确认 / 已撤回都不进有效集；
* 配对与正确判定沿用旧规则：``复核.登记编号 == 预测.登记编号`` 且
  ``复核.原预测分类 == 复核.人工判定``，一条预测只要命中一条这样的复核即计正确；
* 每次取数生成独立批次号与来源指纹；登记轮次（刷新统计产生的 MODE 受理号）的核对单
  冻结当次有效集合，重放只认冻结明细，轮次之后到达的确认由下一次统计处理；
* 实时查询（GET /api/feature/model-stats）与登记轮次（刷新统计）各有各的核对单，
  同一天的不同计算不会被当成同一次取数。

各消费方的分母、舍入和字段仍在各自服务里保持原样，本模块只负责“取数与核对”。
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.store import store

PREDICTION_MODULE = "intent_predict"
REVIEW_MODULE = "human_review"
EFFECTIVE_STATUS = "已确认"
EXCLUDED_STATUSES = ["草稿", "待确认", "已撤回"]

KIND_LIVE = "实时查询"
KIND_ROUND = "登记轮次"

# 核对单中留存的字段投影：足以重放两套统计，又不把整行业务数据复制一遍。
PREDICTION_FIELDS = ["id", "登记编号", "原始咨询", "预测分类", "置信度分数", "预测时间"]
REVIEW_FIELDS = ["id", "登记编号", "原预测分类", "人工判定", "修正原因", "复核人"]

MATCH_RULE = (
    "复核记录.登记编号 == 预测结果.登记编号 "
    "且 复核记录.原预测分类 == 复核记录.人工判定；一条预测命中任一满足条件的复核即计为正确"
)


def safe_float(val: Any, default: float = 0.0) -> float:
    """与 model_stats._safe_float 相同的宽容浮点转换，失败返回 default。"""
    try:
        return float(str(val))
    except (ValueError, TypeError):
        return default


def _ordered_confirmed(module: str) -> list[dict[str, Any]]:
    """读取某模块的有效行（仅已确认），按 id 升序，保证批次可重放。"""
    rows = [
        row for row in store.rows(module)
        if row.get("status") == EFFECTIVE_STATUS
    ]
    return sorted(rows, key=lambda row: int(row.get("id", 0) or 0))


def read_effective_predictions() -> list[dict[str, Any]]:
    """有效预测集：仅 status=已确认 的意图预测（未确认预测不进历史报告）。"""
    return _ordered_confirmed(PREDICTION_MODULE)


def read_effective_reviews() -> list[dict[str, Any]]:
    """有效复核集：仅 status=已确认 的人工复核（已撤回复核不计入）。"""
    return _ordered_confirmed(REVIEW_MODULE)


def _project(row: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    return {field_name: row.get(field_name) for field_name in fields}


def source_fingerprint(
    predictions: list[dict[str, Any]],
    reviews: list[dict[str, Any]],
) -> str:
    """对影响统计的来源内容做规范哈希，用于判断两个批次的材料是否一致。"""
    payload = {
        "predictions": [_project(row, PREDICTION_FIELDS) for row in predictions],
        "reviews": [_project(row, REVIEW_FIELDS) for row in reviews],
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return f"sha256:{digest}"


@dataclass
class StatsSource:
    """一次取数的结果：两套统计共用的有效集合与配对核对。"""

    predictions: list[dict[str, Any]]
    reviews: list[dict[str, Any]]
    correct_count: int
    pairs: list[dict[str, Any]] = field(default_factory=list)
    fingerprint: str = ""
    captured_at: str = ""

    @property
    def prediction_count(self) -> int:
        return len(self.predictions)

    @property
    def review_count(self) -> int:
        return len(self.reviews)


def read_stats_source(captured_at: str | None = None) -> StatsSource:
    """收拢后的唯一取数入口：有效预测 + 有效复核 + 旧规则配对。"""
    predictions = read_effective_predictions()
    reviews = read_effective_reviews()

    pairs: list[dict[str, Any]] = []
    correct_ids: list[int] = []
    for pred in predictions:
        linked = [
            rev for rev in reviews
            if rev.get("登记编号") == pred.get("登记编号")
        ]
        for rev in linked:
            upheld = rev.get("原预测分类") == rev.get("人工判定")
            pairs.append({
                "预测id": pred.get("id"),
                "预测登记编号": pred.get("登记编号"),
                "预测分类": pred.get("预测分类"),
                "复核id": rev.get("id"),
                "复核登记编号": rev.get("登记编号"),
                "原预测分类": rev.get("原预测分类"),
                "人工判定": rev.get("人工判定"),
                "复核人": rev.get("复核人"),
                "判定一致": bool(upheld),
            })
        if any(rev.get("原预测分类") == rev.get("人工判定") for rev in linked):
            correct_ids.append(int(pred.get("id", 0) or 0))

    return StatsSource(
        predictions=predictions,
        reviews=reviews,
        correct_count=len(correct_ids),
        pairs=pairs,
        fingerprint=source_fingerprint(predictions, reviews),
        captured_at=captured_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def _batch_id(captured_at: str, fingerprint: str, seq: int) -> str:
    # 时间戳精确到秒 + 指纹前 8 位标识材料，序号标识“第几次取数”：
    # 即使同一秒、同一批材料被查询与刷新各读一次，也是两个不同批次。
    compact = captured_at.replace("-", "").replace(":", "").replace(" ", "")
    return f"SRC-{compact}-{fingerprint.split(':', 1)[-1][:8]}-B{seq:04d}"


# 进程内取数序号：保证同进程内批次号不重复（跨进程由时间戳+指纹区分）。
_BATCH_SEQ = itertools.count(1)


def build_source_checklist(
    source: StatsSource | None = None,
    *,
    kind: str = KIND_LIVE,
    round_ref: str | None = None,
    model_stats_id: int | None = None,
    captured_at: str | None = None,
) -> dict[str, Any]:
    """生成一张统计来源核对单（纯数据，不持久化）。"""
    source = source or read_stats_source(captured_at=captured_at)
    captured = source.captured_at or captured_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fingerprint = source.fingerprint or source_fingerprint(source.predictions, source.reviews)
    batch_id = _batch_id(captured, fingerprint, next(_BATCH_SEQ))

    if kind == KIND_ROUND and round_ref:
        checklist_no = f"CHK-{round_ref}"
    elif kind == KIND_ROUND:
        checklist_no = f"CHK-ROUND-{batch_id}"
    elif kind == KIND_LIVE:
        checklist_no = f"CHK-LIVE-{batch_id}"
    else:
        checklist_no = f"CHK-{kind}-{batch_id}"

    return {
        "核对单号": checklist_no,
        "核对单类型": kind,
        "批次号": batch_id,
        "受理编号": round_ref,
        "模型统计记录id": model_stats_id,
        "取数时间": captured,
        "取数口径": {
            "预测来源模块": PREDICTION_MODULE,
            "复核来源模块": REVIEW_MODULE,
            "有效状态": EFFECTIVE_STATUS,
            "排除状态": EXCLUDED_STATUSES,
            "配对规则": MATCH_RULE,
            "空集约定": "预测有效集为空时，模型统计口径分母兜底为 1；意图预测口径分母为 0 并返回 0.0",
        },
        "预测有效集": {
            "模块": PREDICTION_MODULE,
            "数量": source.prediction_count,
            "记录id": [row.get("id") for row in source.predictions],
            "登记编号": [row.get("登记编号") for row in source.predictions],
            "明细": [_project(row, PREDICTION_FIELDS) for row in source.predictions],
        },
        "复核有效集": {
            "模块": REVIEW_MODULE,
            "数量": source.review_count,
            "记录id": [row.get("id") for row in source.reviews],
            "登记编号": [row.get("登记编号") for row in source.reviews],
            "明细": [_project(row, REVIEW_FIELDS) for row in source.reviews],
        },
        "配对核对": source.pairs,
        "计数": {
            "预测数": source.prediction_count,
            "复核数": source.review_count,
            "正确数": source.correct_count,
        },
        "来源指纹": fingerprint,
    }


class StatsSourceRegistry:
    """核对单持久化：复用工作台 sqlite 库的独立表。

    刷新统计在 ``store.edit("model_stats")`` 事务内生成核对单，此时写入走事务内
    同一连接，与统计行追加一起提交，避免第二个连接的写锁等待；实时查询无事务，
    则自行开连接提交。
    """

    TABLE = "stats_source_checklists"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(store.path), timeout=10)
        conn.row_factory = sqlite3.Row
        # 只读路径（如回查不存在的受理号）也可能先于任何写入发生，确保表存在。
        self._ensure_table(conn)
        return conn

    @staticmethod
    def _ensure_table(db: sqlite3.Connection) -> None:
        db.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {StatsSourceRegistry.TABLE} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                checklist_no TEXT NOT NULL UNIQUE,
                round_ref TEXT,
                kind TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        db.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{StatsSourceRegistry.TABLE}_round "
            f"ON {StatsSourceRegistry.TABLE}(round_ref)"
        )

    @staticmethod
    def _upsert(db: sqlite3.Connection, sheet: dict[str, Any]) -> None:
        StatsSourceRegistry._ensure_table(db)
        db.execute(
            f"""
            INSERT OR REPLACE INTO {StatsSourceRegistry.TABLE}
                (checklist_no, round_ref, kind, batch_id, fingerprint, created_at, payload)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sheet["核对单号"],
                sheet.get("受理编号"),
                sheet["核对单类型"],
                sheet["批次号"],
                sheet["来源指纹"],
                sheet["取数时间"],
                json.dumps(sheet, ensure_ascii=False, default=str),
            ),
        )

    def save(self, sheet: dict[str, Any]) -> dict[str, Any]:
        active = store.active.get()
        if active is not None:
            # 处于某个 store.edit 事务中：复用该连接，随外层事务一起提交。
            self._upsert(active[0], sheet)
            return sheet
        with closing(self._connect()) as db, db:
            self._upsert(db, sheet)
        return sheet

    def _row_to_sheet(self, row: sqlite3.Row) -> dict[str, Any]:
        return json.loads(row["payload"])

    def get_by_round(self, round_ref: str) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            row = db.execute(
                f"SELECT payload FROM {self.TABLE} "
                "WHERE round_ref = ? OR checklist_no = ? "
                "ORDER BY id DESC LIMIT 1",
                (round_ref, f"CHK-{round_ref}"),
            ).fetchone()
        return self._row_to_sheet(row) if row else None

    def get_by_no(self, checklist_no: str) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            row = db.execute(
                f"SELECT payload FROM {self.TABLE} WHERE checklist_no = ?",
                (checklist_no,),
            ).fetchone()
        return self._row_to_sheet(row) if row else None

    def list_sheets(self, kind: str | None = None) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            if kind:
                rows = db.execute(
                    f"SELECT payload FROM {self.TABLE} WHERE kind = ? ORDER BY id ASC",
                    (kind,),
                ).fetchall()
            else:
                rows = db.execute(
                    f"SELECT payload FROM {self.TABLE} ORDER BY id ASC"
                ).fetchall()
        return [self._row_to_sheet(row) for row in rows]

    def latest_live(self) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            row = db.execute(
                f"SELECT payload FROM {self.TABLE} WHERE kind = ? ORDER BY id DESC LIMIT 1",
                (KIND_LIVE,),
            ).fetchone()
        return self._row_to_sheet(row) if row else None


registry = StatsSourceRegistry()


# ---- 冻结批次重放与漂移核对 ----

def replay_model_stats_from_sheet(sheet: dict[str, Any]) -> dict[str, Any]:
    """只按核对单冻结的当次有效集合重放模型统计口径（分母兜底 1、原始浮点）。"""
    preds = sheet["预测有效集"]["明细"]
    revs = sheet["复核有效集"]["明细"]
    total = len(preds) or 1
    reviewed = len(revs)
    correct = int(sheet.get("计数", {}).get("正确数", 0))
    high_conf = sum(
        1 for p in preds if safe_float(p.get("置信度分数", 0)) >= 0.18
    )
    return {
        "total_predictions": total,
        "reviewed_count": reviewed,
        "correct_count": correct,
        "accuracy": correct / total if total else 0.0,
        "review_ratio": reviewed / total if total else 0.0,
        "high_confidence_ratio": high_conf / total if total else 0.0,
    }


def _refs(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    return [_project(row, fields) for row in rows]


def _id_map(details: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    return {row.get("id"): row for row in details}


def _categories_for_change(
    added_preds: list[dict[str, Any]],
    removed_preds: list[dict[str, Any]],
    added_revs: list[dict[str, Any]],
    removed_revs: list[dict[str, Any]],
    pred_by_ref: dict[str, str],
) -> list[str]:
    categories: set[str] = set()
    for pred in [*added_preds, *removed_preds]:
        if pred.get("预测分类"):
            categories.add(str(pred["预测分类"]))
    for rev in [*added_revs, *removed_revs]:
        for key in ("原预测分类", "人工判定"):
            if rev.get(key):
                categories.add(str(rev[key]))
        linked = pred_by_ref.get(str(rev.get("登记编号", "")))
        if linked:
            categories.add(linked)
    return sorted(categories)


def _rev_touches_category(rev: dict[str, Any], category: str, pred_by_ref: dict[str, str]) -> bool:
    if str(rev.get("原预测分类", "")) == category or str(rev.get("人工判定", "")) == category:
        return True
    return pred_by_ref.get(str(rev.get("登记编号", ""))) == category


def reconcile_round(round_ref: str, category: str | None = None) -> dict[str, Any] | None:
    """凭受理编号回查已登记轮次：重放当次批次、对比当前有效集、给出选样结论。

    返回 None 表示找不到该受理编号的核对单。
    """
    sheet = registry.get_by_round(round_ref)
    if sheet is None:
        return None

    frozen_preds = sheet["预测有效集"]["明细"]
    frozen_revs = sheet["复核有效集"]["明细"]
    frozen_pred_ids = _id_map(frozen_preds)
    frozen_rev_ids = _id_map(frozen_revs)

    current_source = read_stats_source()
    current_sheet = build_source_checklist(source=current_source, kind="当前批次")
    cur_preds = current_sheet["预测有效集"]["明细"]
    cur_revs = current_sheet["复核有效集"]["明细"]
    cur_pred_ids = _id_map(cur_preds)
    cur_rev_ids = _id_map(cur_revs)

    added_pred_ids = [pid for pid in cur_pred_ids if pid not in frozen_pred_ids]
    removed_pred_ids = [pid for pid in frozen_pred_ids if pid not in cur_pred_ids]
    added_rev_ids = [rid for rid in cur_rev_ids if rid not in frozen_rev_ids]
    removed_rev_ids = [rid for rid in frozen_rev_ids if rid not in cur_rev_ids]

    added_preds = [cur_pred_ids[i] for i in added_pred_ids]
    removed_preds = [frozen_pred_ids[i] for i in removed_pred_ids]
    added_revs = [cur_rev_ids[i] for i in added_rev_ids]
    removed_revs = [frozen_rev_ids[i] for i in removed_rev_ids]

    # 同 id 内容变化（理论上状态流转不改业务字段，这里仍按指纹口径兜底核对）。
    changed_preds: list[dict[str, Any]] = []
    changed_revs: list[dict[str, Any]] = []
    for pid in frozen_pred_ids.keys() & cur_pred_ids.keys():
        if _project(frozen_pred_ids[pid], PREDICTION_FIELDS) != _project(cur_pred_ids[pid], PREDICTION_FIELDS):
            changed_preds.append(cur_pred_ids[pid])
    for rid in frozen_rev_ids.keys() & cur_rev_ids.keys():
        if _project(frozen_rev_ids[rid], REVIEW_FIELDS) != _project(cur_rev_ids[rid], REVIEW_FIELDS):
            changed_revs.append(cur_rev_ids[rid])

    pred_by_ref: dict[str, str] = {}
    for pred in [*frozen_preds, *cur_preds]:
        ref = pred.get("登记编号")
        if ref is not None and pred.get("预测分类"):
            pred_by_ref[str(ref)] = str(pred["预测分类"])

    changed_categories = _categories_for_change(
        [*added_preds, *changed_preds],
        removed_preds,
        [*added_revs, *changed_revs],
        removed_revs,
        pred_by_ref,
    )

    changes = {
        "预测新增": _refs(added_preds, PREDICTION_FIELDS),
        "预测移除": _refs(removed_preds, PREDICTION_FIELDS),
        "复核新增": _refs(added_revs, REVIEW_FIELDS),
        "复核移除": _refs(removed_revs, REVIEW_FIELDS),
        "预测内容变更": _refs(changed_preds, PREDICTION_FIELDS),
        "复核内容变更": _refs(changed_revs, REVIEW_FIELDS),
    }
    has_change = any(changes.values())

    # 冻结轮次自身的重放核对：登记行里的展示值必须能由冻结集合原样重算。
    replay = replay_model_stats_from_sheet(sheet)
    registered_row = (sheet.get("统计输出") or {}).get("登记行") or {}
    field_checks: list[dict[str, Any]] = []
    if registered_row:
        expected = {
            "总预测量": str(replay["total_predictions"]),
            "准确率": f"{replay['accuracy']:.2%}",
            "复核占比": f"{replay['review_ratio']:.2%}",
        }
        for field_name, expected_value in expected.items():
            actual = registered_row.get(field_name)
            field_checks.append({
                "字段": field_name,
                "登记值": actual,
                "重放值": expected_value,
                "一致": str(actual) == expected_value,
            })
    replay_match = all(item["一致"] for item in field_checks) if field_checks else True

    category = category.strip() if isinstance(category, str) and category.strip() else None
    scope_touched = False
    if category is not None:
        scope_touched = (
            any(str(p.get("预测分类", "")) == category
                for p in [*added_preds, *removed_preds, *changed_preds])
            or any(_rev_touches_category(rev, category, pred_by_ref)
                   for rev in [*added_revs, *removed_revs, *changed_revs])
        )

    if not has_change:
        decision = "continue"
        if category:
            conclusion = (
                f"核对单 {sheet['核对单号']} 显示受理编号 {round_ref} 登记轮次冻结的有效集合"
                f"（批次 {sheet['批次号']}，指纹 {sheet['来源指纹'][-12:]}）与当前有效集合完全一致；"
                f"值班员按意图类别「{category}」进行的误分抽查可按原报告继续，"
                "轮次统计值可由核对单只读取当次有效集合原样重放。"
            )
        else:
            conclusion = (
                f"受理编号 {round_ref} 登记轮次的有效集合与当前完全一致，"
                "该轮对账与选样材料仍有效，可按原报告继续。"
            )
    elif category is not None and not scope_touched:
        decision = "continue"
        conclusion = (
            f"受理编号 {round_ref} 轮次之后有效集合发生变化，但变化范围不涉及选样类别「{category}」"
            f"（受影响类别：{ '、'.join(changed_categories) or '未归类' }）；"
            f"类别「{category}」的误分抽查可按原报告继续。其余变化须在报告发布前由值班员知悉，"
            "到达的确认由下一次刷新统计纳入新批次。"
        )
    else:
        decision = "reconfirm_required"
        scope_desc = f"选样类别「{category}」的范围" if category else "该轮统计对应的全部选样范围"
        conclusion = (
            f"受理编号 {round_ref} 登记轮次（批次 {sheet['批次号']}，指纹 "
            f"{sheet['来源指纹'][-12:]}）的登记数字仍可按当次冻结集合重放、保持不变；"
            f"但轮次之后到达的确认/撤回已改变有效集合，且变化范围涉及{scope_desc}"
            f"（受影响类别：{ '、'.join(changed_categories) or '未归类' }）。"
            "报告尚未发布，原选样依据的材料批次已与当前有效集不一致，不能直接按原报告继续；"
            "须将下列变化范围交值班员重新确认选样（补抽或确认沿用），之后到达的确认由下一次统计处理。"
        )

    return {
        "受理编号": round_ref,
        "核对单号": sheet["核对单号"],
        "选样类别": category,
        "登记轮次": {
            "核对单类型": sheet["核对单类型"],
            "批次号": sheet["批次号"],
            "取数时间": sheet["取数时间"],
            "来源指纹": sheet["来源指纹"],
            "计数": sheet["计数"],
            "登记行": registered_row,
        },
        "重放核对": {
            "重放统计": replay,
            "登记字段核对": field_checks,
            "登记值与冻结重放一致": replay_match,
        },
        "当前批次": {
            "批次号": current_sheet["批次号"],
            "取数时间": current_sheet["取数时间"],
            "来源指纹": current_sheet["来源指纹"],
            "计数": current_sheet["计数"],
        },
        "变化范围": changes,
        "有变化": has_change,
        "受影响类别": changed_categories,
        "选样范围是否受影响": scope_touched if category is not None else has_change,
        "选样结论": decision,
        "结论说明": conclusion,
    }


def sample_misclassification(
    round_ref: str,
    category: str,
    size: int = 20,
) -> dict[str, Any] | None:
    """凭受理号 + 意图类别，从登记轮次冻结的核对单中取误分抽查样本。

    只读取当次有效预测集；轮次之后到达的复核不会混入这份原报告选样。
    """
    sheet = registry.get_by_round(round_ref)
    if sheet is None:
        return None
    category = (category or "").strip()
    if not category:
        raise ValueError("意图类别不能为空")

    frozen_preds = sheet["预测有效集"]["明细"]
    frozen_revs = sheet["复核有效集"]["明细"]
    revs_by_ref: dict[str, list[dict[str, Any]]] = {}
    for rev in frozen_revs:
        revs_by_ref.setdefault(str(rev.get("登记编号", "")), []).append(rev)

    candidates = [p for p in frozen_preds if str(p.get("预测分类", "")) == category]
    candidates.sort(key=lambda p: int(p.get("id", 0) or 0))
    size = max(1, min(int(size), 200))
    sample_rows: list[dict[str, Any]] = []
    for pred in candidates[:size]:
        linked = revs_by_ref.get(str(pred.get("登记编号", "")), [])
        review_views = [
            {
                "复核id": rev.get("id"),
                "复核登记编号": rev.get("登记编号"),
                "原预测分类": rev.get("原预测分类"),
                "人工判定": rev.get("人工判定"),
                "复核人": rev.get("复核人"),
                "判定一致": rev.get("原预测分类") == rev.get("人工判定"),
            }
            for rev in linked
        ]
        if not review_views:
            snapshot_verdict = "无复核"
        elif any(view["判定一致"] for view in review_views):
            snapshot_verdict = "复核维持"
        else:
            snapshot_verdict = "复核更正"
        sample_rows.append({
            **_project(pred, PREDICTION_FIELDS),
            "快照复核": review_views,
            "快照判定": snapshot_verdict,
        })

    return {
        "受理编号": round_ref,
        "核对单号": sheet["核对单号"],
        "意图类别": category,
        "材料批次": {"批次号": sheet["批次号"], "取数时间": sheet["取数时间"], "来源指纹": sheet["来源指纹"]},
        "抽样口径": "仅读取该登记轮次核对单冻结的当次有效集合；轮次之后到达的确认不在本样本内",
        "类别候选数": len(candidates),
        "抽样数": len(sample_rows),
        "样本": sample_rows,
    }


class StatsSourceService:
    """供特性接口调用的核对单门面。"""

    def current_sheet(self) -> dict[str, Any]:
        sheet = registry.latest_live()
        if sheet is None:
            sheet = build_source_checklist(kind=KIND_LIVE)
            registry.save(sheet)
        return sheet

    def list_rounds(self) -> dict[str, Any]:
        sheets = registry.list_sheets(kind=KIND_ROUND)
        return {"items": sheets, "total": len(sheets)}

    def get_round(self, round_ref: str) -> dict[str, Any] | None:
        return registry.get_by_round(round_ref)

    def reconcile(self, round_ref: str, category: str | None = None) -> dict[str, Any] | None:
        return reconcile_round(round_ref, category=category)

    def sample_misclassification(
        self, round_ref: str, category: str, size: int = 20
    ) -> dict[str, Any] | None:
        return sample_misclassification(round_ref, category, size=size)
