"""统计来源核对单：共用取数、旧输出不变量、批次冻结与漂移裁定的回归测试。"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


@pytest.fixture(autouse=True)
def isolated_store():
    """每个测试使用独立临时库并重载 app 模块（与 test_services.py 同一隔离方式）。"""
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tf:
        db_path = tf.name
    os.environ["WORKBENCH_DB"] = db_path
    for mod in [k for k in list(sys.modules) if k.startswith("app")]:
        del sys.modules[mod]
    yield
    try:
        os.unlink(db_path)
    except OSError:
        pass


def seed_row(module: str, **fields) -> int:
    from app.store import store
    with store.edit(module):
        rows = store.rows(module)
        nid = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        entry = {"id": nid, "pending": False, "abnormal": False}
        entry.update(fields)
        rows.append(entry)
    return nid


def clear_module(module: str) -> None:
    from app.store import store
    with store.edit(module):
        store.rows(module).clear()


def _populated_scenario():
    """3 条已确认预测 + 1 条轮次前已确认复核 + 1 条草稿更正。"""
    clear_module("intent_predict")
    clear_module("human_review")
    seed_row("intent_predict", id=1, status="已确认", 原始咨询="退款中",
             预测分类="支付退款", 置信度分数="0.86", 预测时间="2026-12-04 08:10",
             登记编号="PAY-1", pending=False, abnormal=False)
    seed_row("intent_predict", id=2, status="已确认", 原始咨询="验证码",
             预测分类="账户登录", 置信度分数="0.74", 预测时间="2026-12-04 08:20",
             登记编号="LOGIN-1", pending=False, abnormal=False)
    seed_row("intent_predict", id=3, status="草稿", 原始咨询="未确认",
             预测分类="播放体验", 置信度分数="0.99", 预测时间="2026-12-04 08:30",
             登记编号="PLAY-DRAFT", pending=True, abnormal=False)
    seed_row("intent_predict", id=4, status="已撤回", 原始咨询="撤回",
             预测分类="其他", 置信度分数="0.1", 预测时间="2026-12-03",
             登记编号="REV-PRED", pending=False, abnormal=True)
    seed_row("human_review", id=1, status="已确认", 原预测分类="账户登录",
             人工判定="账户登录", 修正原因="", 复核人="a",
             登记编号="LOGIN-1", pending=False, abnormal=False)
    seed_row("human_review", id=2, status="草稿", 原预测分类="支付退款",
             人工判定="客户投诉", 修正原因="应转投诉", 复核人="b",
             登记编号="PAY-1", pending=True, abnormal=False)
    seed_row("human_review", id=3, status="已撤回", 原预测分类="支付退款",
             人工判定="支付退款", 修正原因="撤回的复核", 复核人="c",
             登记编号="PAY-1", pending=False, abnormal=True)


class TestSharedSourceReading:
    def test_effective_sets_exclude_unconfirmed_and_revoked(self, isolated_store):
        from app.services.stats_source import read_effective_predictions, read_effective_reviews
        _populated_scenario()
        preds = read_effective_predictions()
        revs = read_effective_reviews()
        assert [p["登记编号"] for p in preds] == ["PAY-1", "LOGIN-1"]
        # 已撤回复核不计入；草稿更正也不计入
        assert [r["登记编号"] for r in revs] == ["LOGIN-1"]

    def test_two_services_share_counts_but_keep_their_own_contracts(self, isolated_store):
        from app.services.model_stats import ModelStatsService
        from app.services.intent_predict import IntentPredictService
        _populated_scenario()
        ms = ModelStatsService().compute_current_stats()
        ip = IntentPredictService().compute_model_stats()
        # 共享取数得到相同的材料计数与正确数
        assert ms["total_predictions"] == 2 and ms["reviewed_count"] == 1 and ms["correct_count"] == 1
        assert ip["total_predictions"] == 2 and ip["reviewed_count"] == 1 and ip["correct_count"] == 1
        # 模型统计侧保留 6 字段与原始浮点（不 round）
        assert set(ms.keys()) == {
            "total_predictions", "reviewed_count", "correct_count",
            "accuracy", "review_ratio", "high_confidence_ratio"}
        assert ms["accuracy"] == 0.5 and ms["review_ratio"] == 0.5
        assert ms["high_confidence_ratio"] == 1.0  # 0.86 / 0.74 均 >= 0.18
        # 意图预测侧保留 5 字段与 4 位舍入
        assert set(ip.keys()) == {
            "total_predictions", "reviewed_count", "correct_count",
            "accuracy", "review_ratio"}
        assert ip["accuracy"] == round(1 / 2, 4) == 0.5
        assert ip["review_ratio"] == round(1 / 2, 4) == 0.5

    def test_empty_sets_keep_each_side_legacy_result(self, isolated_store):
        from app.services.model_stats import ModelStatsService
        from app.services.intent_predict import IntentPredictService
        clear_module("intent_predict")
        clear_module("human_review")
        ms = ModelStatsService().compute_current_stats()
        ip = IntentPredictService().compute_model_stats()
        # 模型统计旧口径：len 或 1 兜底，空集也返回 total_predictions=1
        assert ms == {
            "total_predictions": 1, "reviewed_count": 0, "correct_count": 0,
            "accuracy": 0.0, "review_ratio": 0.0, "high_confidence_ratio": 0.0}
        # 意图预测旧口径：分母为 0，比率直接 0.0
        assert ip == {
            "total_predictions": 0, "reviewed_count": 0, "correct_count": 0,
            "accuracy": 0.0, "review_ratio": 0.0}

    def test_ms_unrounded_ratio_is_preserved(self, isolated_store):
        """1/3 这类除不尽的值在模型统计输出中保持原始浮点，由登记展示层 .2% 舍入。"""
        from app.services.model_stats import ModelStatsService
        clear_module("intent_predict")
        clear_module("human_review")
        seed_row("intent_predict", id=1, status="已确认", 预测分类="A",
                 置信度分数="0.9", 登记编号="P1")
        seed_row("intent_predict", id=2, status="已确认", 预测分类="A",
                 置信度分数="0.9", 登记编号="P2")
        seed_row("intent_predict", id=3, status="已确认", 预测分类="B",
                 置信度分数="0.9", 登记编号="P3")
        # 只有 P1 有一条维持判定的已确认复核 -> correct=1, reviewed=1
        seed_row("human_review", id=1, status="已确认", 原预测分类="A",
                 人工判定="A", 登记编号="P1", 复核人="a")
        ms = ModelStatsService().compute_current_stats()
        assert ms["total_predictions"] == 3
        assert ms["reviewed_count"] == 1
        assert ms["correct_count"] == 1
        # 模型统计侧不做 round：保留完整浮点；展示层才格式化为 33.33%
        assert ms["accuracy"] == 1 / 3
        assert ms["review_ratio"] == 1 / 3
        assert round(ms["accuracy"], 4) == 0.3333
        assert f"{ms['accuracy']:.2%}" == "33.33%"


class TestChecklistAndRound:
    def test_refresh_persists_frozen_round_checklist_with_accept_no(self, isolated_store):
        from app.services.model_stats import ModelStatsService
        from app.services.stats_source import registry
        _populated_scenario()
        svc = ModelStatsService()
        entry, msg = svc.run_action(1, "刷新统计")  # 种子草稿 id=1
        assert entry["登记编号"] == "MODE-0004"  # 种子已有 id 1..3
        assert msg == "统计指标已刷新"
        sheet = registry.get_by_round("MODE-0004")
        assert sheet is not None
        assert sheet["核对单号"] == "CHK-MODE-0004"
        assert sheet["核对单类型"] == "登记轮次"
        assert sheet["预测有效集"]["数量"] == 2
        assert sheet["复核有效集"]["数量"] == 1
        assert sheet["计数"] == {"预测数": 2, "复核数": 1, "正确数": 1}
        # 登记行展示值与旧格式一致
        assert sheet["统计输出"]["登记行"]["准确率"] == "50.00%"
        assert sheet["统计输出"]["登记行"]["复核占比"] == "50.00%"
        # 动作返回的 entry 仍是旧字段集合，没有核对单杂项
        assert set(entry.keys()) == {
            "id", "统计日期", "总预测量", "准确率", "复核占比", "登记编号",
            "负责人", "生效版本", "备注说明", "status", "pending", "abnormal"}

    def test_live_query_and_round_are_distinct_batches_same_materials(self, isolated_store):
        from app.services.model_stats import ModelStatsService
        from app.services.stats_source import registry, build_source_checklist, read_stats_source
        _populated_scenario()
        stats = ModelStatsService().compute_current_stats()
        live = registry.latest_live()
        assert live["核对单类型"] == "实时查询"
        assert live["统计输出"]["model_stats"] == stats
        source = read_stats_source()
        round_sheet = build_source_checklist(source=source, kind="登记轮次", round_ref="MODE-TEST")
        assert round_sheet["来源指纹"] == live["来源指纹"]
        assert round_sheet["批次号"] != live["批次号"]


class TestReconcileVerdict:
    def _round_with_later_correction(self, client):
        """通过 HTTP 走完整时间线，返回 (accept_no, verdict_before) 所需上下文。"""
        _populated_scenario()
        r = client.get("/api/feature/model-stats")
        assert r.status_code == 200
        r = client.post("/api/model_stats/1/actions", json={"action": "刷新统计"})
        assert r.status_code == 200 and r.json()["ok"]
        accept_no = r.json()["entry"]["登记编号"]
        # 值班员选「支付退款」抽样（此时草稿更正不可见）
        r = client.post("/api/feature/stats-source/misclassification-sample",
                        json={"round_ref": accept_no, "意图类别": "支付退款"})
        assert r.status_code == 200
        sample = r.json()
        assert sample["抽样数"] == 1 and sample["样本"][0]["登记编号"] == "PAY-1"
        assert sample["样本"][0]["快照判定"] == "无复核"
        # 同时确认那笔草稿更正（human_review id=2）
        r = client.post("/api/human_review/2/actions", json={"action": "提交复核"})
        assert r.status_code == 200 and r.json()["entry"]["status"] == "已确认"
        return accept_no

    def test_reconcile_flags_touched_category_for_reconfirm(self, isolated_store):
        from fastapi.testclient import TestClient
        from app.main import app
        with TestClient(app) as client:
            accept_no = self._round_with_later_correction(client)
            r = client.get(f"/api/feature/stats-source/reconcile/{accept_no}",
                           params={"意图类别": "支付退款"})
            assert r.status_code == 200
            verdict = r.json()
            assert verdict["重放核对"]["登记值与冻结重放一致"] is True
            assert verdict["重放核对"]["重放统计"]["reviewed_count"] == 1
            added = verdict["变化范围"]["复核新增"]
            assert len(added) == 1 and added[0]["登记编号"] == "PAY-1"
            assert added[0]["人工判定"] == "客户投诉"
            assert verdict["有变化"] is True
            assert verdict["选样范围是否受影响"] is True
            assert verdict["选样结论"] == "reconfirm_required"
            assert "支付退款" in verdict["受影响类别"]

    def test_frozen_sheet_and_sample_do_not_change_after_later_confirm(self, isolated_store):
        from fastapi.testclient import TestClient
        from app.main import app
        with TestClient(app) as client:
            accept_no = self._round_with_later_correction(client)
            sheet1 = client.get(f"/api/feature/stats-source/rounds/{accept_no}").json()
            sample1 = client.post("/api/feature/stats-source/misclassification-sample",
                                   json={"round_ref": accept_no, "意图类别": "支付退款"}).json()
            # 再次回查/重放，冻结内容保持
            sheet2 = client.get(f"/api/feature/stats-source/rounds/{accept_no}").json()
            sample2 = client.post("/api/feature/stats-source/misclassification-sample",
                                   json={"round_ref": accept_no, "意图类别": "支付退款"}).json()
            assert sheet1["来源指纹"] == sheet2["来源指纹"]
            assert sheet2["复核有效集"]["数量"] == 1
            assert sample1["样本"] == sample2["样本"]
            assert sample2["样本"][0]["快照判定"] == "无复核"

    def test_unrelated_category_can_continue(self, isolated_store):
        from fastapi.testclient import TestClient
        from app.main import app
        with TestClient(app) as client:
            accept_no = self._round_with_later_correction(client)
            r = client.get(f"/api/feature/stats-source/reconcile/{accept_no}",
                           params={"category": "播放体验"})
            verdict = r.json()
            assert verdict["有变化"] is True
            assert verdict["选样范围是否受影响"] is False
            assert verdict["选样结论"] == "continue"

    def test_next_round_absorbs_later_confirmation(self, isolated_store):
        from fastapi.testclient import TestClient
        from app.main import app
        with TestClient(app) as client:
            self._round_with_later_correction(client)
            r = client.post("/api/model_stats/1/actions", json={"action": "刷新统计"})
            next_no = r.json()["entry"]["登记编号"]
            assert next_no == "MODE-0005"
            assert r.json()["entry"]["复核占比"] == "100.00%"  # 2 有效复核 / 2 有效预测
            r = client.get(f"/api/feature/stats-source/reconcile/{next_no}",
                            params={"意图类别": "支付退款"})
            verdict = r.json()
            assert verdict["有变化"] is False
            assert verdict["选样结论"] == "continue"

    def test_unknown_round_returns_404(self, isolated_store):
        from fastapi.testclient import TestClient
        from app.main import app
        with TestClient(app) as client:
            r = client.get("/api/feature/stats-source/rounds/MODE-9999")
            assert r.status_code == 404
            r = client.get("/api/feature/stats-source/reconcile/MODE-9999")
            assert r.status_code == 404
            r = client.post("/api/feature/stats-source/misclassification-sample",
                            json={"round_ref": "MODE-9999", "意图类别": "X"})
            assert r.status_code == 404

    def test_model_stats_endpoint_response_shape_unchanged(self, isolated_store):
        from fastapi.testclient import TestClient
        from app.main import app
        _populated_scenario()
        with TestClient(app) as client:
            r = client.get("/api/feature/model-stats")
            assert r.status_code == 200
            assert set(r.json().keys()) == {
                "total_predictions", "reviewed_count", "correct_count",
                "accuracy", "review_ratio", "high_confidence_ratio"}
