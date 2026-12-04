#!/usr/bin/env python3
"""统计来源核对单 · 场景重放与自检脚本。

按题述时间线用 FastAPI TestClient 走真实 HTTP 路由：

  1. 主管刷新 GET /api/feature/model-stats（实时查询批次）；
  2. 主管在模型统计对草稿 id=1 执行「刷新统计」，收到受理编号 MODE-0004（登记轮次）；
  3. 值班员凭受理编号选择意图类别「支付退款」做误分抽查（报告未发布）；
  4. 人工复核入口同时确认一笔关联该类别预测的复核更正（轮次之后的新确认）；
  5. 凭统计来源核对单回查 MODE-0004：冻结重放 + 漂移比对 + 选样结论；
  6. 再刷新一轮 MODE-0005，验证之后到达的确认由下一次统计处理。

用法（在 backend/ 目录）：
    .venv/bin/python scripts/replay_stats_check.py

脚本使用临时 WORKBENCH_DB，不影响 runtime/ 下的正式数据。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

# 必须在导入 app.store 之前指定独立数据库。
_DB_DIR = Path(tempfile.mkdtemp(prefix="stats-check-replay-"))
os.environ["WORKBENCH_DB"] = str(_DB_DIR / "workbench.sqlite3")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.store import store  # noqa: E402


def seed_row(module: str, **fields) -> int:
    with store.edit(module):
        rows = store.rows(module)
        nid = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        entry = {"id": nid, "pending": False, "abnormal": False}
        entry.update(fields)
        rows.append(entry)
    return nid


def clear_module(module: str) -> None:
    with store.edit(module):
        store.rows(module).clear()


def banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> int:
    failures: list[str] = []

    def check(cond: bool, label: str, detail: str = "") -> None:
        print(f"[{'PASS' if cond else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
        if not cond:
            failures.append(label)

    # ---- 场景材料：清掉占位的预测/复核样例，保留 model_stats 三条种子（草稿 id=1）----
    clear_module("intent_predict")
    clear_module("human_review")

    # 轮次之前已生效的预测（3 条，分属三个类别）
    seed_row("intent_predict", id=1, status="已确认", pending=False, abnormal=False,
             原始咨询="申请退款后一直处理中", 预测分类="支付退款", 置信度分数="0.8600",
             预测时间="2026-12-04 08:10", 登记编号="INTE-PAY-01",
             负责人="主管", 生效版本="v1.0", 备注说明="场景预测")
    seed_row("intent_predict", id=2, status="已确认", pending=False, abnormal=False,
             原始咨询="换了手机号以后登录收不到验证码", 预测分类="账户登录", 置信度分数="0.7400",
             预测时间="2026-12-04 08:20", 登记编号="INTE-LOGIN-01",
             负责人="主管", 生效版本="v1.0", 备注说明="场景预测")
    seed_row("intent_predict", id=3, status="已确认", pending=False, abnormal=False,
             原始咨询="视频播放时画面卡顿没有声音", 预测分类="播放体验", 置信度分数="0.9100",
             预测时间="2026-12-04 08:30", 登记编号="INTE-PLAY-01",
             负责人="主管", 生效版本="v1.0", 备注说明="场景预测")

    # 轮次之前已确认的复核：维持账户登录预测（配对一致 -> 正确）
    seed_row("human_review", id=1, status="已确认", pending=False, abnormal=False,
             原预测分类="账户登录", 人工判定="账户登录", 修正原因="验证码渠道正常",
             复核人="客服甲", 登记编号="INTE-LOGIN-01",
             负责人="客服甲", 生效版本="v1.0", 备注说明="轮次前已确认")

    # 另一笔复核更正：轮次时还是草稿，正好在值班员选样后由人工复核入口确认
    seed_row("human_review", id=2, status="草稿", pending=True, abnormal=False,
             原预测分类="支付退款", 人工判定="客户投诉", 修正原因="退款长时间未到账，应转投诉通道",
             复核人="客服乙", 登记编号="INTE-PAY-01",
             负责人="客服乙", 生效版本="v1.0", 备注说明="并发确认的更正")

    client = TestClient(app)

    # ---- 步骤 1：主管刷新 GET /api/feature/model-stats ----
    banner("步骤 1  主管刷新 GET /api/feature/model-stats（实时查询批次）")
    r = client.get("/api/feature/model-stats")
    check(r.status_code == 200, "GET /api/feature/model-stats 200", str(r.status_code))
    live_stats = r.json()
    expected_keys = {"total_predictions", "reviewed_count", "correct_count",
                     "accuracy", "review_ratio", "high_confidence_ratio"}
    check(set(live_stats.keys()) == expected_keys,
          "实时统计字段保持原 6 个键、无新增字段", json.dumps(live_stats, ensure_ascii=False))
    check(live_stats == {
        "total_predictions": 3, "reviewed_count": 1, "correct_count": 1,
        "accuracy": 1 / 3, "review_ratio": 1 / 3, "high_confidence_ratio": 1.0,
    }, "实时统计数值与旧口径一致（分母不兜底、原始浮点）", json.dumps(live_stats, ensure_ascii=False))

    r = client.get("/api/feature/stats-source/current")
    check(r.status_code == 200, "GET /stats-source/current 200")
    live_sheet = r.json()
    check(live_sheet["核对单类型"] == "实时查询"
          and live_sheet["预测有效集"]["数量"] == 3
          and live_sheet["复核有效集"]["数量"] == 1,
          "实时查询核对单记录了当次有效集合",
          f"{live_sheet['核对单号']} / {live_sheet['批次号']} / fp={live_sheet['来源指纹'][:19]}…")
    live_fp = live_sheet["来源指纹"]

    # ---- 步骤 2：对模型统计草稿 id=1 执行刷新统计，取得受理编号 ----
    banner("步骤 2  模型统计对草稿 id=1 执行「刷新统计」（登记轮次）")
    r = client.post("/api/model_stats/1/actions", json={"action": "刷新统计"})
    check(r.status_code == 200, "POST /api/model_stats/1/actions 200", r.text[:300])
    action_body = r.json()
    check(action_body["ok"] is True and action_body["message"] == "统计指标已刷新",
          "动作返回 ok 与原消息", action_body.get("message"))
    round_entry = action_body["entry"]
    accept_no = round_entry["登记编号"]
    check(accept_no == "MODE-0004", "收到受理编号 MODE-0004", accept_no)
    check(round_entry["总预测量"] == "3"
          and round_entry["准确率"] == "33.33%"
          and round_entry["复核占比"] == "33.33%"
          and round_entry["status"] == "已确认",
          "登记行保持原有字段与 .2% 舍入",
          json.dumps({k: round_entry[k] for k in ("总预测量", "准确率", "复核占比")}, ensure_ascii=False))
    # 动作返回的 entry 不得被塞入核对单字段（既有输出不变）
    check("来源指纹" not in round_entry and "核对单号" not in round_entry,
          "动作 entry 未新增核对单字段")

    r = client.get(f"/api/feature/stats-source/rounds/{accept_no}")
    check(r.status_code == 200, f"GET /stats-source/rounds/{accept_no} 200")
    round_sheet = r.json()
    check(round_sheet["核对单号"] == f"CHK-{accept_no}"
          and round_sheet["核对单类型"] == "登记轮次"
          and round_sheet["受理编号"] == accept_no,
          "登记轮次核对单按受理编号落盘", round_sheet["核对单号"])
    check(round_sheet["预测有效集"]["数量"] == 3
          and round_sheet["复核有效集"]["数量"] == 1
          and round_sheet["计数"] == {"预测数": 3, "复核数": 1, "正确数": 1},
          "轮次冻结材料：3 条有效预测、1 条已确认复核（草稿更正不在内）",
          json.dumps(round_sheet["计数"], ensure_ascii=False))
    check(round_sheet["来源指纹"] == live_fp,
          "同一时刻的实时查询与登记轮次材料一致（指纹相同，批次号不同）",
          f"live={live_sheet['批次号']} round={round_sheet['批次号']}")
    check(live_sheet["批次号"] != round_sheet["批次号"],
          "两次计算是不同批次（批次号不同，不把同一天计算当成同一次取数）")
    round_batch = round_sheet["批次号"]
    round_fp = round_sheet["来源指纹"]

    # ---- 步骤 3：值班员凭受理号选「支付退款」做误分抽查（报告未发布）----
    banner("步骤 3  值班员凭受理号选类别「支付退款」取误分抽查样本")
    r = client.post("/api/feature/stats-source/misclassification-sample",
                    json={"round_ref": accept_no, "意图类别": "支付退款", "size": 20})
    check(r.status_code == 200, "POST /stats-source/misclassification-sample 200", r.text[:300])
    sample = r.json()
    check(sample["类别候选数"] == 1 and sample["抽样数"] == 1,
          "冻结轮次中「支付退款」候选 1 条", f"候选={sample['类别候选数']}")
    check(sample["样本"][0]["登记编号"] == "INTE-PAY-01"
          and sample["样本"][0]["快照判定"] == "无复核",
          "原报告样本为 INTE-PAY-01，轮次快照中该预测尚无有效复核（草稿更正不可见）",
          sample["样本"][0].get("快照判定", ""))
    sample_before = json.dumps(sample["样本"], ensure_ascii=False, sort_keys=True)

    # ---- 步骤 4：人工复核入口同时确认那笔更正 ----
    banner("步骤 4  人工复核入口确认关联 INTE-PAY-01 的复核更正（轮次之后到达）")
    r = client.post("/api/human_review/2/actions", json={"action": "提交复核"})
    check(r.status_code == 200, "POST /api/human_review/2/actions 200", r.text[:300])
    review_body = r.json()
    check(review_body["ok"] is True and review_body["entry"]["status"] == "已确认",
          "复核更正已确认", review_body.get("message", ""))

    # ---- 步骤 5：凭核对单回查已登记的 MODE-0004 ----
    banner("步骤 5  凭统计来源核对单回查 MODE-0004（类别=支付退款）")
    r = client.get(f"/api/feature/stats-source/reconcile/{accept_no}",
                   params={"意图类别": "支付退款"})
    check(r.status_code == 200, "GET /stats-source/reconcile/MODE-0004 200", r.text[:300])
    verdict = r.json()
    print("\n--- 核对结论说明 ---\n" + verdict["结论说明"] + "\n")
    print("变化范围：")
    for change_key, items in verdict["变化范围"].items():
        print(f"  {change_key}: {len(items)} 条" + (
            f" -> {[i.get('登记编号') or i.get('id') for i in items]}" if items else ""))
    print("受影响类别：", verdict["受影响类别"])
    print("选样结论：", verdict["选样结论"],
          "| 范围受影响：", verdict["选样范围是否受影响"])
    print("重放字段核对：", json.dumps(verdict["重放核对"]["登记字段核对"], ensure_ascii=False))

    check(verdict["重放核对"]["登记值与冻结重放一致"] is True,
          "MODE-0004 登记值可由冻结集合原样重放（历史轮次数字不变）")
    replay = verdict["重放核对"]["重放统计"]
    check(replay["total_predictions"] == 3 and replay["reviewed_count"] == 1
          and replay["correct_count"] == 1,
          "冻结重放统计仍是轮次当时的 3 预测 / 1 复核 / 1 正确",
          json.dumps(replay, ensure_ascii=False))
    new_revs = verdict["变化范围"]["复核新增"]
    check(len(new_revs) == 1 and new_revs[0]["id"] == 2
          and new_revs[0]["登记编号"] == "INTE-PAY-01"
          and new_revs[0]["人工判定"] == "客户投诉",
          "变化范围精确捕获轮次后确认的复核更正（HUMA id=2 / INTE-PAY-01）")
    check(verdict["有变化"] is True and verdict["选样范围是否受影响"] is True,
          "当前有效集与轮次批次不一致，且触及选样类别「支付退款」")
    check(verdict["选样结论"] == "reconfirm_required",
          "裁定：原选样不能直接按原报告继续，变化范围须交值班员重新确认")
    check("支付退款" in verdict["受影响类别"], "受影响类别包含「支付退款」")

    # 冻结单本身不被后续确认改写：重取轮次核对单与原样本，仍只读到当次集合
    r = client.get(f"/api/feature/stats-source/rounds/{accept_no}")
    frozen_again = r.json()
    check(frozen_again["复核有效集"]["数量"] == 1
          and frozen_again["来源指纹"] == round_fp
          and frozen_again["批次号"] == round_batch,
          "重放旧对账只读取当次有效集合：MODE-0004 核对单指纹/批次不变")
    r = client.post("/api/feature/stats-source/misclassification-sample",
                    json={"round_ref": accept_no, "意图类别": "支付退款"})
    sample_after = r.json()
    check(json.dumps(sample_after["样本"], ensure_ascii=False, sort_keys=True) == sample_before,
          "旧报告选样可按冻结批次原样重放（仍为「无复核」快照）")

    # 不指定类别回查：全局漂移同样要求值班员确认
    r = client.get(f"/api/feature/stats-source/reconcile/{accept_no}")
    v_global = r.json()
    check(v_global["选样结论"] == "reconfirm_required" and v_global["有变化"] is True,
          "未指定类别时按全部范围判定为须重新确认")

    # 无关类别（播放体验）不被该笔更正触及 -> 该类别选样可继续
    r = client.get(f"/api/feature/stats-source/reconcile/{accept_no}",
                   params={"category": "播放体验"})
    v_other = r.json()
    check(v_other["选样结论"] == "continue"
          and v_other["选样范围是否受影响"] is False,
          "变化不涉及的类别「播放体验」选样可按原报告继续")

    # 未知受理号 -> 404
    r = client.get("/api/feature/stats-source/reconcile/MODE-9999")
    check(r.status_code == 404, "未知受理号回查返回 404")

    # ---- 步骤 6：下一次刷新统计把之后到达的确认纳入新批次 ----
    banner("步骤 6  主管再次刷新统计 -> MODE-0005（下一次统计处理新确认）")
    r = client.post("/api/model_stats/1/actions", json={"action": "刷新统计"})
    body2 = r.json()
    accept_no_2 = body2["entry"]["登记编号"]
    check(accept_no_2 == "MODE-0005", "第二轮受理编号 MODE-0005", accept_no_2)
    check(body2["entry"]["复核占比"] == "66.67%",
          "新轮次按当前有效集计算：复核 2/3 -> 66.67%",
          body2["entry"]["复核占比"])
    r = client.get(f"/api/feature/stats-source/rounds/{accept_no_2}")
    sheet2 = r.json()
    check(sheet2["复核有效集"]["数量"] == 2
          and sheet2["计数"]["正确数"] == 1,
          "MODE-0005 冻结集合包含新确认的更正（更正不计正确，正确数仍为 1）",
          json.dumps(sheet2["计数"], ensure_ascii=False))
    r = client.get(f"/api/feature/stats-source/reconcile/{accept_no_2}",
                   params={"意图类别": "支付退款"})
    v2 = r.json()
    check(v2["有变化"] is False and v2["选样结论"] == "continue",
          "MODE-0005 与当前有效集一致：新批次下选样材料自洽，可继续")

    # 轮次列表包含两张登记核对单
    r = client.get("/api/feature/stats-source/rounds")
    rounds = r.json()
    check(rounds["total"] >= 2
          and {item["受理编号"] for item in rounds["items"]} >= {"MODE-0004", "MODE-0005"},
          "核对单列表可查到两轮登记", f"total={rounds['total']}")

    banner("场景回放结论")
    if failures:
        print(f"失败 {len(failures)} 项：")
        for item in failures:
            print("  -", item)
        return 1
    print("全部核对断言通过：")
    print("  • 共用取数后两套统计的字段、空集兜底与舍入保持旧样例行为；")
    print("  • 每次查询/刷新形成独立批次核对单，登记轮次冻结当次有效集合；")
    print("  • MODE-0004 登记数字可原样重放，但轮次后确认的支付退款更正")
    print("    触及值班员所选类别 -> 误分抽查不能直接按原报告继续，")
    print("    变化范围（复核 HUMA id=2 / INTE-PAY-01：支付退款 -> 客户投诉）")
    print("    须交值班员重新确认；该确认已由下一轮 MODE-0005 纳入。")
    print(f"\n临时数据库与核对单表：{_DB_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
