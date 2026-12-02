# -*- coding: utf-8 -*-
"""
企业级高仿真电商数仓 + 在线 A/B 实验平台数据初始化脚本
支持一键初始化 SQLite（零配置演示）与 MySQL 8.0（生产级关系型数仓）
数据规模：9 张核心表，总计约 26 万行高仿真业务数据（固定随机种子，100% 可复现）
"""

import argparse
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# 将项目根目录加入模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ==================== 1. DDL 建表语句（兼容 MySQL 8.0 与 SQLite） ====================

def get_ddl_statements(dialect: str) -> List[str]:
    """根据数据库方言返回 9 张企业表的建表 DDL 与索引语句"""
    if dialect == "mysql":
        return [
            "DROP TABLE IF EXISTS ab_user_metrics",
            "DROP TABLE IF EXISTS ab_assignments",
            "DROP TABLE IF EXISTS ab_experiments",
            "DROP TABLE IF EXISTS fact_user_events",
            "DROP TABLE IF EXISTS fact_order_items",
            "DROP TABLE IF EXISTS fact_orders",
            "DROP TABLE IF EXISTS dim_campaigns",
            "DROP TABLE IF EXISTS dim_products",
            "DROP TABLE IF EXISTS dim_users",
            """
            CREATE TABLE dim_users (
                user_id INT PRIMARY KEY,
                register_date DATE NOT NULL,
                channel VARCHAR(32) NOT NULL,
                city_tier VARCHAR(16) NOT NULL,
                region VARCHAR(16) NOT NULL,
                vip_level VARCHAR(16) NOT NULL,
                age_group VARCHAR(16) NOT NULL,
                INDEX idx_users_channel (channel),
                INDEX idx_users_region (region)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE dim_products (
                product_id INT PRIMARY KEY,
                product_name VARCHAR(128) NOT NULL,
                category_l1 VARCHAR(32) NOT NULL,
                category_l2 VARCHAR(32) NOT NULL,
                brand VARCHAR(64) NOT NULL,
                cost_price DECIMAL(10, 2) NOT NULL,
                list_price DECIMAL(10, 2) NOT NULL,
                INDEX idx_products_cat (category_l1)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE dim_campaigns (
                campaign_id INT PRIMARY KEY,
                campaign_name VARCHAR(128) NOT NULL,
                campaign_type VARCHAR(32) NOT NULL,
                start_date DATE NOT NULL,
                end_date DATE NOT NULL,
                budget DECIMAL(12, 2) NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE fact_orders (
                order_id INT PRIMARY KEY,
                user_id INT NOT NULL,
                campaign_id INT NULL,
                order_time DATETIME NOT NULL,
                order_date DATE NOT NULL,
                order_status VARCHAR(20) NOT NULL,
                gross_amount DECIMAL(10, 2) NOT NULL,
                discount_amount DECIMAL(10, 2) NOT NULL,
                pay_amount DECIMAL(10, 2) NOT NULL,
                payment_method VARCHAR(32) NOT NULL,
                INDEX idx_orders_user (user_id),
                INDEX idx_orders_date (order_date),
                INDEX idx_orders_status (order_status),
                INDEX idx_orders_camp (campaign_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE fact_order_items (
                item_id INT PRIMARY KEY,
                order_id INT NOT NULL,
                product_id INT NOT NULL,
                quantity INT NOT NULL,
                unit_price DECIMAL(10, 2) NOT NULL,
                unit_cost DECIMAL(10, 2) NOT NULL,
                line_amount DECIMAL(10, 2) NOT NULL,
                INDEX idx_items_order (order_id),
                INDEX idx_items_product (product_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE fact_user_events (
                event_id INT PRIMARY KEY,
                user_id INT NOT NULL,
                product_id INT NULL,
                session_id VARCHAR(64) NOT NULL,
                event_time DATETIME NOT NULL,
                event_date DATE NOT NULL,
                event_type VARCHAR(24) NOT NULL,
                platform VARCHAR(24) NOT NULL,
                INDEX idx_events_date (event_date),
                INDEX idx_events_type (event_type),
                INDEX idx_events_user (user_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE ab_experiments (
                exp_id VARCHAR(32) PRIMARY KEY,
                exp_name VARCHAR(128) NOT NULL,
                owner_team VARCHAR(64) NOT NULL,
                start_date DATE NOT NULL,
                end_date DATE NOT NULL,
                target_control_ratio DOUBLE NOT NULL,
                target_treatment_ratio DOUBLE NOT NULL,
                primary_metric VARCHAR(64) NOT NULL,
                hypothesis TEXT NOT NULL,
                status VARCHAR(24) NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE ab_assignments (
                assignment_id INT PRIMARY KEY,
                exp_id VARCHAR(32) NOT NULL,
                user_id INT NOT NULL,
                group_name VARCHAR(24) NOT NULL,
                assigned_time DATETIME NOT NULL,
                device_os VARCHAR(16) NOT NULL,
                INDEX idx_assign_exp (exp_id, group_name)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE ab_user_metrics (
                metric_record_id INT PRIMARY KEY,
                exp_id VARCHAR(32) NOT NULL,
                user_id INT NOT NULL,
                group_name VARCHAR(24) NOT NULL,
                metric_name VARCHAR(64) NOT NULL,
                metric_value DOUBLE NOT NULL,
                INDEX idx_metrics_exp (exp_id, group_name)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
        ]

    # SQLite 方言 DDL
    return [
        "DROP TABLE IF EXISTS ab_user_metrics",
        "DROP TABLE IF EXISTS ab_assignments",
        "DROP TABLE IF EXISTS ab_experiments",
        "DROP TABLE IF EXISTS fact_user_events",
        "DROP TABLE IF EXISTS fact_order_items",
        "DROP TABLE IF EXISTS fact_orders",
        "DROP TABLE IF EXISTS dim_campaigns",
        "DROP TABLE IF EXISTS dim_products",
        "DROP TABLE IF EXISTS dim_users",
        """
        CREATE TABLE dim_users (
            user_id INTEGER PRIMARY KEY,
            register_date TEXT NOT NULL,
            channel TEXT NOT NULL,
            city_tier TEXT NOT NULL,
            region TEXT NOT NULL,
            vip_level TEXT NOT NULL,
            age_group TEXT NOT NULL
        )
        """,
        "CREATE INDEX idx_users_channel ON dim_users(channel)",
        "CREATE INDEX idx_users_region ON dim_users(region)",
        """
        CREATE TABLE dim_products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category_l1 TEXT NOT NULL,
            category_l2 TEXT NOT NULL,
            brand TEXT NOT NULL,
            cost_price REAL NOT NULL,
            list_price REAL NOT NULL
        )
        """,
        "CREATE INDEX idx_products_cat ON dim_products(category_l1)",
        """
        CREATE TABLE dim_campaigns (
            campaign_id INTEGER PRIMARY KEY,
            campaign_name TEXT NOT NULL,
            campaign_type TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            budget REAL NOT NULL
        )
        """,
        """
        CREATE TABLE fact_orders (
            order_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            campaign_id INTEGER NULL,
            order_time TEXT NOT NULL,
            order_date TEXT NOT NULL,
            order_status TEXT NOT NULL,
            gross_amount REAL NOT NULL,
            discount_amount REAL NOT NULL,
            pay_amount REAL NOT NULL,
            payment_method TEXT NOT NULL
        )
        """,
        "CREATE INDEX idx_orders_user ON fact_orders(user_id)",
        "CREATE INDEX idx_orders_date ON fact_orders(order_date)",
        "CREATE INDEX idx_orders_status ON fact_orders(order_status)",
        "CREATE INDEX idx_orders_camp ON fact_orders(campaign_id)",
        """
        CREATE TABLE fact_order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            unit_cost REAL NOT NULL,
            line_amount REAL NOT NULL
        )
        """,
        "CREATE INDEX idx_items_order ON fact_order_items(order_id)",
        "CREATE INDEX idx_items_product ON fact_order_items(product_id)",
        """
        CREATE TABLE fact_user_events (
            event_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            product_id INTEGER NULL,
            session_id TEXT NOT NULL,
            event_time TEXT NOT NULL,
            event_date TEXT NOT NULL,
            event_type TEXT NOT NULL,
            platform TEXT NOT NULL
        )
        """,
        "CREATE INDEX idx_events_date ON fact_user_events(event_date)",
        "CREATE INDEX idx_events_type ON fact_user_events(event_type)",
        "CREATE INDEX idx_events_user ON fact_user_events(user_id)",
        """
        CREATE TABLE ab_experiments (
            exp_id TEXT PRIMARY KEY,
            exp_name TEXT NOT NULL,
            owner_team TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            target_control_ratio REAL NOT NULL,
            target_treatment_ratio REAL NOT NULL,
            primary_metric TEXT NOT NULL,
            hypothesis TEXT NOT NULL,
            status TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE ab_assignments (
            assignment_id INTEGER PRIMARY KEY,
            exp_id TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            group_name TEXT NOT NULL,
            assigned_time TEXT NOT NULL,
            device_os TEXT NOT NULL
        )
        """,
        "CREATE INDEX idx_assign_exp ON ab_assignments(exp_id, group_name)",
        """
        CREATE TABLE ab_user_metrics (
            metric_record_id INTEGER PRIMARY KEY,
            exp_id TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            group_name TEXT NOT NULL,
            metric_name TEXT NOT NULL,
            metric_value REAL NOT NULL
        )
        """,
        "CREATE INDEX idx_metrics_exp ON ab_user_metrics(exp_id, group_name)",
    ]


# ==================== 2. 高仿真企业数据生成引擎 ====================

def generate_all_datasets(seed: int = 42) -> Dict[str, List[Tuple[Any, ...]]]:
    """
    向量化生成 9 张企业级数据表，内嵌真实商业规律与统计异常案例：
    - 季节性：618、双11 订单明显跃升
    - 渠道差异：Douyin 流量大但退款率显著偏高（适合归因分析），AppStore/Organic LTV 更高
    - 4 个典型 A/B 实验：长尾偏态显著提升 / Android 端崩溃引发 SRM 异常 / 异方差显著 / 无显著差异
    """
    rng = np.random.default_rng(seed)

    # ---------- 1. dim_users (10,000 用户) ----------
    n_users = 10000
    user_ids = np.arange(1, n_users + 1)
    base_reg = datetime(2024, 1, 1)
    reg_offsets = rng.integers(0, 1030, size=n_users)  # 2024-01 至 2026-10
    reg_dates = [(base_reg + timedelta(days=int(d))).strftime("%Y-%m-%d") for d in reg_offsets]

    channels = rng.choice(
        ["Douyin", "Xiaohongshu", "AppStore", "Organic", "WeChat_Ads"],
        size=n_users,
        p=[0.30, 0.20, 0.18, 0.17, 0.15],
    )
    city_tiers = rng.choice(["Tier1", "Tier2", "Tier3", "Tier4+"], size=n_users, p=[0.24, 0.34, 0.25, 0.17])
    regions = rng.choice(["华东", "华南", "华北", "西南", "华中"], size=n_users, p=[0.32, 0.22, 0.19, 0.14, 0.13])
    vip_levels = rng.choice(["Normal", "Silver", "Gold", "Platinum"], size=n_users, p=[0.58, 0.24, 0.13, 0.05])
    age_groups = rng.choice(["18-24", "25-34", "35-44", "45+"], size=n_users, p=[0.22, 0.42, 0.24, 0.12])

    dim_users = list(zip(
        user_ids.tolist(), reg_dates, channels.tolist(),
        city_tiers.tolist(), regions.tolist(), vip_levels.tolist(), age_groups.tolist()
    ))
    user_channel_map = dict(zip(user_ids.tolist(), channels.tolist()))
    user_vip_map = dict(zip(user_ids.tolist(), vip_levels.tolist()))

    # ---------- 2. dim_products (150 SKU) ----------
    cat_specs = {
        "数码家电": (["无线耳机", "智能手表", "扫地机器人", "机械键盘", "投影仪"], ["TechPro", "NovaSound", "LumiHome"], (320, 2200), (0.72, 0.80)),
        "美妆个护": (["精华液", "防晒霜", "洁面乳", "气垫粉底", "护发精油"], ["PureSkin", "AuraLab", "VelvetGlow"], (95, 580), (0.38, 0.48)),
        "服饰鞋包": (["冲锋衣", "运动跑鞋", "羊绒衫", "通勤双肩包", "牛仔裤"], ["UrbanWalk", "PeakFit", "NordStyle"], (140, 880), (0.46, 0.56)),
        "食品生鲜": (["精品咖啡豆", "有机坚果礼盒", "冷链牛肉", "益生菌", "高山绿茶"], ["FreshOrigin", "RoastCraft", "GreenFarm"], (45, 280), (0.62, 0.72)),
        "家居生活": (["记忆棉枕头", "四件套", "保温杯", "香薰蜡烛", "收纳箱"], ["CozyNest", "SimpleLife", "ZenHome"], (60, 420), (0.52, 0.62)),
    }
    dim_products = []
    prod_info = {}
    pid = 1
    for cat_l1, (l2_list, brands, price_range, cost_ratio_range) in cat_specs.items():
        for i in range(30):
            cat_l2 = l2_list[i % len(l2_list)]
            brand = brands[i % len(brands)]
            list_price = round(float(rng.uniform(*price_range)), 2)
            cost_price = round(list_price * float(rng.uniform(*cost_ratio_range)), 2)
            pname = f"{brand} {cat_l2} {2026}款 #{pid:03d}"
            dim_products.append((pid, pname, cat_l1, cat_l2, brand, cost_price, list_price))
            prod_info[pid] = (cat_l1, cost_price, list_price)
            pid += 1

    # ---------- 3. dim_campaigns (10 个 2026 年营销活动) ----------
    dim_campaigns = [
        (1, "2026年货节满减大促", "满减大促", "2026-01-10", "2026-01-25", 450000.00),
        (2, "38女王节美妆品类券", "品类券", "2026-03-01", "2026-03-10", 220000.00),
        (3, "春季焕新会员日", "会员日", "2026-04-15", "2026-04-20", 150000.00),
        (4, "五一出行特惠季", "满减大促", "2026-04-28", "2026-05-05", 260000.00),
        (5, "618年中狂欢大促", "满减大促", "2026-06-01", "2026-06-20", 980000.00),
        (6, "暑期数码焕新券", "品类券", "2026-07-15", "2026-07-31", 300000.00),
        (7, "新客首单专享补贴", "新人专享", "2026-08-01", "2026-08-31", 320000.00),
        (8, "中秋金秋会员礼遇", "会员日", "2026-09-15", "2026-09-25", 180000.00),
        (9, "国庆黄金周大促", "满减大促", "2026-09-29", "2026-10-08", 360000.00),
        (10, "双11全球狂欢节", "满减大促", "2026-11-01", "2026-11-15", 1350000.00),
    ]
    camp_windows = [
        (c[0], datetime.strptime(c[3], "%Y-%m-%d").date(), datetime.strptime(c[4], "%Y-%m-%d").date())
        for c in dim_campaigns
    ]

    # ---------- 4 & 5. fact_orders (45,000 笔) & fact_order_items (~68,000 条) ----------
    n_orders = 45000
    # 按月分布权重（突出 6 月 618 和 11 月双 11 峰值）
    month_weights = np.array([0.085, 0.060, 0.075, 0.075, 0.080, 0.135, 0.078, 0.082, 0.085, 0.095, 0.150])
    month_weights /= month_weights.sum()
    order_months = rng.choice(np.arange(1, 12), size=n_orders, p=month_weights)

    # 高价值 VIP 下单概率更高
    vip_weight_map = {"Normal": 1.0, "Silver": 1.9, "Gold": 3.2, "Platinum": 5.5}
    user_weights = np.array([vip_weight_map[v] for v in vip_levels], dtype=float)
    # 故意让约 22% 的普通用户不下单，模拟真实的渠道转化漏斗
    non_buyer_mask = (vip_levels == "Normal") & (rng.random(n_users) < 0.38)
    user_weights[non_buyer_mask] = 0.0
    user_weights /= user_weights.sum()

    order_user_ids = rng.choice(user_ids, size=n_orders, p=user_weights)
    payment_methods = rng.choice(["Alipay", "WeChatPay", "CreditCard"], size=n_orders, p=[0.46, 0.42, 0.12])
    item_counts = rng.choice([1, 2, 3], size=n_orders, p=[0.58, 0.30, 0.12])

    fact_orders = []
    fact_order_items = []
    item_id = 1
    days_in_month = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30}

    for oid in range(1, n_orders + 1):
        m = int(order_months[oid - 1])
        d = int(rng.integers(1, days_in_month[m] + 1))
        h = int(rng.integers(8, 24))
        mi = int(rng.integers(0, 60))
        sec = int(rng.integers(0, 60))
        dt = datetime(2026, m, d, h, mi, sec)
        od_date = dt.date()
        od_date_str = od_date.strftime("%Y-%m-%d")
        od_time_str = dt.strftime("%Y-%m-%d %H:%M:%S")

        uid = int(order_user_ids[oid - 1])
        ch = user_channel_map[uid]
        vip = user_vip_map[uid]

        # 判断是否命中营销活动
        cid = None
        for camp_id, s_dt, e_dt in camp_windows:
            if s_dt <= od_date <= e_dt and rng.random() < 0.72:
                cid = camp_id
                break

        # 生成订单明细
        k_items = int(item_counts[oid - 1])
        chosen_pids = rng.choice(np.arange(1, 151), size=k_items, replace=False)
        gross_amt = 0.0
        temp_items = []
        for cpid in chosen_pids:
            cpid = int(cpid)
            _, c_price, l_price = prod_info[cpid]
            qty = int(rng.choice([1, 2], p=[0.84, 0.16]))
            gross_amt += l_price * qty
            temp_items.append((cpid, qty, c_price, l_price))

        # 折扣逻辑（有活动或高等级 VIP 折扣更高）
        disc_rate = float(rng.uniform(0.08, 0.22)) if cid is not None else float(rng.uniform(0.0, 0.06))
        if vip in ("Gold", "Platinum"):
            disc_rate = min(disc_rate + 0.04, 0.28)
        discount_amt = round(gross_amt * disc_rate, 2)
        pay_amt = round(max(gross_amt - discount_amt, 1.0), 2)

        # 写入明细（按比例分摊折扣后的成交单价）
        eff_ratio = pay_amt / gross_amt if gross_amt > 0 else 1.0
        for cpid, qty, c_price, l_price in temp_items:
            u_price = round(l_price * eff_ratio, 2)
            l_amt = round(u_price * qty, 2)
            fact_order_items.append((item_id, oid, cpid, qty, u_price, c_price, l_amt))
            item_id += 1

        # 订单状态分布（故意设定 Douyin 渠道退款率偏高，便于演示渠道归因分析）
        if ch == "Douyin":
            status_probs = [0.66, 0.07, 0.15, 0.12]  # completed, paid, refunded(15%), cancelled
        elif ch == "WeChat_Ads":
            status_probs = [0.71, 0.07, 0.10, 0.12]
        else:
            status_probs = [0.76, 0.07, 0.06, 0.11]
        status = str(rng.choice(["completed", "paid", "refunded", "cancelled"], p=status_probs))

        fact_orders.append((
            oid, uid, cid, od_time_str, od_date_str, status,
            round(gross_amt, 2), discount_amt, pay_amt, str(payment_methods[oid - 1])
        ))

    # ---------- 6. fact_user_events (行为漏斗埋点 ~105,000 条) ----------
    # 生成 45,000 个访问会话，按平台不同设定真实转化漏斗衰减率
    n_sessions = 45000
    session_users = rng.choice(user_ids, size=n_sessions)
    session_platforms = rng.choice(["iOS", "Android", "MiniProgram"], size=n_sessions, p=[0.36, 0.42, 0.22])
    # 故意让 MiniProgram 加购到结算流失偏高，适合演示分端漏斗诊断
    funnel_rates = {
        "iOS": (0.64, 0.42, 0.58, 0.78),          # view->click, click->cart, cart->checkout, checkout->pay
        "Android": (0.58, 0.37, 0.54, 0.74),
        "MiniProgram": (0.55, 0.32, 0.36, 0.68),  # 小程序结算环节转化偏低
    }

    fact_user_events = []
    eid = 1
    ev_start = datetime(2026, 9, 1)  # 聚焦近 3 个月（2026-09 至 2026-11）行为日志，体量适中查询极快
    ev_day_offsets = rng.integers(0, 91, size=n_sessions)

    for s_idx in range(n_sessions):
        uid = int(session_users[s_idx])
        plat = str(session_platforms[s_idx])
        sid = f"SES_{s_idx + 1:06d}"
        pid_ev = int(rng.integers(1, 151))
        base_t = ev_start + timedelta(
            days=int(ev_day_offsets[s_idx]),
            hours=int(rng.integers(8, 24)),
            minutes=int(rng.integers(0, 60)),
        )
        d_str = base_t.strftime("%Y-%m-%d")

        # 曝光 view
        fact_user_events.append((eid, uid, pid_ev, sid, base_t.strftime("%Y-%m-%d %H:%M:%S"), d_str, "view", plat))
        eid += 1

        r_click, r_cart, r_chk, r_pay = funnel_rates[plat]
        if rng.random() < r_click:
            t1 = base_t + timedelta(seconds=int(rng.integers(5, 45)))
            fact_user_events.append((eid, uid, pid_ev, sid, t1.strftime("%Y-%m-%d %H:%M:%S"), d_str, "click", plat))
            eid += 1
            if rng.random() < r_cart:
                t2 = t1 + timedelta(seconds=int(rng.integers(10, 90)))
                fact_user_events.append((eid, uid, pid_ev, sid, t2.strftime("%Y-%m-%d %H:%M:%S"), d_str, "add_to_cart", plat))
                eid += 1
                if rng.random() < r_chk:
                    t3 = t2 + timedelta(seconds=int(rng.integers(15, 120)))
                    fact_user_events.append((eid, uid, pid_ev, sid, t3.strftime("%Y-%m-%d %H:%M:%S"), d_str, "checkout", plat))
                    eid += 1
                    if rng.random() < r_pay:
                        t4 = t3 + timedelta(seconds=int(rng.integers(10, 80)))
                        fact_user_events.append((eid, uid, pid_ev, sid, t4.strftime("%Y-%m-%d %H:%M:%S"), d_str, "pay", plat))
                        eid += 1

    # ---------- 7, 8, 9. A/B 实验平台 3 张表（4 个经典统计诊断案例） ----------
    ab_experiments = [
        (
            "EXP_2026_01",
            "首页智能推荐排序算法 V2",
            "推荐算法团队",
            "2026-10-01",
            "2026-10-14",
            0.5,
            0.5,
            "gmv_per_user",
            "引入多目标重排模型优化首页信息流排序，预期显著提升人均消费额（gmv_per_user）。",
            "completed",
        ),
        (
            "EXP_2026_02",
            "新客首单满减弹窗交互改版",
            "增长产品团队",
            "2026-10-15",
            "2026-10-28",
            0.5,
            0.5,
            "conversion_flag",
            "简化领券弹窗步骤，预期提升新客首单支付转化率（conversion_flag）。",
            "completed",
        ),
        (
            "EXP_2026_03",
            "AI 智能客服主动挽留话术 V3",
            "客户体验团队",
            "2026-11-01",
            "2026-11-14",
            0.5,
            0.5,
            "satisfaction_score",
            "采用大模型动态生成安抚与补偿方案，预期显著提升售后满意度评分（satisfaction_score）。",
            "completed",
        ),
        (
            "EXP_2026_04",
            "商品详情页评价折叠样式优化",
            "交易体验团队",
            "2026-11-15",
            "2026-11-28",
            0.5,
            0.5,
            "watch_duration_sec",
            "折叠长尾差评并突出图文晒单，预期提升用户商详页停留时长（watch_duration_sec）。",
            "completed",
        ),
    ]

    ab_assignments = []
    ab_user_metrics = []
    aid = 1
    mid = 1

    # 实验 1: 严重右偏长尾分布 (Lognormal)，50:50 正常分流，实验组显著提升 ~13% -> 触发 Mann-Whitney U + Bootstrap
    exp1_users = rng.choice(user_ids, size=4000, replace=False)
    for idx, uid in enumerate(exp1_users):
        grp = "control" if idx < 2000 else "treatment"
        os_type = "iOS" if rng.random() < 0.48 else "Android"
        ts = (datetime(2026, 10, 1) + timedelta(hours=int(rng.integers(0, 300)))).strftime("%Y-%m-%d %H:%M:%S")
        ab_assignments.append((aid, "EXP_2026_01", int(uid), grp, ts, os_type))
        val = float(rng.lognormal(mean=4.20 if grp == "control" else 4.33, sigma=0.95))
        ab_user_metrics.append((mid, "EXP_2026_01", int(uid), grp, "gmv_per_user", round(val, 2)))
        aid += 1
        mid += 1

    # 实验 2: 典型 SRM 异常！Android 端实验组存在崩溃掉量，导致实际分流 2200 vs 1800 -> 触发 SRM 前置熔断拦截
    exp2_users = rng.choice(user_ids, size=4000, replace=False)
    for idx, uid in enumerate(exp2_users):
        if idx < 2200:
            grp = "control"
            os_type = "iOS" if rng.random() < 0.48 else "Android"
        else:
            grp = "treatment"
            # 实验组 Android 端发生严重崩溃丢失，导致 iOS 占比异常偏高
            os_type = "iOS" if rng.random() < 0.64 else "Android"
        ts = (datetime(2026, 10, 15) + timedelta(hours=int(rng.integers(0, 300)))).strftime("%Y-%m-%d %H:%M:%S")
        ab_assignments.append((aid, "EXP_2026_02", int(uid), grp, ts, os_type))
        # 由于高消费 iOS 用户在实验组占比偏高，制造辛普森悖论假象（表面转化率更高）
        p_conv = 0.24 if os_type == "iOS" else 0.14
        val = float(1 if rng.random() < p_conv else 0)
        ab_user_metrics.append((mid, "EXP_2026_02", int(uid), grp, "conversion_flag", val))
        aid += 1
        mid += 1

    # 实验 3: 正态但显著异方差 (Levene p < 0.001，均值与标准差位于量表内无截尾) -> 触发 Welch's t 检验
    exp3_users = rng.choice(user_ids, size=3600, replace=False)
    for idx, uid in enumerate(exp3_users):
        grp = "control" if idx < 1800 else "treatment"
        os_type = "iOS" if rng.random() < 0.50 else "Android"
        ts = (datetime(2026, 11, 1) + timedelta(hours=int(rng.integers(0, 300)))).strftime("%Y-%m-%d %H:%M:%S")
        ab_assignments.append((aid, "EXP_2026_03", int(uid), grp, ts, os_type))
        val = float(rng.normal(loc=72.0, scale=4.8) if grp == "control" else rng.normal(loc=75.2, scale=8.5))
        ab_user_metrics.append((mid, "EXP_2026_03", int(uid), grp, "satisfaction_score", round(val, 2)))
        aid += 1
        mid += 1

    # 实验 4: 正常分流、近似正态同方差，但无显著提升 (p > 0.3) -> 防止盲目全量上线
    exp4_users = rng.choice(user_ids, size=3600, replace=False)
    for idx, uid in enumerate(exp4_users):
        grp = "control" if idx < 1800 else "treatment"
        os_type = "iOS" if rng.random() < 0.49 else "Android"
        ts = (datetime(2026, 11, 15) + timedelta(hours=int(rng.integers(0, 300)))).strftime("%Y-%m-%d %H:%M:%S")
        ab_assignments.append((aid, "EXP_2026_04", int(uid), grp, ts, os_type))
        val = float(rng.normal(loc=142.0, scale=28.0) if grp == "control" else rng.normal(loc=142.6, scale=28.2))
        val = max(val, 5.0)
        ab_user_metrics.append((mid, "EXP_2026_04", int(uid), grp, "watch_duration_sec", round(val, 2)))
        aid += 1
        mid += 1

    return {
        "dim_users": dim_users,
        "dim_products": dim_products,
        "dim_campaigns": dim_campaigns,
        "fact_orders": fact_orders,
        "fact_order_items": fact_order_items,
        "fact_user_events": fact_user_events,
        "ab_experiments": ab_experiments,
        "ab_assignments": ab_assignments,
        "ab_user_metrics": ab_user_metrics,
    }


# ==================== 3. 写入 SQLite / MySQL 8.0 ====================

INSERT_SQL_TEMPLATES = {
    "dim_users": "INSERT INTO dim_users VALUES ({ph})",
    "dim_products": "INSERT INTO dim_products VALUES ({ph})",
    "dim_campaigns": "INSERT INTO dim_campaigns VALUES ({ph})",
    "fact_orders": "INSERT INTO fact_orders VALUES ({ph})",
    "fact_order_items": "INSERT INTO fact_order_items VALUES ({ph})",
    "fact_user_events": "INSERT INTO fact_user_events VALUES ({ph})",
    "ab_experiments": "INSERT INTO ab_experiments VALUES ({ph})",
    "ab_assignments": "INSERT INTO ab_assignments VALUES ({ph})",
    "ab_user_metrics": "INSERT INTO ab_user_metrics VALUES ({ph})",
}


def init_sqlite(datasets: Dict[str, List[Tuple[Any, ...]]], db_path: Path) -> None:
    """将全量数据批量写入 SQLite 数据库"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("PRAGMA synchronous = OFF")
    cur.execute("PRAGMA journal_mode = MEMORY")

    for ddl in get_ddl_statements("sqlite"):
        cur.execute(ddl)

    total_rows = 0
    for table_name, rows in datasets.items():
        if not rows:
            continue
        ph = ", ".join(["?"] * len(rows[0]))
        sql = INSERT_SQL_TEMPLATES[table_name].format(ph=ph)
        cur.executemany(sql, rows)
        total_rows += len(rows)
        print(f"  [SQLite] {table_name:<18} 写入 {len(rows):>7,} 行")

    conn.commit()
    conn.close()
    print(f"[成功] SQLite 企业级数仓构建完成: {db_path}（总行数: {total_rows:,}）")


def init_mysql(
    datasets: Dict[str, List[Tuple[Any, ...]]],
    host: str,
    port: int,
    user: str,
    password: str,
    database: str,
) -> None:
    """将全量数据批量写入本地 MySQL 8.0 数据库"""
    import pymysql

    # 先创建数据库（如不存在）
    conn_init = pymysql.connect(host=host, port=port, user=user, password=password, charset="utf8mb4")
    with conn_init.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{database}` DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    conn_init.commit()
    conn_init.close()

    conn = pymysql.connect(host=host, port=port, user=user, password=password, database=database, charset="utf8mb4")
    cur = conn.cursor()

    for ddl in get_ddl_statements("mysql"):
        cur.execute(ddl)

    total_rows = 0
    batch_size = 5000
    for table_name, rows in datasets.items():
        if not rows:
            continue
        ph = ", ".join(["%s"] * len(rows[0]))
        sql = INSERT_SQL_TEMPLATES[table_name].format(ph=ph)
        for i in range(0, len(rows), batch_size):
            cur.executemany(sql, rows[i : i + batch_size])
        total_rows += len(rows)
        print(f"  [MySQL ] {table_name:<18} 写入 {len(rows):>7,} 行")

    conn.commit()
    conn.close()
    print(f"[成功] MySQL 8.0 企业级数仓构建完成: {host}:{port}/{database}（总行数: {total_rows:,}）")


def main():
    parser = argparse.ArgumentParser(description="初始化 ChatBI-Agent 企业级多表数仓")
    parser.add_argument("--db", choices=["sqlite", "mysql", "both"], default="sqlite", help="目标数据库类型")
    parser.add_argument("--sqlite-path", default=str(PROJECT_ROOT / "data" / "chatbi_enterprise.db"))
    parser.add_argument("--mysql-host", default=os.getenv("MYSQL_HOST", "127.0.0.1"))
    parser.add_argument("--mysql-port", type=int, default=int(os.getenv("MYSQL_PORT", "3306")))
    parser.add_argument("--mysql-user", default=os.getenv("MYSQL_USER", "root"))
    parser.add_argument("--mysql-password", default=os.getenv("MYSQL_PASSWORD", ""))
    parser.add_argument("--mysql-database", default=os.getenv("MYSQL_DATABASE", "chatbi_enterprise"))
    args = parser.parse_args()

    t0 = time.time()
    print("正在生成 9 张企业级高仿真业务表数据（随机种子=42）...")
    datasets = generate_all_datasets(seed=42)
    print(f"内存数据生成完成，耗时 {time.time() - t0:.2f}s")

    if args.db in ("sqlite", "both"):
        init_sqlite(datasets, Path(args.sqlite_path))

    if args.db in ("mysql", "both"):
        init_mysql(
            datasets,
            host=args.mysql_host,
            port=args.mysql_port,
            user=args.mysql_user,
            password=args.mysql_password,
            database=args.mysql_database,
        )

    print(f"全部初始化流程完成，总耗时 {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
