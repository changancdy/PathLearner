# -*- coding: utf-8 -*-
"""
learn_costs.py —— 模块二：学习每条边的通行时间成本

输入 build_graph.py 生成的 graph.pkl 与同一份训练 routes.csv。
图中 weight 永远保留为几何距离（米），新增 cost 为预测时间（秒）。
测试集按 OD 划分，避免同一 OD 的备选路线同时进入训练和测试。

依赖：pandas numpy scipy networkx scikit-learn
运行顺序：先 build_graph.py，再本模块，最后 query_route.py。
"""

from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from build_graph import (
    absolute_path, cluster_nodes, flatten_paths, load_route_paths, to_xy,
)


# ============================ 配置区 ============================
BASE_DIR = Path(r"C:\Users\chang\Desktop\project\MathProject\campus_router")

CONFIG = {
    "train_csv": BASE_DIR / "data" / r"C:\\Users\\chang\\Desktop\\project\\MathProject\\2000份样本\\routes.csv",
    "graph_pkl": BASE_DIR / "output" / r"C:\\Users\\chang\\Desktop\\project\\MathProject\\campus_router\\output\\graph.pkl",
    "output_dir": BASE_DIR / "output_ml",

    # 按 OD 留出测试集，而不是按备选路线随机拆分
    "test_ratio": 0.2,
    "random_seed": 42,
    "walk_speed": 1.25,
    "min_samples_per_edge": 1,
    "min_edge_cost": 0.01,       # 防止回归模型输出非正边权

    # 最终写入 graph_ml.pkl 的模型，可改为“线性回归”或“决策树”
    "output_model": "随机森林",
    "decision_tree_params": {"max_depth": 6, "random_state": 42},
    "random_forest_params": {
        "n_estimators": 300, "random_state": 42, "n_jobs": -1,
    },
}
# ===============================================================

FEATURE_NAMES = [
    "length_m", "dir_x", "dir_y", "mid_x", "mid_y", "n_pass",
]


def load_graph(graph_pkl):
    graph_pkl = absolute_path(graph_pkl, "graph_pkl")
    with graph_pkl.open("rb") as f:
        payload = pickle.load(f)
    required = {"G", "ref_lon", "ref_lat", "nodes_xy", "edges",
                "cluster_config", "format_version"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"图文件缺少字段：{sorted(missing)}；请用新版建图模块重新生成")
    if payload["format_version"] != 3:
        raise ValueError("图文件版本不匹配，请用新版 build_graph.py 重新生成")
    return payload


def edge_features(u, v, G, nodes_xy):
    """只使用可迁移的几何和覆盖特征；坐标为相对于参考点的米。"""
    a, b = nodes_xy[u], nodes_xy[v]
    delta = b - a
    length = float(np.linalg.norm(delta))
    midpoint = (a + b) / 2.0
    return [
        length, delta[0] / (length + 1e-12), delta[1] / (length + 1e-12),
        midpoint[0], midpoint[1], G[u][v]["count"],
    ]


def reconstruct_trips(records, payload):
    """重放建图聚类并校验节点，返回轨迹的边序列、长度、时间与 OD。"""
    G = payload["G"]
    nodes_xy = payload["nodes_xy"]
    cc = payload["cluster_config"]
    all_lonlat, offsets = flatten_paths(records)
    xy = to_xy(all_lonlat, payload["ref_lon"], payload["ref_lat"])
    labels, centroids = cluster_nodes(
        xy, merge_r=cc["merge_r"], max_span=cc["max_span"],
        block=cc["cluster_block"])
    if (len(centroids) != len(nodes_xy) or
            not np.allclose(centroids, nodes_xy, rtol=0, atol=1e-6)):
        raise ValueError(
            "重放聚类结果与 graph.pkl 不一致。学习模块必须使用建图时的同一份 "
            "train_csv，且不能修改图文件中保存的聚类参数。")

    trips = []
    for rec_id, rec in enumerate(records):
        start, stop = offsets[rec_id], offsets[rec_id + 1]
        pts, lab = xy[start:stop], labels[start:stop]
        edge_ids, lengths = [], []
        for k in range(len(pts) - 1):
            length = float(np.linalg.norm(pts[k + 1] - pts[k]))
            if length > cc["max_seg"] or lab[k] == lab[k + 1]:
                continue
            u, v = sorted((int(lab[k]), int(lab[k + 1])))
            if not G.has_edge(u, v):
                continue
            edge_ids.append((u, v))
            lengths.append(length)
        if edge_ids and sum(lengths) > 0 and rec["dur"] > 0:
            trips.append({
                "od_id": rec["od_id"], "edges": edge_ids,
                "lengths": np.asarray(lengths), "dur": float(rec["dur"]),
            })
    if not trips:
        raise ValueError("没有可用于学习成本的轨迹")
    return trips


def split_od(trips, test_ratio, seed):
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio 必须位于 (0,1)")
    od_ids = np.array(sorted({t["od_id"] for t in trips}))
    if len(od_ids) < 2:
        raise ValueError("至少需要两个 OD 才能划分训练集和测试集")
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(od_ids)
    n_test = min(len(od_ids) - 1, max(1, int(len(od_ids) * test_ratio)))
    test_ods = set(map(int, shuffled[:n_test]))
    train = [t for t in trips if t["od_id"] not in test_ods]
    test = [t for t in trips if t["od_id"] in test_ods]
    return train, test


def collect_edge_samples(train_trips, min_samples):
    """将每条轨迹自己的 dur 按几何长度占比分摊到沿途边。"""
    samples = {}
    for trip in train_trips:
        total_length = float(trip["lengths"].sum())
        for edge, length in zip(trip["edges"], trip["lengths"]):
            samples.setdefault(edge, []).append(
                trip["dur"] * float(length) / total_length)
    return {edge: values for edge, values in samples.items()
            if len(values) >= min_samples}


def predict_trip(model, trip, G, nodes_xy, min_cost):
    x = np.asarray([
        edge_features(u, v, G, nodes_xy) for u, v in trip["edges"]
    ])
    prediction = np.maximum(model.predict(x), min_cost)
    return float(prediction.sum())


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    absolute = np.abs(y_true - y_pred)
    return {
        "n": int(len(y_true)), "mae_s": float(absolute.mean()),
        "mape": float(np.mean(absolute / y_true)),
        "rmse_s": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
    }


def main(config=None):
    cfg = dict(CONFIG if config is None else config)
    train_csv = absolute_path(cfg["train_csv"], "train_csv")
    graph_pkl = absolute_path(cfg["graph_pkl"], "graph_pkl")
    output_dir = absolute_path(cfg["output_dir"], "output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = load_graph(graph_pkl)
    G, nodes_xy = payload["G"], payload["nodes_xy"]
    _, records = load_route_paths(train_csv)
    trips = reconstruct_trips(records, payload)
    train_trips, test_trips = split_od(
        trips, float(cfg["test_ratio"]), int(cfg["random_seed"]))
    print(f"轨迹 {len(trips)} 条：训练 {len(train_trips)} / 测试 {len(test_trips)}")

    samples = collect_edge_samples(
        train_trips, min_samples=int(cfg["min_samples_per_edge"]))
    edges_kept = sorted(samples)
    if not edges_kept:
        raise ValueError("训练集没有任何满足 min_samples_per_edge 的边")
    x_train = np.asarray([
        edge_features(u, v, G, nodes_xy) for u, v in edges_kept
    ])
    y_train = np.asarray([np.median(samples[e]) for e in edges_kept])
    print(f"有训练标签的边：{len(edges_kept)} 条")

    models = {
        "线性回归": LinearRegression(),
        "决策树": DecisionTreeRegressor(**cfg["decision_tree_params"]),
        "随机森林": RandomForestRegressor(**cfg["random_forest_params"]),
    }
    min_cost = float(cfg["min_edge_cost"])
    walk_speed = float(cfg["walk_speed"])
    metrics = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        predicted = [predict_trip(model, t, G, nodes_xy, min_cost)
                     for t in test_trips]
        metrics[name] = regression_metrics(
            [t["dur"] for t in test_trips], predicted)

    baseline = [float(t["lengths"].sum()) / walk_speed for t in test_trips]
    metrics["基线_固定速度"] = regression_metrics(
        [t["dur"] for t in test_trips], baseline)
    for name, values in metrics.items():
        print(f"{name:<12} MAE={values['mae_s']:8.1f} 秒，"
              f"MAPE={values['mape'] * 100:6.1f}%，n={values['n']}")

    output_model = cfg["output_model"]
    if output_model not in models:
        raise ValueError(f"未知 output_model：{output_model}")
    fitted = models[output_model]

    # 一次性预测全图边成本；weight 保持几何距离，不做单位混用。
    all_edges = sorted(G.edges())
    x_all = np.asarray([
        edge_features(u, v, G, nodes_xy) for u, v in all_edges
    ])
    all_costs = np.maximum(fitted.predict(x_all), min_cost)
    for (u, v), cost in zip(all_edges, all_costs):
        G[u][v]["cost"] = float(cost)

    payload["edges"] = np.asarray(list(G.edges()), dtype=np.int32)
    payload["walk_speed"] = walk_speed
    payload["cost_model"] = output_model
    payload["cost_unit"] = "second"
    payload["distance_unit"] = "meter"
    payload["training_metrics"] = metrics
    output_pkl = output_dir / "graph_ml.pkl"
    with output_pkl.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if hasattr(fitted, "feature_importances_"):
        importance = pd.Series(fitted.feature_importances_, index=FEATURE_NAMES)
        importance.sort_values(ascending=False).to_csv(
            output_dir / "feature_importance.csv", encoding="utf-8-sig",
            header=["importance"])
        print("特征重要性（%）：")
        print((importance.sort_values(ascending=False) * 100).round(1).to_string())
    print(f"已保存：{output_pkl}")
    print("说明：weight=米，cost=秒；查询模块会分别累计，不再相互换算混用。")
    return output_pkl


if __name__ == "__main__":
    main()
