# -*- coding: utf-8 -*-
"""
build_graph.py —— 模块一：从高德步行路径样本重建校园路网

公共功能同时供 learn_costs.py、query_route.py 使用：
    1. 固定参考点的局部平面投影（全程序唯一坐标体系）
    2. 路径样本读取、节点聚类、路网构建
    3. 点吸附、单段最短路（距离与时间分别累计）

迁移到其他地区时，通常只需修改 CONFIG，不必修改算法。
依赖：pandas numpy scipy networkx matplotlib
"""

from pathlib import Path
import json
import pickle
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd


# ============================ 配置区 ============================
# 所有外部文件均使用绝对路径；Windows 示例保留 r 前缀防止反斜杠转义。
BASE_DIR = Path(r"C:\Users\chang\Desktop\project\MathProject\campus_router")

CONFIG = {
    # 输入：必须含 o_lon,o_lat,d_lon,d_lat,paths_json；训练集应参与建图。
    "train_csv": BASE_DIR / "data" / r"C:\\Users\\chang\\Desktop\\project\\MathProject\\2000份样本\\routes.csv",
    # 独立测试 OD；None 表示从训练集抽样，仅用于检查拟合优度。
    "test_csv": None,
    "output_dir": BASE_DIR / "output",

    # 节点聚类
    "cell": 5.0,             # 保留在图元信息中，便于统一实验配置
    "merge_r": 5.0,          # 两点小于该距离才可能合并，单位米
    "max_span": 40.0,         # 簇直径上限，防止链式合并，单位米
    "cluster_block": 200.0,   # KDTree 分块边长，单位米

    # 建边与过滤
    "min_count": 1,           # 路段至少被多少条轨迹覆盖才保留
    "max_seg": 10000.0,       # 抽稀跳跃阈值；默认基本不限，按地区道路密度调低

    # 校验与输出
    "validate_n": 50,
    "random_seed": 42,
    "walk_speed": 1.25,       # 无学习成本时的步行速度，米/秒
    "draw_network": True,
}
# ===============================================================

R_EARTH = 6371000.0
FORMAT_VERSION = 3


def absolute_path(value, label):
    """检查并返回绝对路径；None 原样返回。"""
    if value is None:
        return None
    p = Path(value).expanduser()
    if not p.is_absolute():
        raise ValueError(f"{label} 必须是绝对路径，当前为：{p}")
    return p


def to_xy(points, ref_lon, ref_lat):
    """经纬度 -> 以参考点为原点的局部平面坐标（米）。

    所有模块必须共用本函数及同一组 ref_lon/ref_lat。
    适用于校园、城区等小范围，不用于跨洲或跨日期变更线计算。
    """
    arr = np.asarray(points, dtype=float).reshape(-1, 2)
    kx = R_EARTH * np.cos(np.radians(ref_lat))
    x = np.radians(arr[:, 0] - ref_lon) * kx
    y = np.radians(arr[:, 1] - ref_lat) * R_EARTH
    return np.column_stack([x, y])


def to_lonlat(xy, ref_lon, ref_lat):
    """局部平面坐标（米）-> 经纬度，与 to_xy 互逆。"""
    arr = np.asarray(xy, dtype=float).reshape(-1, 2)
    kx = R_EARTH * np.cos(np.radians(ref_lat))
    lon = ref_lon + np.degrees(arr[:, 0] / kx)
    lat = ref_lat + np.degrees(arr[:, 1] / R_EARTH)
    return np.column_stack([lon, lat])


def load_route_paths(csv_path):
    """读取路径表，返回 (原始 DataFrame, 逐备选路径记录列表)。

    每条记录保留自己的 dist/dur，不能把同一 OD 第一条路线的时间
    错配给其他备选路线。od_id 用于后续按 OD 划分训练集和测试集。
    """
    csv_path = absolute_path(csv_path, "csv_path")
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    required = {"o_lon", "o_lat", "d_lon", "d_lat", "paths_json"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} 缺少字段：{sorted(missing)}")

    records = []
    for od_id, row in enumerate(df.itertuples(index=False)):
        try:
            alternatives = json.loads(row.paths_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"第 {od_id + 2} 行 paths_json 无法解析") from exc
        if not isinstance(alternatives, list):
            raise ValueError(f"第 {od_id + 2} 行 paths_json 不是列表")

        for alt_id, path in enumerate(alternatives):
            polyline = path.get("polyline", "")
            if not polyline:
                continue
            try:
                pts = [tuple(map(float, item.split(",")))
                       for item in polyline.split(";") if item]
                pts = np.asarray(pts, dtype=float).reshape(-1, 2)
                if not np.isfinite(pts).all():
                    raise ValueError("含非有限坐标")
                dist = float(path["dist"])
                dur = float(path["dur"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"第 {od_id + 2} 行第 {alt_id + 1} 条备选路径字段异常"
                ) from exc

            # 删除相邻重复点；顺序必须保持不变。
            if len(pts):
                keep = np.ones(len(pts), dtype=bool)
                keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
                pts = pts[keep]
            if len(pts) < 2:
                continue
            records.append({
                "od_id": od_id,
                "alt_id": alt_id,
                "points": pts,
                "dist": dist,
                "dur": dur,
            })
    if not records:
        raise ValueError("没有读取到含有效 polyline 的路径")
    return df, records


class DSU:
    """并查集，仅供固定半径聚类使用。"""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x


def cluster_nodes(xy, merge_r, max_span, block=200.0):
    """分块 KDTree + 并查集 + 簇直径上限；返回 labels, centroids。"""
    from scipy.spatial import cKDTree

    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    if n == 0:
        raise ValueError("聚类输入为空")
    dsu = DSU(n)
    # bbox 只信任簇根节点；记录 xmin,ymin,xmax,ymax。
    bbox = [[p[0], p[1], p[0], p[1]] for p in xy]
    max_span2 = max_span * max_span

    def try_union(a, b):
        ra, rb = dsu.find(a), dsu.find(b)
        if ra == rb:
            return
        ba, bb = bbox[ra], bbox[rb]
        merged = [min(ba[0], bb[0]), min(ba[1], bb[1]),
                  max(ba[2], bb[2]), max(ba[3], bb[3])]
        if ((merged[2] - merged[0]) ** 2 +
                (merged[3] - merged[1]) ** 2) > max_span2:
            return
        dsu.parent[ra] = rb
        bbox[rb] = merged

    pad = merge_r
    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    for bx in np.arange(xmin, xmax + block, block):
        for by in np.arange(ymin, ymax + block, block):
            mask = ((xy[:, 0] >= bx - pad) & (xy[:, 0] < bx + block + pad) &
                    (xy[:, 1] >= by - pad) & (xy[:, 1] < by + block + pad))
            idx = np.flatnonzero(mask)
            if len(idx) < 2:
                continue
            for a, b in cKDTree(xy[idx]).query_pairs(r=merge_r):
                try_union(int(idx[a]), int(idx[b]))

    roots, labels = {}, np.empty(n, dtype=np.int32)
    for i in range(n):
        root = dsu.find(i)
        if root not in roots:
            roots[root] = len(roots)
        labels[i] = roots[root]

    m = len(roots)
    counts = np.bincount(labels, minlength=m)
    sx = np.bincount(labels, weights=xy[:, 0], minlength=m)
    sy = np.bincount(labels, weights=xy[:, 1], minlength=m)
    centroids = np.column_stack([sx / counts, sy / counts])
    return labels, centroids


def flatten_paths(records):
    """展开记录坐标，并保留每条记录在总数组中的切片位置。"""
    sizes = [len(rec["points"]) for rec in records]
    all_lonlat = np.vstack([rec["points"] for rec in records])
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    return all_lonlat, offsets


def build_edge_stats(records, xy, labels, offsets, max_seg):
    """由相邻轨迹点建边，返回 {(u,v): {count,len_sum}} 与跳跃数。"""
    stats, skipped = {}, 0
    for rec_id, rec in enumerate(records):
        start, stop = offsets[rec_id], offsets[rec_id + 1]
        pts, lab = xy[start:stop], labels[start:stop]
        for k in range(len(pts) - 1):
            length = float(np.linalg.norm(pts[k + 1] - pts[k]))
            if length > max_seg:
                skipped += 1
                continue
            u, v = int(lab[k]), int(lab[k + 1])
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            item = stats.setdefault(key, {"count": 0, "len_sum": 0.0})
            item["count"] += 1
            item["len_sum"] += length
    return stats, skipped


def make_graph(centroids, stats, min_count):
    """创建无向图；weight 永远表示几何距离（米）。"""
    G = nx.Graph()
    for node_id, (x, y) in enumerate(centroids):
        G.add_node(node_id, x=float(x), y=float(y))
    for (u, v), item in stats.items():
        if item["count"] < min_count:
            continue
        length = float(np.linalg.norm(centroids[u] - centroids[v]))
        if length <= 1e-9:
            continue
        G.add_edge(u, v, weight=length, count=int(item["count"]))
    if not G.edges:
        raise ValueError("过滤后没有任何有效边，请检查 max_seg/min_count")
    return G


@dataclass(frozen=True)
class SnapResult:
    distance_m: float
    u: int
    v: int
    t: float
    point_xy: np.ndarray


def snap_to_edge(p_xy, nodes_xy, edge_arr):
    """向量化投影到最近边；t=0 对应 u，t=1 对应 v。"""
    p = np.asarray(p_xy, dtype=float)
    eu = edge_arr[:, 0].astype(int)
    ev = edge_arr[:, 1].astype(int)
    a, b = nodes_xy[eu], nodes_xy[ev]
    ab = b - a
    denominator = np.einsum("ij,ij->i", ab, ab)
    numerator = np.einsum("ij,ij->i", p - a, ab)
    t = np.divide(numerator, denominator,
                  out=np.zeros_like(numerator), where=denominator > 0)
    t = np.clip(t, 0.0, 1.0)
    projections = a + t[:, None] * ab
    distances2 = np.einsum("ij,ij->i", p - projections, p - projections)
    k = int(np.argmin(distances2))
    return SnapResult(float(np.sqrt(distances2[k])), int(eu[k]), int(ev[k]),
                      float(t[k]), projections[k])


def _edge_metrics(data, use_cost, walk_speed):
    """统一返回 (几何距离米, 通行时间秒, 最短路权重秒)。"""
    distance = float(data["weight"])
    if distance < 0 or not np.isfinite(distance):
        raise ValueError("图中存在非法几何边权")
    if use_cost and "cost" in data:
        time_s = float(data["cost"])
    else:
        time_s = distance / walk_speed
    if time_s < 0 or not np.isfinite(time_s):
        raise ValueError("图中存在非法时间成本")
    return distance, time_s, time_s


def route_between(G, nodes_xy, edge_arr, ref_lon, ref_lat,
                  origin, destination, use_cost=False, walk_speed=1.25,
                  banned_edges=None):
    """单段最短路：先按时间选路，再分别累计距离与时间。

    - 原始边 weight 始终是米；cost 若存在则是秒。
    - 虚拟节点代表道路投影点，另加查询点到投影点的直线接入距离。
    - 临时拆边后删除原边，避免经由原边产生折返或重复计数。
    - banned_edges 用于查询备选路线，元素为排序后的 (u,v)。
    """
    banned = {tuple(sorted(map(int, edge))) for edge in (banned_edges or [])}
    o_xy = to_xy([origin], ref_lon, ref_lat)[0]
    d_xy = to_xy([destination], ref_lon, ref_lat)[0]
    osnap = snap_to_edge(o_xy, nodes_xy, edge_arr)
    dsnap = snap_to_edge(d_xy, nodes_xy, edge_arr)

    H = G.copy()
    H.remove_edges_from(banned)
    for a, b, data in H.edges(data=True):
        distance, time_s, route_weight = _edge_metrics(
            data, use_cost=use_cost, walk_speed=walk_speed)
        data["distance"] = distance
        data["time"] = time_s
        data["route_weight"] = route_weight

    def connect_virtual(name, snap):
        edge = tuple(sorted((snap.u, snap.v)))
        if edge in banned:
            return
        original = G[snap.u][snap.v]
        distance, time_s, _ = _edge_metrics(
            original, use_cost=use_cost, walk_speed=walk_speed)
        # 原边稍后统一删除；这里只保留投影点到两个端点的部分。
        for endpoint, fraction in ((snap.u, snap.t), (snap.v, 1.0 - snap.t)):
            part_d, part_t = fraction * distance, fraction * time_s
            H.add_edge(name, endpoint, distance=part_d,
                       time=part_t, route_weight=part_t)

    connect_virtual("O", osnap)
    connect_virtual("D", dsnap)
    H.remove_edges_from([tuple(sorted((osnap.u, osnap.v))),
                         tuple(sorted((dsnap.u, dsnap.v)))])

    # 起终点在同一条边上时，允许不经过路口直接沿该边通行。
    if (osnap.u, osnap.v) == (dsnap.u, dsnap.v):
        edge = tuple(sorted((osnap.u, osnap.v)))
        if edge not in banned:
            original = G[osnap.u][osnap.v]
            distance, time_s, _ = _edge_metrics(
                original, use_cost=use_cost, walk_speed=walk_speed)
            fraction = abs(osnap.t - dsnap.t)
            H.add_edge("O", "D", distance=fraction * distance,
                       time=fraction * time_s, route_weight=fraction * time_s)

    try:
        path = nx.shortest_path(H, "O", "D", weight="route_weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound) as exc:
        raise nx.NetworkXNoPath(
            f"吸附后边 ({osnap.u},{osnap.v}) 与 ({dsnap.u},{dsnap.v}) 不连通"
        ) from exc

    network_distance = sum(H[a][b]["distance"] for a, b in zip(path, path[1:]))
    network_time = sum(H[a][b]["time"] for a, b in zip(path, path[1:]))
    access_distance = osnap.distance_m + dsnap.distance_m
    access_time = access_distance / walk_speed
    real_edges = [tuple(sorted((int(a), int(b))))
                  for a, b in zip(path, path[1:])
                  if isinstance(a, (int, np.integer)) and
                  isinstance(b, (int, np.integer))]
    return {
        "distance_m": float(network_distance + access_distance),
        "network_distance_m": float(network_distance),
        "access_distance_m": float(access_distance),
        "time_s": float(network_time + access_time),
        "network_time_s": float(network_time),
        "path": path,
        "real_edges": real_edges,
        "n_hops": max(0, len(path) - 2),
        "origin_snap": osnap,
        "destination_snap": dsnap,
    }


def validate_graph(G, nodes_xy, edge_arr, ref_lon, ref_lat, test_csv,
                   n, seed, walk_speed):
    """对比图上几何最短路和高德首条路径 dist，返回明细及汇总。"""
    test_csv = absolute_path(test_csv, "test_csv")
    df = pd.read_csv(test_csv, encoding="utf-8-sig")
    rng = np.random.RandomState(seed)
    chosen = rng.choice(len(df), size=min(n, len(df)), replace=False)
    details = []
    for i in chosen:
        row = df.iloc[int(i)]
        try:
            observed = float(json.loads(row["paths_json"])[0]["dist"])
            if observed <= 0:
                continue
            result = route_between(
                G, nodes_xy, edge_arr, ref_lon, ref_lat,
                (row["o_lon"], row["o_lat"]), (row["d_lon"], row["d_lat"]),
                use_cost=False, walk_speed=walk_speed)
            predicted = result["distance_m"]
            details.append({
                "row_id": int(i), "observed_m": observed,
                "predicted_m": predicted,
                "relative_error": abs(predicted - observed) / observed,
                "status": "ok",
            })
        except (nx.NetworkXNoPath, KeyError, ValueError, json.JSONDecodeError) as exc:
            details.append({"row_id": int(i), "status": str(exc)})
    ok = [x for x in details if x["status"] == "ok"]
    errors = np.array([x["relative_error"] for x in ok])
    summary = {"n_requested": len(chosen), "n_valid": len(ok)}
    if len(errors):
        summary.update({
            "mape": float(errors.mean()),
            "median_ape": float(np.median(errors)),
            "max_ape": float(errors.max()),
        })
    return details, summary


def draw_network(G, ref_lon, ref_lat, output_png):
    """将路网绘制在经纬度坐标中，线宽表示轨迹覆盖次数。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = np.array([data["count"] for _, _, data in G.edges(data=True)])
    widths = 0.5 + 3.0 * (counts - counts.min()) / max(1.0, np.ptp(counts))
    fig, ax = plt.subplots(figsize=(10, 10))
    for (u, v), width in zip(G.edges(), widths):
        xy = np.array([[G.nodes[u]["x"], G.nodes[u]["y"]],
                       [G.nodes[v]["x"], G.nodes[v]["y"]]])
        lonlat = to_lonlat(xy, ref_lon, ref_lat)
        ax.plot(lonlat[:, 0], lonlat[:, 1], "b-",
                linewidth=width, alpha=0.6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("Learned road network")
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(config=None):
    cfg = dict(CONFIG if config is None else config)
    train_csv = absolute_path(cfg["train_csv"], "train_csv")
    test_csv = absolute_path(cfg["test_csv"], "test_csv")
    output_dir = absolute_path(cfg["output_dir"], "output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)

    _, records = load_route_paths(train_csv)
    all_lonlat, offsets = flatten_paths(records)
    ref_lon, ref_lat = map(float, all_lonlat.mean(axis=0))
    xy = to_xy(all_lonlat, ref_lon, ref_lat)
    print(f"路径 {len(records)} 条，坐标点 {len(xy)} 个")
    print(f"投影参考点：{ref_lon:.9f},{ref_lat:.9f}")

    labels, centroids = cluster_nodes(
        xy, merge_r=float(cfg["merge_r"]), max_span=float(cfg["max_span"]),
        block=float(cfg["cluster_block"]))
    print(f"聚类后节点 {len(centroids)} 个")

    stats, skipped = build_edge_stats(
        records, xy, labels, offsets, max_seg=float(cfg["max_seg"]))
    G = make_graph(centroids, stats, min_count=int(cfg["min_count"]))
    edges = np.asarray(list(G.edges()), dtype=np.int32)
    print(f"原始边 {len(stats)} 条，跳过抽稀跳跃 {skipped} 段")
    print(f"成图：{G.number_of_nodes()} 节点 / {G.number_of_edges()} 边，"
          f"路网总长 {sum(d['weight'] for _, _, d in G.edges(data=True)) / 1000:.2f} km")

    cluster_config = {
        "cell": float(cfg["cell"]), "merge_r": float(cfg["merge_r"]),
        "max_span": float(cfg["max_span"]),
        "cluster_block": float(cfg["cluster_block"]),
        "max_seg": float(cfg["max_seg"]),
        "min_count": int(cfg["min_count"]),
    }
    payload = {
        "format_version": FORMAT_VERSION, "G": G,
        "ref_lon": ref_lon, "ref_lat": ref_lat,
        "nodes_xy": centroids, "edges": edges,
        "cluster_config": cluster_config,
        "walk_speed": float(cfg["walk_speed"]),
        "train_csv": str(train_csv),
    }
    graph_path = output_dir / "graph.pkl"
    with graph_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    lonlat = to_lonlat(centroids, ref_lon, ref_lat)
    pd.DataFrame({
        "node_id": range(len(centroids)),
        "lon": lonlat[:, 0], "lat": lonlat[:, 1],
        "x": centroids[:, 0], "y": centroids[:, 1],
        "size": np.bincount(labels, minlength=len(centroids)),
        "in_graph": np.isin(np.arange(len(centroids)), np.unique(edges)),
    }).to_csv(output_dir / "nodes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([
        {"u": u, "v": v, "length_m": data["weight"], "n_pass": data["count"]}
        for u, v, data in G.edges(data=True)
    ]).to_csv(output_dir / "edges.csv", index=False, encoding="utf-8-sig")

    actual_test = test_csv or train_csv
    details, summary = validate_graph(
        G, centroids, edges, ref_lon, ref_lat, actual_test,
        n=int(cfg["validate_n"]), seed=int(cfg["random_seed"]),
        walk_speed=float(cfg["walk_speed"]))
    pd.DataFrame(details).to_csv(output_dir / "validation.csv",
                                 index=False, encoding="utf-8-sig")
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if test_csv is None:
        print("警告：当前使用训练 OD 自校验，仅表示拟合优度，不是独立泛化误差。")
    if summary.get("n_valid"):
        print(f"校验 {summary['n_valid']} 对 OD："
              f"MAPE={summary['mape'] * 100:.1f}%，"
              f"中位数={summary['median_ape'] * 100:.1f}%，"
              f"最大={summary['max_ape'] * 100:.1f}%")

    if cfg["draw_network"]:
        draw_network(G, ref_lon, ref_lat, output_dir / "network.png")
    print(f"图文件已保存：{graph_path}")
    return graph_path


if __name__ == "__main__":
    main()
