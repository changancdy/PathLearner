# -*- coding: utf-8 -*-
"""
query_route.py —— 模块三：任意两点或多途经点查询与结果输出

可读取普通 graph.pkl（固定步行速度）或 graph_ml.pkl（学习时间成本）。
输出距离始终为米，时间始终为秒；最短路按时间选择，距离沿同一路径累计。

用法：
    1. 修改 CONFIG 后运行 python query_route.py
    2. 或命令行：python query_route.py 经度,纬度 经度,纬度 ...
依赖：numpy networkx
"""

from pathlib import Path
import csv
import json
import pickle
import sys

import networkx as nx
import numpy as np

from build_graph import absolute_path, route_between, to_lonlat, to_xy


# ============================ 配置区 ============================
BASE_DIR = Path(r"C:\Users\chang\Desktop\project\MathProject\campus_router")

CONFIG = {
    "graph_pkl": BASE_DIR / "output_ml" / r"C:\Users\chang\Desktop\project\MathProject\campus_router\output_ml\graph_ml.pkl",
    "poi_csv": BASE_DIR / "data" / r"C:\Users\chang\Desktop\project\MathProject\课题二，机器学习\川师大教学楼坐标_修正版.csv",
    "output_json": BASE_DIR / "query_output" / "route_result.json",

    # 二选一：query_points 优先；都为 None 时读取命令行坐标。
    "query_names": ["图书馆", "小北门"],
    "query_points": None,  # 例：[(104.120122,30.609422), (104.123427,30.613835)]

    # True 且图中存在 cost 时按学习时间选路；否则按几何距离/固定速度。
    "use_learned_cost": True,
    "walk_speed": 1.25,
    "print_snap_diagnostic": True,

    # 仅两点查询生成备选路线；多途经点不展开，避免拼接语义不清。
    "alternative_max": 3,       # 含最优路线；1 表示关闭备选路线
    "alternative_tolerance": 0.12,
    "alternative_overlap": 0.70,
    "alternative_rounds": 6,
}
# ===============================================================


def load_graph(graph_pkl):
    graph_pkl = absolute_path(graph_pkl, "graph_pkl")
    with graph_pkl.open("rb") as f:
        payload = pickle.load(f)
    required = {"G", "ref_lon", "ref_lat", "nodes_xy", "edges", "format_version"}
    missing = required - set(payload)
    if missing or payload["format_version"] != 3:
        raise ValueError("图文件不是新版格式，请先运行新版 build_graph.py")
    return payload


def load_poi_table(poi_csv):
    """读取无表头的 名称,"经度,纬度" CSV，返回名称到坐标元组的字典。"""
    poi_csv = absolute_path(poi_csv, "poi_csv")
    pois = {}
    with poi_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for line_no, row in enumerate(csv.reader(f), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) < 2 or "," not in row[1]:
                raise ValueError(f"POI 文件第 {line_no} 行格式应为：名称,\"经度,纬度\"")
            try:
                pois[row[0].strip()] = tuple(map(float, row[1].split(",")))
            except ValueError as exc:
                raise ValueError(f"POI 文件第 {line_no} 行坐标无效") from exc
    return pois


def resolve_points(config):
    if config["query_points"] is not None:
        points = [tuple(map(float, p)) for p in config["query_points"]]
        names = [f"P{i}" for i in range(len(points))]
    elif config["query_names"] is not None:
        names = list(config["query_names"])
        pois = load_poi_table(config["poi_csv"])
        missing = [name for name in names if name not in pois]
        if missing:
            raise ValueError(f"点位表中找不到：{missing}")
        points = [pois[name] for name in names]
    else:
        if len(sys.argv) < 3:
            raise ValueError("请在 CONFIG 指定查询点，或从命令行输入至少两个坐标")
        points = [tuple(map(float, item.split(","))) for item in sys.argv[1:]]
        names = [f"P{i}" for i in range(len(points))]
    if len(points) < 2:
        raise ValueError("查询至少需要两个点")
    return points, names


def leg_polyline(leg, origin, destination, nodes_xy, ref_lon, ref_lat):
    """生成实际查询点、道路投影点和真实路网节点组成的坐标串。"""
    xy = []
    for node in leg["path"]:
        if node == "O":
            xy.append(to_xy([origin], ref_lon, ref_lat)[0])
            xy.append(leg["origin_snap"].point_xy)
        elif node == "D":
            xy.append(leg["destination_snap"].point_xy)
            xy.append(to_xy([destination], ref_lon, ref_lat)[0])
        else:
            xy.append(nodes_xy[int(node)])
    if not xy:
        return ""
    # 删除相邻重复点，防止起终点恰好在投影点时输出重复坐标。
    dedup = [np.asarray(xy[0])]
    for point in xy[1:]:
        if not np.allclose(point, dedup[-1], rtol=0, atol=1e-9):
            dedup.append(np.asarray(point))
    lonlat = to_lonlat(np.asarray(dedup), ref_lon, ref_lat)
    return ";".join(f"{lon:.9f},{lat:.9f}" for lon, lat in lonlat)


def public_leg(leg, from_name, to_name):
    return {
        "from": from_name, "to": to_name,
        "distance_m": round(leg["distance_m"], 2),
        "network_distance_m": round(leg["network_distance_m"], 2),
        "access_distance_m": round(leg["access_distance_m"], 2),
        "time_s": round(leg["time_s"], 2),
        "n_hops": leg["n_hops"],
    }


def find_alternatives(G, nodes_xy, edges, ref_lon, ref_lat, origin, destination,
                      best, use_cost, walk_speed, config):
    """删边法生成少量备选，避免枚举简单路径造成指数级开销。"""
    if int(config["alternative_max"]) <= 1:
        return []
    banned, candidates = [], []
    best_edges = set(best["real_edges"])
    best_time = best["time_s"]
    for _ in range(int(config["alternative_rounds"])):
        try:
            candidate = route_between(
                G, nodes_xy, edges, ref_lon, ref_lat, origin, destination,
                use_cost=use_cost, walk_speed=walk_speed, banned_edges=banned)
        except nx.NetworkXNoPath:
            break
        candidate_edges = set(candidate["real_edges"])
        if not candidate_edges:
            break
        if candidate["time_s"] > best_time * (1 + float(config["alternative_tolerance"])):
            break
        overlap = len(candidate_edges & best_edges) / max(1, len(candidate_edges))
        if (candidate_edges != best_edges and
                overlap < float(config["alternative_overlap"])):
            candidates.append(candidate)
            if len(candidates) >= int(config["alternative_max"]) - 1:
                break
        ordered = candidate["real_edges"]
        banned.append(ordered[len(ordered) // 2])
    return candidates


def route(payload, points, names=None, config=None):
    """多途经点规划；返回可 JSON 序列化的结果字典。"""
    cfg = dict(CONFIG if config is None else config)
    G = payload["G"]
    nodes_xy, edges = payload["nodes_xy"], payload["edges"]
    ref_lon, ref_lat = payload["ref_lon"], payload["ref_lat"]
    names = names or [f"P{i}" for i in range(len(points))]
    use_cost = bool(cfg["use_learned_cost"])
    walk_speed = float(cfg["walk_speed"])

    raw_legs, legs, polylines = [], [], []
    for i, (origin, destination) in enumerate(zip(points, points[1:])):
        leg = route_between(
            G, nodes_xy, edges, ref_lon, ref_lat, origin, destination,
            use_cost=use_cost, walk_speed=walk_speed)
        raw_legs.append(leg)
        legs.append(public_leg(leg, names[i], names[i + 1]))
        polylines.append(leg_polyline(
            leg, origin, destination, nodes_xy, ref_lon, ref_lat))

    alternatives = []
    if len(points) == 2:
        candidates = find_alternatives(
            G, nodes_xy, edges, ref_lon, ref_lat, points[0], points[1],
            raw_legs[0], use_cost, walk_speed, cfg)
        for candidate in candidates:
            alternatives.append({
                **public_leg(candidate, names[0], names[1]),
                "polyline": leg_polyline(
                    candidate, points[0], points[1], nodes_xy, ref_lon, ref_lat),
            })

    return {
        "query_names": list(names),
        "query_points": [list(map(float, p)) for p in points],
        "distance_unit": "meter", "time_unit": "second",
        "used_learned_cost": use_cost and any(
            "cost" in data for _, _, data in G.edges(data=True)),
        "total_distance_m": round(sum(x["distance_m"] for x in raw_legs), 2),
        "total_time_s": round(sum(x["time_s"] for x in raw_legs), 2),
        "legs": legs,
        "polyline": ";".join(polylines),
        "alternatives": alternatives,
    }


def print_snap_diagnostics(payload, points, names):
    from build_graph import snap_to_edge

    xy = to_xy(points, payload["ref_lon"], payload["ref_lat"])
    for name, point in zip(names, xy):
        snap = snap_to_edge(point, payload["nodes_xy"], payload["edges"])
        print(f"[吸附] {name}: 最近边距离={snap.distance_m:.2f} 米，"
              f"边=({snap.u},{snap.v})，t={snap.t:.3f}")


def main(config=None):
    cfg = dict(CONFIG if config is None else config)
    payload = load_graph(cfg["graph_pkl"])
    points, names = resolve_points(cfg)
    print(f"[载入图] {absolute_path(cfg['graph_pkl'], 'graph_pkl')}，"
          f"{payload['G'].number_of_nodes()} 节点 / "
          f"{payload['G'].number_of_edges()} 边")
    if cfg["print_snap_diagnostic"]:
        print_snap_diagnostics(payload, points, names)

    result = route(payload, points, names, cfg)
    print(f"\n[{' → '.join(names)}]")
    for leg in result["legs"]:
        print(f"{leg['from']} → {leg['to']}：{leg['distance_m']:.1f} 米，"
              f"{leg['time_s']:.1f} 秒，途经 {leg['n_hops']} 个路口；"
              f"接入道路 {leg['access_distance_m']:.1f} 米")
    minutes, seconds = divmod(int(round(result["total_time_s"])), 60)
    print(f"合计：{result['total_distance_m']:.1f} 米，"
          f"{result['total_time_s']:.1f} 秒（约 {minutes} 分 {seconds} 秒）")
    print(f"时间成本来源：{'学习模型' if result['used_learned_cost'] else '固定步行速度'}")
    for i, alt in enumerate(result["alternatives"], start=1):
        print(f"备选 {i}：{alt['distance_m']:.1f} 米，{alt['time_s']:.1f} 秒")

    output_json = absolute_path(cfg["output_json"], "output_json")
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        print(f"结果已保存：{output_json}")
    return result


if __name__ == "__main__":
    main()
