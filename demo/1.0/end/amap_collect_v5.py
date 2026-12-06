# -*- coding: utf-8 -*-
"""
高德步行路径规划 2.0 (v5) 采集脚本 —— 路网学习专用
每对随机 OD 调一次 API,存下：总距离、总时间、分段道路类型统计、完整 polyline(坐标串)
这些边记录是后面"拼路网图 + 学习边成本函数"的原材料

特性：
- 随机点对覆盖整个校区 bounding box(不是只采已知建筑之间，新建筑才能吸附到图上）
- 断点续传：随机序列由 seed 固定，重启后按已有行数自动跳过
- 连续失败熔断 + 限流，不浪费配额
- 【新增】校门穿心模式：强制采集校门两两之间的轨迹，确保主干道连通

环境变量：
    AMAP_KEY        Web 服务 Key
    AMAP_SIG_KEY    数字签名私钥（应用开了签名才需要设）
"""

import os
import time
import math
import random
import csv
import json
import hashlib
import requests
import pandas as pd

AMAP_KEY = os.getenv("gaode-key")
if not AMAP_KEY:
    raise SystemExit("未检测到环境变量 AMAP_KEY,请先设置后再运行")
AMAP_SIG_KEY = os.getenv("gaode-key")

WALKING_API = "https://restapi.amap.com/v5/direction/walking"

HEADER = ["o_lon", "o_lat", "d_lon", "d_lat", "n_paths", "paths_json"]


# ---------- API 层 ----------

def make_sig(params, sig_key):
    """高德数字签名：参数(含key不含sig)按名升序拼接 + '&私钥'，MD5转大写"""
    raw = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
    return hashlib.md5((raw + "&" + sig_key).encode("utf-8")).hexdigest().upper()


def amap_walking_route(origin, destination, retries=3):
    """
    调 v5 步行规划(alternative_route=3,一次最多返回 3 条备选路线，只计 1 次配额）。
    成功返回 route.paths 列表（每项含 steps 和 polyline)；失败返回 None
    """
    params = {
        "origin": f"{origin[0]},{origin[1]}",
        "destination": f"{destination[0]},{destination[1]}",
        "key": AMAP_KEY,
        "alternative_route": "3",
        # v5 默认只返回基础字段！耗时/道路类型/坐标串必须显式索要，否则全空
        "show_fields": "cost,navi,polyline",
    }
    if AMAP_SIG_KEY:
        params["sig"] = make_sig(params, AMAP_SIG_KEY)
    for i in range(retries):
        try:
            resp = requests.get(WALKING_API, params=params, timeout=10)
            data = resp.json()
        except requests.RequestException:
            time.sleep(1.5 * (i + 1))
            continue
        if data.get("status") == "1":
            paths = data.get("route", {}).get("paths", [])
            if paths:
                return paths
        infocode = data.get("infocode", "")
        if infocode in ("10021", "10044"):   # 限流 / 超日配额：退避重试
            time.sleep(2 * (i + 1))
            continue
        print(f"[API错误] infocode={infocode}, msg={data.get('info')}")
        return None
    return None


def parse_paths(paths):
    """
    把 paths 列表解析成 [{dist, dur, n_steps, walk_type_summary, polyline}, ...]
    walk_type_summary: {walk_type代码: 该类型累计长度(米)}，代码含义对照官方文档
    """
    out = []
    for path in paths:
        cost = path.get("cost") or {}
        steps = path.get("steps") or []
        type_sum = {}
        polylines = []
        for s in steps:
            navi = s.get("navi") or {}
            # v5 分段距离字段是 step_distance；walk_type/polyline 可能在 step 或 navi 下
            t = str(s.get("walk_type", navi.get("walk_type", "NA")))
            seg_len = float(s.get("step_distance", s.get("distance", 0)))
            type_sum[t] = type_sum.get(t, 0.0) + seg_len
            polylines.append(s.get("polyline") or navi.get("polyline") or "")
        out.append({
            "dist": float(path["distance"]),
            "dur": float(cost.get("duration", path.get("duration", 0))),
            "n_steps": len(steps),
            "walk_type_summary": type_sum,
            "polyline": ";".join(p for p in polylines if p),
        })
    return out


# ---------- 采样层 ----------

def read_pois(path):
    """读坐标表(第1列名称,第2列 "lon,lat"），返回 [(name, (lon, lat)), ...]"""
    df = pd.read_excel(path, header=None)
    pois = []
    for _, row in df.iterrows():
        parts = str(row[1]).split(",")
        if len(parts) != 2:
            continue
        lon, lat = float(parts[0]), float(parts[1])
        if 100 < lon < 110 and 28 < lat < 33:
            pois.append((str(row[0]).strip(), (lon, lat)))
    return pois


def poi_bbox(pois, margin=0.002):
    """由 POI 列表推导包围盒，加 margin° 外扩"""
    lons = [p[1][0] for p in pois]
    lats = [p[1][1] for p in pois]
    return (min(lons) - margin, min(lats) - margin,
            max(lons) + margin, max(lats) + margin)


def gen_pairs(bbox, n, seed=42, min_m=30,
              edge_k=8, long_frac=0.7):
    """
    分层采样，兼顾"单次覆盖最大化"和"支路密度":
    - long_frac 比例：起终点都取自包围盒边界（四角 + 四边均布 edge_k 个点），
      且只保留间距 > 0.6x对角线 的远距离对 —— 每条长路径一次照亮的路最多；
    - 其余 (1-long_frac) 比例：包围盒内均匀随机 —— 保证支路和小路也被覆盖，
      否则所有长路径会挤上同一批主干道，边覆盖率早早饱和。
    min_m: 过滤直线距离过近(<30m)的点对。
    同一 seed 生成序列固定 —— 断点续传的前提，不要改 seed
    """
    random.seed(seed)
    x0, y0, x1, y1 = bbox
    ref_lat = (y0 + y1) / 2
    km_lon = 111.0 * math.cos(math.radians(ref_lat))   # 每经度的公里数
    km_lat = 111.0

    def dist_m(a, b):
        return math.hypot((a[0] - b[0]) * km_lon,
                          (a[1] - b[1]) * km_lat) * 1000

    # 边界候选点：四角 + 四边各 edge_k 个
    boundary = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    for i in range(1, edge_k + 1):
        t = i / (edge_k + 1)
        boundary += [(x0 + (x1 - x0) * t, y0), (x0 + (x1 - x0) * t, y1),
                     (x0, y0 + (y1 - y0) * t), (x1, y0 + (y1 - y0) * t)]

    diag = dist_m((x0, y0), (x1, y1))
    n_long = int(n * long_frac)

    long_pairs, tries, seen = [], 0, set()
    while len(long_pairs) < n_long and tries < n_long * 20:
        tries += 1
        a, b = random.choice(boundary), random.choice(boundary)
        if dist_m(a, b) < 0.6 * diag:
            continue   # 只保留长距边界对
        if (a, b) in seen:
            continue   # 去重，别浪费配额
        seen.add((a, b))
        long_pairs.append((a, b))

    pairs = long_pairs
    while len(pairs) < n:
        o = (random.uniform(x0, x1), random.uniform(y0, y1))
        d = (random.uniform(x0, x1), random.uniform(y0, y1))
        if dist_m(o, d) < min_m:
            continue
        pairs.append((o, d))
    return pairs


# ---------- 采集主流程 ----------

def collect(bbox, out_csv, n=800, seed=42,
          max_consec_fail=5, qps_sleep=0.4):
    pairs = gen_pairs(bbox, n, seed=seed)

    # 断点续传：统计已有行数，跳过前面对应的 pair
    done_existing = 0
    if os.path.exists(out_csv):
        with open(out_csv, encoding="utf-8-sig") as f:
            done_existing = max(sum(1 for _ in f) - 1, 0)
    if done_existing >= len(pairs):
        print(f"{out_csv} 已完成 {done_existing}/{len(pairs)}，无需采集")
        return

    mode, enc = ("a", "utf-8") if done_existing else ("w", "utf-8-sig")
    done, fail, consec = done_existing, 0, 0
    print(f"本次从第 {done_existing + 1} 对开始，共 {len(pairs)} 对")

    with open(out_csv, mode, newline="", encoding=enc) as f:
        w = csv.writer(f)
        if done_existing == 0:
            w.writerow(HEADER)
        for idx in range(done_existing, len(pairs)):
            o, d = pairs[idx]
            paths = amap_walking_route(o, d)
            if paths is None:
                fail += 1
                consec += 1
                if consec >= max_consec_fail:
                    raise SystemExit(
                        f"连续失败 {consec} 次，强制终止（已存 {done} 条，重启可续采）。\n"
                        "请检查：① Key/签名私钥 ② 配额 ③ 网络")
                continue
            consec = 0
            plist = parse_paths(paths)
            w.writerow([f"{o[0]:.6f}", f"{o[1]:.6f}",
                        f"{d[0]:.6f}", f"{d[1]:.6f}",
                        len(plist),
                        json.dumps(plist, ensure_ascii=False)])
            f.flush()
            done += 1
            if done % 25 == 0:
                print(f"进度 {done}/{len(pairs)}（累计失败 {fail}）")
            time.sleep(qps_sleep)

    print(f"完成：{done} 对成功，本次失败 {fail} 条，已保存 {out_csv}")


def collect_pairs(pois, out_csv, max_consec_fail=5, qps_sleep=0.4):
    """
    【新增】校门穿心采集：强制校门两两配对，确保主干道被覆盖
    pois: [(name, (lon, lat)), ...]  校门列表
    """
    import itertools
    pairs = [(pois[i][1], pois[j][1])
             for i, j in itertools.permutations(range(len(pois)), 2)]
    print(f"校门穿心模式：{len(pois)} 个校门，共 {len(pairs)} 对 OD")

    done_existing = 0
    if os.path.exists(out_csv):
        with open(out_csv, encoding="utf-8-sig") as f:
            done_existing = max(sum(1 for _ in f) - 1, 0)
    if done_existing >= len(pairs):
        print(f"{out_csv} 已完成 {done_existing}/{len(pairs)}")
        return

    mode, enc = ("a", "utf-8") if done_existing else ("w", "utf-8-sig")
    done, fail, consec = done_existing, 0, 0

    with open(out_csv, mode, newline="", encoding=enc) as f:
        w = csv.writer(f)
        if done_existing == 0:
            w.writerow(HEADER)
        for idx in range(done_existing, len(pairs)):
            o, d = pairs[idx]
            paths = amap_walking_route(o, d)
            if paths is None:
                fail += 1
                consec += 1
                if consec >= max_consec_fail:
                    raise SystemExit(f"连续失败 {consec} 次，强制终止（已存 {done} 条）")
                continue
            consec = 0
            plist = parse_paths(paths)
            w.writerow([f"{o[0]:.6f}", f"{o[1]:.6f}",
                        f"{d[0]:.6f}", f"{d[1]:.6f}",
                        len(plist),
                        json.dumps(plist, ensure_ascii=False)])
            f.flush()
            done += 1
            if done % 10 == 0:
                print(f"进度 {done}/{len(pairs)}")
            time.sleep(qps_sleep)

    print(f"完成：{done} 条成功，{fail} 条失败，已保存 {out_csv}")


if __name__ == "__main__":
    # ===== 模式选择 =====
    # 模式1：随机采样（原有模式，用于覆盖全校）
    # 模式2：校门穿心（新增，用于补主干道）
    # 建议：先跑模式1，再跑模式2，最后合并两个CSV一起建图
    
    MODE = "center"  # 改成 "center" 则采集校门穿心数据
    
    if MODE == "random":
        pois = read_pois(r"C:\Users\chang\Desktop\project\MathProject\课题二，机器学习\调取api使用的训练坐标.xlsx")
        bbox = poi_bbox(pois)
        print(f"随机采样模式：{len(pois)} 个 POI,范围 {bbox}")
        collect(bbox, "routes.csv", n=800)  # 可改 n=2000
    
    elif MODE == "center":
        # 需要新建 校门坐标.xlsx，格式同训练坐标表（第1列名称，第2列"经度,纬度"）
        gates = read_pois(r"C:\Users\chang\Desktop\project\MathProject\课题二，机器学习\校门坐标.xlsx")
        print(f"校门穿心模式：{len(gates)} 个校门")
        collect_pairs(gates, "routes_center.csv")
    
    # ===== 合并数据（可选）=====
    # 跑完两个模式后，取消下面注释合并：
#import pandas as pd
#df1 = pd.read_csv("routes.csv")
#df2 = pd.read_csv("routes_center.csv")
#pd.concat([df1, df2]).to_csv("routes_all.csv", index=False)
#print("已合并为 routes_all.csv,请用此文件运行 build_graph.py")
