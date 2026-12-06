# -*- coding: utf-8 -*-
"""
web_app.py —— 校园通勤查询网页版（零第三方依赖，纯 Python 自带库实现）

和 app_gradio.py 功能相同，但不需要安装 gradio：
    - 用 Python 标准库 http.server 起一个小网站
    - 网页里三个下拉框（起点 / 途经点可选 / 终点）+ 查询按钮
    - 选完点自动计算，显示距离、时间、每段明细、备选路线

运行前确认：
    1. 已生成 graph_ml.pkl（跑过 build_graph.py 和 learn_costs.py）
    2. 把下面 GRAPH_PATH / POI_PATH 改成你的真实路径
    3. 本文件与 build_graph.py、query_route.py 放在同一目录

运行：
    python web_app.py
然后浏览器打开：
    http://127.0.0.1:8000

想让局域网同学访问：把 HOST 改成 "0.0.0.0"，同学用 http://你的IP:8000 打开。
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json

from query_route import load_graph, load_poi_table, route, CONFIG


# ============================ 配置区 ============================
GRAPH_PATH = Path(r"C:\Users\chang\Desktop\project\MathProject\campus_router\output_ml\graph_ml.pkl")
POI_PATH = Path(r"C:\Users\chang\Desktop\project\MathProject\课题二，机器学习\川师大教学楼坐标_修正版.csv")

HOST = "127.0.0.1"
PORT = 8000
# ===============================================================


# ---------- 启动时只加载一次 ----------
payload = load_graph(GRAPH_PATH)
pois = load_poi_table(POI_PATH)

CFG = dict(CONFIG)
CFG["use_learned_cost"] = True


def compute_route(origin: str, via: str, destination: str) -> dict:
    """调用 query_route 的 route()，并整理成适合网页显示的字段。"""
    if not origin or not destination:
        raise ValueError("请先选择起点和终点")
    if origin == destination:
        raise ValueError("起点和终点相同，无需出行")

    names = [origin] + ([via] if via else []) + [destination]
    missing = [n for n in names if n not in pois]
    if missing:
        raise ValueError("点位表中找不到：" + "、".join(missing))

    points = [pois[n] for n in names]
    return route(payload, points, names, CFG)


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    minutes, sec = divmod(seconds, 60)
    return f"{minutes} 分 {sec:02d} 秒" if minutes else f"{sec} 秒"


# ---------- 网页（HTML + 少量 JS，已内置，无需单独文件） ----------
PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>校园通勤查询</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; max-width: 640px;
         margin: 40px auto; padding: 0 16px; color: #222; }
  h2 { text-align: center; }
  .row { display: flex; gap: 10px; margin: 14px 0; }
  .row label { flex: 0 0 60px; padding-top: 6px; }
  select { flex: 1; padding: 6px; font-size: 15px; }
  button { width: 100%; padding: 10px; font-size: 16px; cursor: pointer; }
  #result { margin-top: 20px; padding: 14px; background: #f5f7fa;
            border-radius: 8px; white-space: pre-wrap; min-height: 40px; }
  .err { color: #c0392b; }
</style>
</head>
<body>
<h2>校园通勤查询</h2>
<div class="row"><label>起点</label><select id="origin"></select></div>
<div class="row"><label>途经点</label>
  <select id="via"><option value="">（不经过）</option></select>
</div>
<div class="row"><label>终点</label><select id="destination"></select></div>
<button id="btn">查询</button>
<div id="result">请选择起点和终点</div>

<script>
async function loadPOIs() {
  const res = await fetch("/pois");
  const data = await res.json();
  for (const poi of data) {
    document.getElementById("origin").add(new Option(poi.name, poi.name));
    document.getElementById("via").add(new Option(poi.name, poi.name));
    document.getElementById("destination").add(new Option(poi.name, poi.name));
  }
}

function fmt(seconds) {
  seconds = Math.round(seconds);
  const m = Math.floor(seconds / 60), s = seconds % 60;
  return m > 0 ? m + " 分 " + String(s).padStart(2, "0") + " 秒" : s + " 秒";
}

async function query() {
  const origin = document.getElementById("origin").value;
  const via = document.getElementById("via").value;
  const destination = document.getElementById("destination").value;
  const box = document.getElementById("result");
  if (!origin || !destination) { box.innerText = "请先选择起点和终点"; return; }

  box.innerText = "计算中……";
  const res = await fetch("/route", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ origin: origin, via: via, destination: destination })
  });
  const data = await res.json();
  if (!res.ok) { box.innerHTML = '<span class="err">' + data.error + "</span>"; return; }

  let text = "";
  for (const leg of data.legs) {
    text += leg.from + " → " + leg.to + "：" +
            leg.distance_m.toFixed(1) + " 米，约 " + fmt(leg.time_s) + "\\n";
  }
  text += "────────────────\\n";
  text += "合计：" + data.total_distance_m.toFixed(1) + " 米，约 " +
          fmt(data.total_time_s) + "\\n";
  text += "时间来源：" + (data.used_learned_cost ? "机器学习时间成本" : "固定步行速度") + "\\n";
  (data.alternatives || []).forEach((alt, i) => {
    text += "备选 " + (i + 1) + "：" + alt.distance_m.toFixed(1) +
            " 米，约 " + fmt(alt.time_s) + "\\n";
  });
  box.innerText = text;
}

document.getElementById("btn").onclick = query;
document.getElementById("origin").onchange = query;
document.getElementById("destination").onchange = query;
document.getElementById("via").onchange = query;
loadPOIs();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    """处理三类请求：网页、点位列表、路线查询。"""

    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_html(PAGE)
        elif self.path == "/pois":
            self._send_json([
                {"name": n, "lon": p[0], "lat": p[1]}
                for n, p in pois.items()
            ])
        else:
            self._send_json({"error": "页面不存在"}, status=404)

    def do_POST(self):
        if self.path != "/route":
            self._send_json({"error": "接口不存在"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            result = compute_route(
                str(body.get("origin", "")).strip(),
                str(body.get("via", "")).strip(),
                str(body.get("destination", "")).strip(),
            )
            self._send_json(result)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:  # 吸附失败、图不连通等
            self._send_json({"error": f"查询失败：{exc}"}, status=500)


if __name__ == "__main__":
    print(f"图已加载：{payload['G'].number_of_nodes()} 节点 / "
          f"{payload['G'].number_of_edges()} 边，点位 {len(pois)} 个")
    print(f"请在浏览器打开：http://{HOST}:{PORT}")
    print("按 Ctrl+C 停止服务")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
