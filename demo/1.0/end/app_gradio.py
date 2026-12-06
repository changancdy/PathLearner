# -*- coding: utf-8 -*-
"""
app_gradio.py —— 校园通勤查询网页界面（纯 Python，无需写 HTML/JS）

功能：
    起点 + 可选途经点 + 终点 下拉选择，自动计算步行距离与时间。
    计算核心直接调用 query_route.py 中已有的 route()，算法层零改动。

运行前确认：
    1. 已跑过 build_graph.py 和 learn_costs.py，生成了 graph_ml.pkl
    2. 把下面 GRAPH_PATH / POI_PATH 改成你电脑上的真实路径
    3. 安装依赖：pip install gradio

运行：
    python app_gradio.py
启动后浏览器自动打开 http://127.0.0.1:7860

想让同局域网的同学也能访问：
    把 launch() 里 server_name 改成 "0.0.0.0"，同学用 http://你的IP:7860 打开。
想让外网访问（临时演示）：
    launch(share=True)，会生成一个公网临时链接（有效期约72小时）。
"""

from pathlib import Path

import gradio as gr

from query_route import load_graph, load_poi_table, route, CONFIG


# ============================ 配置区 ============================
# 改成你的真实路径。注意：本文件必须和 build_graph.py、query_route.py
# 放在同一目录下，因为它直接 import query_route。
GRAPH_PATH = Path(r"C:\Users\chang\Desktop\project\MathProject\campus_router\output_ml\graph_ml.pkl")
POI_PATH = Path(r"C:\Users\chang\Desktop\project\MathProject\课题二，机器学习\川师大教学楼坐标_修正版.csv")
# ===============================================================


# ---------- 启动时只加载一次，不要放到查询函数里 ----------
payload = load_graph(GRAPH_PATH)
pois = load_poi_table(POI_PATH)
CHOICES = list(pois.keys())

CFG = dict(CONFIG)
CFG["use_learned_cost"] = True   # 图中存在 cost 时按机器学习时间选路


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    minutes, sec = divmod(seconds, 60)
    if minutes:
        return f"{minutes} 分 {sec:02d} 秒"
    return f"{sec} 秒"


def query(origin: str, via: str, destination: str) -> str:
    """Gradio 回调：收到三个下拉框的选中值，返回可读的查询结果。"""
    if not origin or not destination:
        return "请先选择起点和终点。"
    if origin == destination:
        return "起点和终点相同，无需出行。"

    names = [origin] + ([via] if via else []) + [destination]
    points = [pois[name] for name in names]

    try:
        result = route(payload, points, names, CFG)
    except Exception as exc:  # 吸附失败 / 图不连通等情况
        return f"查询失败：{exc}"

    lines = []
    for leg in result["legs"]:
        lines.append(
            f"{leg['from']} → {leg['to']}："
            f"{leg['distance_m']:.1f} 米，约 {format_seconds(leg['time_s'])}"
        )

    lines.append("-" * 30)
    lines.append(
        f"合计：{result['total_distance_m']:.1f} 米，"
        f"约 {format_seconds(result['total_time_s'])}"
    )
    lines.append(
        "时间来源：" + ("机器学习时间成本" if result["used_learned_cost"]
                     else "固定步行速度（未学习到 cost，请检查 learn_costs.py）")
    )

    for i, alt in enumerate(result["alternatives"], start=1):
        lines.append(
            f"备选 {i}：{alt['distance_m']:.1f} 米，约 {format_seconds(alt['time_s'])}"
        )

    return "\n".join(lines)


with gr.Blocks(title="校园通勤查询") as demo:
    gr.Markdown("# 校园通勤查询\n选择起点和终点，可选填一个途经点（如快递点、食堂）。")
    with gr.Row():
        origin = gr.Dropdown(choices=CHOICES, label="起点")
        via = gr.Dropdown(choices=["（不经过）"] + CHOICES, value="（不经过）", label="途经点（可选）")
        destination = gr.Dropdown(choices=CHOICES, label="终点")
    btn = gr.Button("查询", variant="primary")
    output = gr.Textbox(label="查询结果", lines=10)

    btn.click(query, inputs=[origin, via, destination], outputs=output)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
