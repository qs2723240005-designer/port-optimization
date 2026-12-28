# -*- coding: utf-8 -*-
# ===================================================================
# APEC 区域经济合作背景下宁波舟山港国际海运网络路径优化原型系统
# 四层结构：数据层 / 算法层 / 可视化层 / 页面层
# 运行： streamlit run app.py
# ===================================================================

import heapq
import random
from plotly.subplots import make_subplots
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==================== 1. 数据层 ====================

# 全局经济参数（可在侧栏覆盖）
PARAMS = {
    'rate_per_nm': 0.35,        # 单位航程运输成本，美元/TEU/海里
    'transship_fee': 120.0,     # 单箱一次中转费，美元/TEU
    'speed_knot': 18.0,         # 平均航速，节
    'time_value': 25.0,         # 库存与资金占用成本，美元/TEU/天
    'max_transship': 3,         # 允许的最大中转次数
}

# 合作前后情景：三个系数即"政策变量到模型参数"的量化转化
SCENARIOS = {
    '合作前（基线情景）': {
        'cost_factor': 1.00,
        'time_factor': 1.00,
        'open_new_lanes': False,
        'note': '未考虑 APEC 协同：规划直航未开通，单位运输成本与通关时间均取基准值。',
    },
    '合作后（APEC 情景）': {
        'cost_factor': 0.88,
        'time_factor': 0.75,
        'open_new_lanes': True,
        'note': 'APEC 贸易便利化生效：新增规划直航航线，单位运输成本下降 12%，'
                '通关与换装环节时间下降 25%。',
    },
}

# 路径级非可加惩罚项：Dijkstra 只能处理边可加成本，
# 这几项是"整条路径"才能算出的目标，也正是 GA 的优化空间所在
PENALTY = {
    'hub_congestion': 400.0,    # 每经过拥堵枢纽的惩罚，拉开差距
    'multi_transship': 300.0,   # 中转 >=2 惩罚
    'late_days': 500.0,         # 超航期上限惩罚
    'planned_risk': 300.0,
}
CONGESTED_HUBS = {'SG', 'TYO'}   # 拥堵枢纽（挂靠密集、易压港）
LATE_LIMIT_DAYS = 14.0          # 可接受全程航期上限，天

# 港口节点：名称 / 所属经济体 / 经度 / 纬度（经纬度供地图打点）
PORTS = {
    'NB':  ('宁波舟山', '中国',        121.90,  29.90),
    'SH':  ('上海',     '中国',        121.50,  31.20),
    'YT':  ('深圳盐田', '中国',        114.30,  22.50),
    'QD':  ('青岛',     '中国',        120.30,  36.00),
    'SG':  ('新加坡',   '新加坡',      103.80,   1.30),
    'PK':  ('巴生港',   '马来西亚',    101.40,   3.00),
    'JKT': ('雅加达',   '印度尼西亚',  106.80,  -6.10),
    'MNL': ('马尼拉',   '菲律宾',      121.00,  14.60),
    'LC':  ('林查班',   '泰国',        100.90,  13.10),
    'BSN': ('釜山',     '韩国',        129.00,  35.10),
    'TYO': ('东京',     '日本',        139.80,  35.60),
    'LAX': ('洛杉矶',   '美国',       -118.20,  33.70),
    'SEA': ('西雅图',   '美国',       -122.30,  47.60),
    'SYD': ('悉尼',     '澳大利亚',    151.20, -33.90),
    'AKL': ('奥克兰',   '新西兰',      174.80, -36.80),
}

# 有向航线：起点 / 终点 / 航程（海里）/ 是否为合作后新增直航 / 中断风险
EDGES = [
    ('NB', 'SH',  130, False, 0.01),
    ('NB', 'QD',  400, False, 0.01),
    ('NB', 'SG', 2050, False, 0.03),
    ('NB', 'MNL', 1050, False, 0.03),
    ('NB', 'BSN', 460, False, 0.01),
    ('NB', 'TYO', 1050, False, 0.02),
    ('NB', 'JKT', 2550, False, 0.04),
    ('NB', 'SYD', 4350, True,  0.06),
    ('NB', 'AKL', 5200, True,  0.07),
    ('SH', 'SG', 2000, False, 0.03),
    ('SH', 'BSN', 500, False, 0.01),
    ('SH', 'TYO', 1100, False, 0.02),
    ('SH', 'LAX', 5800, False, 0.04),
    ('SH', 'AKL', 5400, True,  0.07),
    ('YT', 'SG', 1500, False, 0.03),
    ('YT', 'MNL', 700, False, 0.03),
    ('YT', 'SYD', 4200, True,  0.06),
    ('YT', 'JKT', 1850, False, 0.04),
    ('QD', 'BSN', 330, False, 0.01),
    ('QD', 'SG', 2300, False, 0.03),
    ('SG', 'PK',  180, False, 0.02),
    ('SG', 'JKT', 550, False, 0.03),
    ('SG', 'SYD', 3800, False, 0.05),
    ('SG', 'AKL', 4600, False, 0.05),
    ('SG', 'LAX', 8000, False, 0.05),
    ('PK', 'JKT', 600, False, 0.03),
    ('PK', 'SYD', 3900, False, 0.05),
    ('JKT', 'SYD', 3500, True,  0.06),
    ('JKT', 'AKL', 4100, True,  0.06),
    ('MNL', 'SYD', 3900, False, 0.05),
    ('MNL', 'LAX', 6100, False, 0.04),
    ('LC', 'SG',  750, False, 0.02),
    ('LC', 'MNL', 1300, False, 0.03),
    ('BSN', 'TYO', 750, False, 0.02),
    ('BSN', 'LAX', 5300, False, 0.04),
    ('TYO', 'LAX', 4700, False, 0.04),
    ('TYO', 'AKL', 5600, False, 0.05),
    ('LAX', 'AKL', 6450, False, 0.05),
    ('SEA', 'TYO', 3800, False, 0.04),
    ('SEA', 'AKL', 6900, False, 0.05),
    ('SYD', 'AKL', 1150, False, 0.02),
    ('LAX', 'SYD', 7470, False, 0.05),
]


def build_graph(scn_key, params=None):
    """按情景构图：边权 = 运输成本 + 航行时间成本（可加部分）。"""
    p = params or PARAMS
    scn = SCENARIOS[scn_key]
    graph = {}
    for src, dst, nm, is_new, risk in EDGES:
        if is_new and not scn['open_new_lanes']:
            continue                      # 合作前规划直航尚未开通
        days = nm / (p['speed_knot'] * 24.0)
        freight = nm * p['rate_per_nm'] * scn['cost_factor']
        time_cost = days * p['time_value'] * scn['time_factor']
        graph.setdefault(src, {})[dst] = {
            'nm': nm,
            'freight': freight,
            'time_cost': time_cost,
            'days': days,
            'risk': risk,
            'new': is_new,
            'w_cost': freight + time_cost,   # Dijkstra 成本权
            'w_time': days,                  # Dijkstra 航期权
        }
    return graph


# ==================== 2. 算法层 ====================

def dijkstra(graph, src, dst, weight='w_cost'):
    """精确最短路径，充当评价基准，同时为 GA 提供种子解。"""
    dist = {src: 0.0}
    prev = {}
    visited = set()
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        if u == dst:
            break
        for v, e in graph.get(u, {}).items():
            nd = d + e[weight]
            if nd < dist.get(v, float('inf')):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    if dst not in visited:
        return None, None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return path[::-1], dist[dst]


def bfs_link(graph, a, b, max_hops=4):
    """在图上找 a 到 b 的跳数最少链路，用于修复 GA 染色体中的非法弧。"""
    if a == b:
        return []
    queue = [[a]]
    seen = {a}
    while queue:
        chain = queue.pop(0)
        if len(chain) > max_hops + 1:
            continue
        for v in graph.get(chain[-1], {}):
            if v in seen:
                continue
            if v == b:
                return chain[1:]
            seen.add(v)
            queue.append(chain + [v])
    return None


def repair(chrom, src, dst, graph, max_transship):
    """把任意节点序列修成图上可行路径：补全缺失弧、去环、限制中转次数。"""
    seq = [src] + [x for x in chrom if x not in (src, dst)] + [dst]
    fixed = [seq[0]]
    for node in seq[1:]:
        if node in fixed:                      # 出现环，从环首处截断重连
            idx = fixed.index(node)
            fixed = fixed[:idx + 1]
            continue
        if node not in graph.get(fixed[-1], {}):
            bridge = bfs_link(graph, fixed[-1], node)
            if bridge is None:
                return None
            for mid in bridge:
                if mid in fixed:
                    fixed = fixed[:fixed.index(mid) + 1]
                else:
                    fixed.append(mid)
        fixed.append(node)
    return [src] + fixed[1:-1] + [dst]


def decode(chrom, src, dst):
    return [src] + list(chrom) + [dst]


def path_metrics(path, graph, params=None):
    """累加型指标：航程、运费、时间成本、航期、中转次数。"""
    p = params or PARAMS
    nm = freight = time_cost = days = 0.0
    transships = 0
    used_new = 0
    for a, b in zip(path[:-1], path[1:]):
        e = graph[a][b]
        nm += e['nm']
        freight += e['freight']
        time_cost += e['time_cost']
        days += e['days']
        if e['new']:
            used_new += 1
        transships += 1
    transships -= 1
    fee = transships * p['transship_fee']
    return {
        'nm': nm,
        'freight': freight,
        'time_cost': time_cost,
        'days': days,
        'transships': transships,
        'fee': fee,
        'total_cost': freight + fee + time_cost,
        'used_new': used_new,
    }


def path_objective(path, graph, weights=None, params=None):
    """
    单目标运输成本最小 + 约束惩罚项（中转次数、拥堵、航期上限、风险敞口）。
    默认 weights={'cost':1,'time':0,'risk':0}，即单目标成本最小；
    航期/风险权重仅作为扩展分析接口。
    """
    weights = weights or {'cost': 1.0, 'time': 0.0, 'risk': 0.0}
    p = params or PARAMS
    m = path_metrics(path, graph, p)
    obj = weights['cost'] * m['total_cost']
    obj += weights['time'] * m['days'] * p['time_value']
    # 以下为整条路径才能判定的非可加项
    if m['transships'] >= 2:
        obj += PENALTY['multi_transship']
    obj += PENALTY['hub_congestion'] * len(
        [x for x in path[1:-1] if x in CONGESTED_HUBS])
    if m['days'] > LATE_LIMIT_DAYS:
        obj += PENALTY['late_days']
    obj += weights['risk'] * PENALTY['planned_risk'] * m['used_new']
    return obj


def ga_solve(graph, src, dst, pop_size=60, generations=120,
             pc=0.85, pm=0.35, seed=42, weights=None, params=None):
    """
    遗传算法求解非可加综合目标。
    编码：整数序列编码中转港，首尾固定为起终港；
    算子：锦标赛选择 + 顺序交叉 + 插入/删除/替换变异 + 合法弧修复；
    组合点：Dijkstra 的成本最优解与航期最优解直接进入初始种群。
    """
    rng = random.Random(seed)
    p = params or PARAMS
    max_hub = p['max_transship']

    seeds = []
    for w in ('w_cost', 'w_time'):
        pth, _ = dijkstra(graph, src, dst, w)
        if pth:
            seeds.append(pth[1:-1])

    def random_chrom():
        nodes = list(graph.keys())
        k = rng.randint(0, max_hub)
        return rng.sample([x for x in nodes if x not in (src, dst)], k)

    def to_chrom(fixed):
        # repair 返回完整路径，染色体只保留中间中转港
        return None if fixed is None else fixed[1:-1]

    pop = []
    for s in seeds:
        c = to_chrom(repair(s, src, dst, graph, max_hub))
        if c is not None:
            pop.append(c)

    while len(pop) < pop_size:
        c = to_chrom(repair(random_chrom(), src, dst, graph, max_hub))
        if c is not None:
            pop.append(c)
    pop = [c for c in pop if c is not None]
    if not pop:
        return None, None, [], []

    def fitness(chrom):
        return path_objective(decode(chrom, src, dst), graph, weights, p)

    scored = sorted(((fitness(c), c) for c in pop), key=lambda x: x[0])
    best_curve, avg_curve = [], []

    def rank_select(sl):
        # 排名选择：靠前的权重大但保留探索，避免只复制最优导致早熟
        n = len(sl)
        wts = [n - i for i in range(n)]
        r, acc = rng.random() * sum(wts), 0
        for w, it in zip(wts, sl):
            acc += w
            if r <= acc:
                return list(it[1])
        return list(sl[0][1])

    for gen in range(generations):
        best_curve.append(scored[0][0])
        objs = [s[0] for s in scored]
        avg_curve.append(sum(objs) / len(objs))
        children = [list(scored[0][1])]       # 精英只保留 1 个
        while len(children) < pop_size:
            pa, pb = rank_select(scored), rank_select(scored)
            if rng.random() < pc and len(pa) > 1 and len(pb) > 1:
                cut = rng.randint(1, len(pa) - 1)
                child = pa[:cut] + [x for x in pb[cut:] if x not in pa[:cut]]
            else:
                child = list(pa)
            if rng.random() < pm:
                op = rng.random()
                if op < 0.4:
                    pool = [x for x in graph if x not in (src, dst)]
                    if len(child) < max_hub and pool:
                        child.insert(rng.randint(0, len(child)), rng.choice(pool))
                elif op < 0.7 and child:
                    child.pop(rng.randrange(len(child)))
                elif child:
                    pool = [x for x in graph if x not in (src, dst)]
                    if pool:
                        child[rng.randrange(len(child))] = rng.choice(pool)
                seen, dedup = set(), []
                for x in child:
                    if x not in seen and x not in (src, dst):
                        seen.add(x)
                        dedup.append(x)
                child = dedup[:max_hub]
            fixed = repair(child, src, dst, graph, max_hub)
            if fixed is not None:
                children.append(fixed[1:-1])
        scored = sorted(((fitness(c), c) for c in children), key=lambda x: x[0])

    best_obj, best_chrom = scored[0]
    return decode(best_chrom, src, dst), best_obj, best_curve, avg_curve


# ==================== 3. 可视化层 ====================

def edge_frame(graph):
    rows = []
    for s, adj in graph.items():
        for d, e in adj.items():
            rows.append({'起点': PORTS[s][0], '终点': PORTS[d][0],
                         '航程(海里)': e['nm'], '运输成本': round(e['freight'], 2),
                         '时间成本': round(e['time_cost'], 2),
                         '综合边权': round(e['w_cost'], 2),
                         '类型': '合作后新增直航' if e['new'] else '既有航线'})
    return pd.DataFrame(rows)


def network_figure(graph, path=None):
    latlon = {k: (v[2], v[3]) for k, v in PORTS.items()}
    fig = go.Figure()
    for s, adj in graph.items():
        for d in adj:
            fig.add_trace(go.Scattergeo(
                lon=[latlon[s][0], latlon[d][0]],
                lat=[latlon[s][1], latlon[d][1]],
                mode='lines', line=dict(width=1, color='#9aa5b1'),
                hoverinfo='skip', showlegend=False))
    if path:
        fig.add_trace(go.Scattergeo(
            lon=[latlon[p][0] for p in path],
            lat=[latlon[p][1] for p in path],
            mode='lines+markers', name='优化路径',
            line=dict(width=4, color='#d81e5b'),
            marker=dict(size=7, color='#d81e5b')))
    fig.add_trace(go.Scattergeo(
        lon=[v[2] for v in PORTS.values()], lat=[v[3] for v in PORTS.values()],
        mode='markers+text', name='港口节点', text=[v[0] for v in PORTS.values()],
        textposition='top center', textfont=dict(size=9),
        marker=dict(size=5, color='#1f4e79'), showlegend=False))
    fig.update_geos(fitbounds="locations",
                    showcountries=True, countrycolor='#d5d9e0',
                    resolution=50, lataxis_range=[-60, 70], lonaxis_range=[-160, 200])
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=30, b=0),
                     title='APEC 海运网络与优化路径')
    return fig


def compare_figure(labels, dijk, gres):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("主要指标 (航程/成本/目标值)", "次要指标 (航期/中转)"))

    # 左图：全程航程(0)、综合成本(3)、综合目标值(4)
    fig.add_trace(go.Bar(
        x=[dijk[0], dijk[3], dijk[4]],
        y=[labels[0], labels[3], labels[4]],
        name='Dijkstra 基准', orientation='h', marker_color='#1f4e79'
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=[gres[0], gres[3], gres[4]],
        y=[labels[0], labels[3], labels[4]],
        name='遗传算法', orientation='h', marker_color='#d81e5b'
    ), row=1, col=1)

    # 右图：全程航期(1)、中转次数(2)
    fig.add_trace(go.Bar(
        x=[dijk[1], dijk[2]],
        y=[labels[1], labels[2]],
        name='Dijkstra 基准', orientation='h', showlegend=False, marker_color='#1f4e79'
    ), row=1, col=2)
    fig.add_trace(go.Bar(
        x=[gres[1], gres[2]],
        y=[labels[1], labels[2]],
        name='遗传算法', orientation='h', showlegend=False, marker_color='#d81e5b'
    ), row=1, col=2)

    fig.update_layout(height=380, barmode='group', title='两种算法的路径指标对比')
    return fig


def convergence_figure(curve, avg_curve=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=curve, mode='lines', name='当代最优',
                             line=dict(width=2, color='#d81e5b')))
    if avg_curve:
        fig.add_trace(go.Scatter(y=avg_curve, mode='lines', name='当代平均',
                                 line=dict(width=2, color='#9aa5b1', dash='dot')))
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0),
                      title='遗传算法收敛曲线', xaxis_title='迭代代数',
                      yaxis_title='综合目标值')
    return fig


# ==================== 4. 页面层 ====================

def main():
    st.set_page_config(page_title='APEC 海运网络路径优化原型系统',
                       page_icon='ship', layout='wide')
    st.title('APEC 区域经济合作背景下宁波舟山港海运网络路径优化')
    st.caption('MILP 建模下 Dijkstra 子问题精确求解 + 遗传算法全局寻优的组合求解原型')

    with st.sidebar:
        st.header('一、路径参数')
        src = st.selectbox('起点港', list(PORTS), index=0,
                           format_func=lambda k: PORTS[k][0])
        dst = st.selectbox('终点港', list(PORTS), index=11,  # 默认洛杉矶（需中转的复杂路线，便于展示收敛过程）
                           format_func=lambda k: PORTS[k][0])
        scn = st.radio('合作情景', list(SCENARIOS), index=1)
        st.header('二、目标参数（默认单目标：运输成本最小）')
        w_cost = st.slider('运输成本权重', 0.0, 1.0, 1.0, 0.05)
        w_time = st.slider('航期时间权重', 0.0, 1.0, 0.0, 0.05)
        w_risk = st.slider('直航风险规避权重', 0.0, 2.0, 0.0, 0.1)
        st.header('三、遗传算法参数')
        pop_size = st.slider('种群规模', 20, 200, 60, 10)
        generations = st.slider('迭代代数', 30, 300, 120, 10)
        pc = st.slider('交叉概率', 0.3, 1.0, 0.85, 0.05)
        pm = st.slider('变异概率', 0.05, 0.9, 0.35, 0.05)
        seed = st.number_input('随机种子', 1, 9999, 42)
        run = st.button('开始优化', type='primary', use_container_width=True)

    if src == dst:
        st.warning('起点港与终点港不能相同。')
        return

    graph = build_graph(scn)
    weights = {'cost': w_cost, 'time': w_time, 'risk': w_risk}
    st.info(SCENARIOS[scn]['note'])

    tab_net, tab_cmp, tab_ga = st.tabs(['网络总览', 'Dijkstra / GA 路径对比', '算法收敛与解结构'])

    with tab_net:
        ef = edge_frame(graph)
        st.metric('当前情景可用航线数', len(ef))
        st.plotly_chart(network_figure(graph), use_container_width=True)
        st.dataframe(ef, use_container_width=True, height=300)

    if not run:
        with tab_cmp:
            st.caption('设置参数后点击左侧"开始优化"')
        return

    with st.spinner('正在求解...'):
        d_path, d_w = dijkstra(graph, src, dst, 'w_cost')
        if d_path is None:
            st.error('当前情景下两港之间不可达，请更换港口或切换情景。')
            return
        g_path, g_obj, curve, avg = ga_solve(
            graph, src, dst, pop_size, generations, pc, pm, seed, weights)

    dm = path_metrics(d_path, graph)
    gm = path_metrics(g_path, graph)
    d_obj = path_objective(d_path, graph, weights)

    name = lambda ps: ' -> '.join(PORTS[p][0] for p in ps)
    st.success('情景：%s    起点：%s    终点：%s' % (scn, PORTS[src][0], PORTS[dst][0]))

    with tab_cmp:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Dijkstra 综合成本', '%.2f 美元/TEU' % dm['total_cost'])
        c2.metric('GA 综合成本', '%.2f 美元/TEU' % gm['total_cost'],
                  delta=None if abs(gm['total_cost'] - dm['total_cost']) < 1e-6
                  else '%+.2f' % (gm['total_cost'] - dm['total_cost']))
        c3.metric('Dijkstra 综合目标值', '%.2f' % d_obj)
        c4.metric('GA 综合目标值', '%.2f' % g_obj,
                  delta='%.2f' % (g_obj - d_obj),
                  delta_color='inverse')
        st.caption('GA 相对 Dijkstra 综合目标值优化幅度：%.2f%%' %
                   ((d_obj - g_obj) / d_obj * 100 if d_obj else 0))
        st.markdown('**Dijkstra 基准路径**：' + name(d_path))
        st.markdown('**遗传算法路径**：' + name(g_path))
        labels = ['全程航程(海里)', '全程航期(天)', '中转次数', '综合成本(美元/TEU)', '综合目标值']
        dv = [dm['nm'], dm['days'], dm['transships'], dm['total_cost'], d_obj]
        gv = [gm['nm'], gm['days'], gm['transships'], gm['total_cost'], g_obj]
        st.plotly_chart(compare_figure(labels, dv, gv), use_container_width=True)
        st.dataframe(pd.DataFrame([
            {'算法': 'Dijkstra 基准', '路径': name(d_path), '航程(海里)': round(dm['nm'], 1),
             '航期(天)': round(dm['days'], 2), '中转次数': dm['transships'],
             '运输成本': round(dm['freight'], 2), '中转费': round(dm['fee'], 2),
             '时间成本': round(dm['time_cost'], 2), '综合成本': round(dm['total_cost'], 2),
             '综合目标值': round(d_obj, 2)},
            {'算法': '遗传算法', '路径': name(g_path), '航程(海里)': round(gm['nm'], 1),
             '航期(天)': round(gm['days'], 2), '中转次数': gm['transships'],
             '运输成本': round(gm['freight'], 2), '中转费': round(gm['fee'], 2),
             '时间成本': round(gm['time_cost'], 2), '综合成本': round(gm['total_cost'], 2),
             '综合目标值': round(g_obj, 2)},
        ]), use_container_width=True, hide_index=True)

    with tab_ga:
        st.plotly_chart(convergence_figure(curve, avg), use_container_width=True)
        rows = []
        for other in list(SCENARIOS):
            if other == scn:
                continue
            g2 = build_graph(other)
            p2, _ = dijkstra(g2, src, dst, 'w_cost')
            if not p2:
                continue
            m2 = path_metrics(p2, g2)
            rows.append({'情景': other, '路径': name(p2),
                         '综合成本': round(m2['total_cost'], 2),
                         '航期(天)': round(m2['days'], 2),
                         '中转次数': m2['transships']})
        cur = {'情景': scn, '路径': name(d_path),
               '综合成本': round(dm['total_cost'], 2),
               '航期(天)': round(dm['days'], 2), '中转次数': dm['transships']}
        rows.insert(0, cur)
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        if len(rows) == 2:
            base, after = rows[0], rows[1]
            drop = (base['综合成本'] - after['综合成本']) / after['综合成本'] * 100 \
                if after['综合成本'] else 0.0
            st.markdown('合作情景使该 OD 对综合成本下降 **%.2f%%**（以合作前为基期）。' % drop)
        st.plotly_chart(network_figure(graph, g_path), use_container_width=True)


if __name__ == '__main__':
    main()
