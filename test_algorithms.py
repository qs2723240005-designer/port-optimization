# -*- coding: utf-8 -*-
# 离线取数脚本：不开网页，直接批量求解并导出结果，供论文结果章取用
# 运行： python test_algorithms.py
import csv
import os
import sys
import types

# app.py 顶部 import 了 streamlit；本脚本不启动网页，
# 若本地未安装 streamlit，先用空壳模块占位，保证算法层可直接导入
if 'streamlit' not in sys.modules:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        stub = types.ModuleType('streamlit')

        def _missing(*args, **kwargs):
            raise RuntimeError('streamlit 未安装，网页功能不可用；本取数脚本无需它')

        for name in ('set_page_config', 'title', 'caption', 'info', 'warning',
                     'error', 'success', 'markdown', 'dataframe', 'metric',
                     'plotly_chart', 'spinner', 'button'):
            setattr(stub, name, _missing)
        for name in ('selectbox', 'radio', 'slider', 'number_input', 'text'):
            setattr(stub, name, _missing)
        stub.sidebar = stub
        stub.tabs = lambda *a, **k: []
        stub.columns = lambda *a, **k: []
        sys.modules['streamlit'] = stub

from app import (PORTS, SCENARIOS, build_graph, dijkstra, ga_solve,
                 path_metrics, path_objective)

WEIGHTS = {'cost': 1.0, 'time': 0.0, 'risk': 0.6}
ORIGIN = 'NB'
GEN, POP = 120, 60


def run():
    rows = []
    for scn in SCENARIOS:
        graph = build_graph(scn)
        for dest in PORTS:
            if dest == ORIGIN:
                continue
            dpath, _ = dijkstra(graph, ORIGIN, dest, 'w_cost')
            if dpath is None:
                continue
            gpath, gobj, _ = ga_solve(graph, ORIGIN, dest, POP, GEN,
                                      0.85, 0.35, 42, WEIGHTS)
            dm, gm = path_metrics(dpath, graph), path_metrics(gpath, graph)
            dobj = path_objective(dpath, graph, WEIGHTS)
            rows.append({
                '情景': scn,
                '终点港': PORTS[dest][0],
                'Dijkstra路径': '->'.join(PORTS[p][0] for p in dpath),
                'Dijkstra综合成本': round(dm['total_cost'], 2),
                'Dijkstra航期(天)': round(dm['days'], 2),
                'Dijkstra中转次数': dm['transships'],
                'Dijkstra综合目标值': round(dobj, 2),
                'GA路径': '->'.join(PORTS[p][0] for p in gpath),
                'GA综合成本': round(gm['total_cost'], 2),
                'GA综合目标值': round(gobj, 2),
                'GA是否优于基准': '是' if gobj < dobj - 1e-6 else '持平',
            })
    return rows


def main():
    rows = run()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '算法求解结果.csv')
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print('共求解 %d 条 OD 记录，已导出：%s\n' % (len(rows), out))
    better = [r for r in rows if r['GA是否优于基准'] == '是']
    print('GA 综合目标优于 Dijkstra 基准的记录数：%d / %d' % (len(better), len(rows)))
    for r in better:
        print('  %s | %s | 基准 %.2f -> GA %.2f' %
              (r['情景'], r['终点港'], r['Dijkstra综合目标值'], r['GA综合目标值']))

    base = {r['终点港']: r for r in rows if r['情景'].startswith('合作前')}
    after = {r['终点港']: r for r in rows if r['情景'].startswith('合作后')}
    print('\n合作前后综合成本对比（Dijkstra 基准路径）：')
    for port, b in base.items():
        a = after.get(port)
        if not a:
            continue
        drop = (b['Dijkstra综合成本'] - a['Dijkstra综合成本']) / b['Dijkstra综合成本'] * 100
        print('  %-8s %8.2f -> %8.2f 美元/TEU   降幅 %.2f%%   路径 %s  =>  %s'
              % (port, b['Dijkstra综合成本'], a['Dijkstra综合成本'], drop,
                 b['Dijkstra路径'], a['Dijkstra路径']))

    problems = []
    for r in rows:
        if r['GA综合成本'] < r['Dijkstra综合成本'] - 1e-6:
            problems.append('GA 可加成本低于精确最优，异常：%s' % r['终点港'])
    print()
    print('CHECKS_PASSED 一致性校验通过' if not problems else problems)


if __name__ == '__main__':
    main()
