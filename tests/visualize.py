"""Visualize SearchDebugger logs independently of the Gomoku AI."""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TARGET_MS = 500


def read_log(path):
    """Read complete search records; derive rates from nodes and time."""
    records = []
    current = None
    for line in path.read_text(encoding='utf-8').splitlines():
        match = re.fullmatch(r'\s*Nodes:\s*(\d+)\s*', line)
        if match:
            if current is not None:
                raise ValueError('Incomplete search record')
            current = {'nodes': int(match[1])}
        elif current is not None:
            match = re.fullmatch(r'\s*Elapsed time:\s*(\d+(?:\.\d+)?)\s*ms\s*', line)
            if match:
                current['time'] = float(match[1])
            match = re.fullmatch(r'\s*Completed depth:\s*(\d+)\s*', line)
            if match:
                current['depth'] = int(match[1])
                if current.get('time', 0) <= 0 or current['nodes'] <= 0:
                    raise ValueError('Each search needs positive nodes and elapsed time')
                records.append(current)
                current = None
    if current is not None or not records:
        raise ValueError('Missing or incomplete search records')
    return records


def plot_metric(turns, values, title, ylabel, filename, output, target=None):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(turns, values, marker='o', label='Measured')
    ax.axhline(np.mean(values), linestyle=':', label='Mean')
    if len(turns) > 1:
        slope, intercept = np.polyfit(turns, values, 1)
        ax.plot(turns, slope * turns + intercept, '--', label=f'Trend ({slope:+.2f}/turn)')
        direction = 'increasing' if slope > 1e-9 else 'decreasing' if slope < -1e-9 else 'flat'
        print(f'{title}: {direction} (slope {slope:+.2f}/turn)')
    if target is not None:
        ax.axhline(target, linestyle='--', label=f'Target: {target} ms')
        ax.scatter(turns[values >= target], values[values >= target], marker='x', label='At or above target')
    ax.set(title=title, xlabel='AI turn', ylabel=ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / filename, dpi=160)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--output', type=Path, default=Path('graphs'))
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    try:
        records = read_log(args.log)
        args.output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    turns = np.arange(1, len(records) + 1)
    nodes = np.array([r['nodes'] for r in records])
    times = np.array([r['time'] for r in records])
    rates = nodes * 1000 / times
    costs = times / nodes
    passed = np.count_nonzero(times < TARGET_MS)
    print(f'Searches: {len(records)}; depths: {sorted({r["depth"] for r in records})}')
    print(f'Mean: {times.mean():.2f} ms; min: {times.min():.2f}; max: {times.max():.2f}')
    print(f'Under 500 ms: {passed}/{len(records)}; mean under target: {times.mean() < TARGET_MS}')
    print(f'Total nodes: {nodes.sum()}; aggregate nodes/s: {nodes.sum()*1000/times.sum():.2f}')
    print(f'Aggregate ms/node: {times.sum()/nodes.sum():.3f}')
    if len({r['depth'] for r in records}) > 1:
        print('Warning: mixed search depths; trends are not controlled comparisons.')
    plot_metric(turns, times, 'Execution time', 'ms', 'execution_time.png', args.output, TARGET_MS)
    plot_metric(turns, nodes, 'Explored nodes', 'nodes', 'explored_nodes.png', args.output)
    plot_metric(turns, rates, 'Nodes per second', 'nodes/s', 'nodes_per_second.png', args.output)
    plot_metric(turns, costs, 'Time per node', 'ms/node', 'time_per_node.png', args.output)
    if args.show:
        plt.show()
    plt.close('all')


if __name__ == '__main__':
    main()
