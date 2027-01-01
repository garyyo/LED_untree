#!/usr/bin/env python3
"""Read-only neighbor-sphere diagnostic and standalone interactive 3D report.

This recreates the described check; it is not the recovered original algorithm.
A failure identifies a suspect triplet, not necessarily a bad central LED.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def load_coordinates(path):
    points = {}
    with Path(path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            index = int(row['light_index'])
            point = tuple(float(row[axis]) for axis in ('x', 'y', 'z'))
            if index in points or not all(math.isfinite(v) for v in point):
                raise ValueError(f'Duplicate index or non-finite coordinate: {index}')
            points[index] = point
    if len(points) < 3:
        raise ValueError('At least three coordinates required')
    return points


def parse_boundaries(text):
    intervals = []
    for entry in filter(None, text.split(',')):
        a, b = map(int, entry.split(':'))
        if a > b:
            raise ValueError('Boundary start must not exceed end')
        intervals.append((a, b))
    return intervals


def check(points, tolerance, boundaries=(), estimated=()):
    result = []
    for index in sorted(points):
        point = points[index]
        boundary = any(a <= index <= b for a, b in boundaries)
        row = dict(light_index=index, x=point[0], y=point[1], z=point[2],
                   boundary_region=boundary, estimated=index in estimated,
                   status='unchecked', midpoint_error='', neighbor_radius='',
                   allowance='', excess='', segment_distance='')
        if index-1 not in points or index+1 not in points:
            row['status'] = 'endpoint' if index in (min(points), max(points)) else 'missing-neighbor'
        else:
            before, after = points[index-1], points[index+1]
            midpoint = tuple((a+b)/2 for a, b in zip(before, after))
            radius = math.dist(before, after)/2
            error = math.dist(point, midpoint)
            direction = tuple(b-a for a, b in zip(before, after))
            square = sum(v*v for v in direction)
            fraction = 0 if square == 0 else max(0, min(1, sum((v-a)*d for v,a,d in zip(point,before,direction))/square))
            nearest = tuple(a+fraction*d for a,d in zip(before,direction))
            failed = error > radius+tolerance
            row.update(midpoint_error=error, neighbor_radius=radius,
                       allowance=radius+tolerance, excess=error-radius-tolerance,
                       segment_distance=math.dist(point,nearest),
                       status=('boundary-fail' if boundary else 'fail') if failed else 'pass')
        result.append(row)
    return result


def export_plot(points, rows, output, title):
    import plotly.graph_objects as go
    ids = sorted(points)
    # Split line at absent IDs, never silently join a gap in the LED sequence.
    line = [[], [], []]
    previous = None
    for index in ids:
        if previous is not None and index != previous+1:
            for values in line:
                values.append(None)
        for values, value in zip(line, (points[index][0], points[index][2], points[index][1])):
            values.append(value)
        previous = index
    figure = go.Figure(go.Scatter3d(x=line[0], y=line[1], z=line[2], mode='lines',
                                    name='String order', line=dict(color='#8b929b', width=2), hoverinfo='skip'))
    colors = {'pass':'#3b82f6', 'fail':'#ef4444', 'boundary-fail':'#f59e0b',
              'endpoint':'#c084fc', 'missing-neighbor':'#c084fc'}
    for status, color in colors.items():
        selected = [row for row in rows if row['status'] == status]
        if not selected:
            continue
        hover = []
        for row in selected:
            details = f"LED {row['light_index']} — {status}<br>x={row['x']:.2f}, y={row['y']:.2f}, z={row['z']:.2f}"
            if row['excess'] != '':
                details += f"<br>Outside allowance: {row['excess']:.2f}<br>Distance to neighbor segment: {row['segment_distance']:.2f}"
            if row['boundary_region']:
                details += '<br>Approximate reversal/boundary region'
            if row['estimated']:
                details += '<br>Interpolated coordinate: passing is not independent validation'
            hover.append(details)
        figure.add_trace(go.Scatter3d(x=[r['x'] for r in selected], y=[r['z'] for r in selected],
                                     z=[r['y'] for r in selected], mode='markers',
                                     name=f'{status} ({len(selected)})', text=hover, hovertemplate='%{text}<extra></extra>',
                                     marker=dict(size=4 if status=='pass' else 6, color=color)))
    failures = [row for row in rows if row['status'] in ('fail','boundary-fail')]
    figure.add_trace(go.Scatter3d(x=[r['x'] for r in failures],y=[r['z'] for r in failures],
                                 z=[r['y'] for r in failures],mode='text',text=[str(r['light_index']) for r in failures],
                                 name='Failure labels (click to show)',visible='legendonly',hoverinfo='skip'))
    figure.update_layout(title=title, scene=dict(xaxis_title='X',yaxis_title='Z',zaxis_title='Y (up)',aspectmode='data'),
                         margin=dict(l=0,r=0,t=70,b=0), legend=dict(itemsizing='constant'))
    figure.write_html(output, include_plotlyjs=True, full_html=True, config={'displaylogo':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coordinates', nargs='?', type=Path, default=Path('lights/final_coords.csv'))
    parser.add_argument('--output',type=Path, default=Path('calibration-runs/neighbor-check'))
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--tolerance',type=float,help='extra sphere radius in original CSV coordinate units')
    group.add_argument('--tolerance-fraction',type=float,default=.02,help='extra radius as fraction of longest coordinate span (default .02)')
    parser.add_argument('--boundaries',default='90:110,190:210,290:310',help='inclusive approximate reversal ranges; empty string disables')
    parser.add_argument('--estimated',default='',help='comma-separated indices known to have been interpolated')
    args=parser.parse_args()
    points=load_coordinates(args.coordinates)
    span=max(max(p[a] for p in points.values())-min(p[a] for p in points.values()) for a in range(3))
    tolerance=args.tolerance if args.tolerance is not None else args.tolerance_fraction*span
    if not math.isfinite(tolerance) or tolerance < 0:
        parser.error('Tolerance must be finite and nonnegative')
    rows=check(points,tolerance,parse_boundaries(args.boundaries),set(map(int,filter(None,args.estimated.split(',')))))
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'checks.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    core=[r['light_index'] for r in rows if r['status']=='fail']
    boundary=[r['light_index'] for r in rows if r['status']=='boundary-fail']
    sensitivity=[]
    for fraction in (0,.01,.02,.05):
        scan=check(points,fraction*span,parse_boundaries(args.boundaries))
        sensitivity.append(dict(tolerance_fraction=fraction,core_failures=sum(r['status']=='fail' for r in scan),
                                boundary_failures=sum(r['status']=='boundary-fail' for r in scan)))
    summary=dict(source=str(args.coordinates),point_count=len(points),tolerance=tolerance,longest_span=span,
                 check='distance to neighbor midpoint > half neighbor separation + tolerance',
                 core_failures=core,boundary_failures=boundary,
                 unchecked=[r['light_index'] for r in rows if r['status'] in ('endpoint','missing-neighbor')],
                 sensitivity=sensitivity,notes='Recreated diagnostic, not recovered original. Triplets can fail because of any of their three coordinates. No data changed.')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    export_plot(points,rows,args.output/'view.html',f'Neighbor check: {len(core)} failures + {len(boundary)} in boundary regions; tolerance {tolerance:.2f}')
    print(json.dumps(summary,indent=2))
    print('3D report:',args.output/'view.html')


if __name__=='__main__':
    main()
