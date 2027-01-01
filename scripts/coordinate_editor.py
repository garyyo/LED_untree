#!/usr/bin/env python3
"""Local coordinate editor. Explicit saves back up both CSVs; no Pi uploads."""
import argparse
import csv
from datetime import datetime
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(root):
    return hashlib.sha256(b'\0'.join((root/folder/'final_coords.csv').read_bytes()
                                   for folder in ('lights','web'))).hexdigest()


def read_points(root):
    with (root/'lights/final_coords.csv').open(newline='') as stream:
        return [dict(light_index=int(row['light_index']), **{a:float(row[a]) for a in ('x','y','z')})
                for row in csv.DictReader(stream)]


def validate_points(points, expected_ids):
    if not isinstance(points,list) or len(points)!=len(expected_ids):
        raise ValueError('Point count changed; saving requires every original LED')
    clean=[]
    for p in points:
        if not isinstance(p,dict) or type(p.get('light_index')) is not int:
            raise ValueError('Every LED needs an integer light_index')
        xyz=[]
        for axis in ('x','y','z'):
            value=p.get(axis)
            if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value):
                raise ValueError(f'LED {p["light_index"]}: {axis} must be a finite number')
            xyz.append(float(value))
        clean.append(dict(light_index=p['light_index'],**dict(zip(('x','y','z'),xyz))))
    ids=[p['light_index'] for p in clean]
    if len(set(ids))!=len(ids) or set(ids)!=set(expected_ids):
        raise ValueError('LED identities must match the original CSV exactly')
    return sorted(clean,key=lambda p:p['light_index'])


def save_coordinates(root, points, revision):
    if revision != digest(root):
        raise ValueError('Files changed outside the editor. Download your edits, then reload before saving.')
    clean=validate_points(points,[p['light_index'] for p in read_points(root)])
    output=io.StringIO(newline='')
    writer=csv.DictWriter(output,fieldnames=['light_index','x','y','z'])
    writer.writeheader(); writer.writerows(clean)
    backup=root/'calibration-runs'/'coordinate-edits'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    backup.mkdir(parents=True)
    paths=[root/folder/'final_coords.csv' for folder in ('lights','web')]
    pending=[]
    replaced=[]
    try:
        for path in paths:
            shutil.copy2(path,backup/(path.parent.name+'-final_coords.csv'))
            with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,newline='') as temp:
                temp.write(output.getvalue()); temp.flush(); os.fsync(temp.fileno())
                pending.append((Path(temp.name),path))
        for temp,path in pending:
            os.replace(temp,path); replaced.append(path)
    except Exception:
        for path in replaced:
            shutil.copy2(backup/(path.parent.name+'-final_coords.csv'),path)
        raise
    finally:
        for temp,path in pending:
            temp.unlink(missing_ok=True)
    return str(backup.relative_to(root)),digest(root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8877)
    parser.add_argument('--root',type=Path,default=ROOT,help=argparse.SUPPRESS)
    args=parser.parse_args()
    root=args.root.resolve()
    token=os.environ.get('TREE_EDITOR_TOKEN') or secrets.token_urlsafe(32)
    from plotly.offline import get_plotlyjs
    plotly_js=get_plotlyjs().encode()
    assets=ROOT/'tools/coordinate-editor'

    class Handler(BaseHTTPRequestHandler):
        def send(self,body,content_type='application/json',status=200):
            if not isinstance(body,bytes): body=json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers(); self.wfile.write(body)

        def allowed(self):
            return self.headers.get('Host') in (f'127.0.0.1:{args.port}',f'localhost:{args.port}')

        def do_GET(self):
            if not self.allowed(): return self.send({'error':'Invalid host'},status=403)
            if self.path=='/api/state':
                return self.send(dict(points=read_points(root),revision=digest(root),token=token))
            if self.path=='/plotly.js': return self.send(plotly_js,'application/javascript')
            names={'/':'index.html','/app.js':'app.js','/style.css':'style.css','/viewer3d.js':'viewer3d.js',
                   '/vendor/three.module.js':'vendor/three.module.js','/vendor/OrbitControls.js':'vendor/OrbitControls.js',
                   '/vendor/TransformControls.js':'vendor/TransformControls.js'}
            types={'/':'text/html; charset=utf-8','/app.js':'application/javascript','/style.css':'text/css'}
            if self.path in names: return self.send((assets/names[self.path]).read_bytes(),types.get(self.path,'application/javascript'))
            self.send({'error':'Not found'},status=404)

        def do_POST(self):
            if not self.allowed() or self.headers.get('X-Editor-Token')!=token:
                return self.send({'error':'Invalid request'},status=403)
            if self.path!='/api/save': return self.send({'error':'Not found'},status=404)
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<2_000_000: raise ValueError('Invalid request size')
                body=json.loads(self.rfile.read(length))
                backup,revision=save_coordinates(root,body['points'],body['revision'])
                self.send(dict(backup=backup,revision=revision))
            except (ValueError,KeyError,TypeError) as exc:
                self.send({'error':str(exc)},status=400)
            except OSError as exc:
                self.send({'error':str(exc)},status=500)

    print(f'Coordinate editor: http://127.0.0.1:{args.port}',flush=True)
    print('Save writes local CSVs with backups. Upload to Pi separately using pi-sync.sh.',flush=True)
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__': main()
