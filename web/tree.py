#!/usr/bin/env python3
import signal
import sys
from pathlib import Path
import http.server
import socketserver
# import re
import os
# import sys
import threading, queue
import time
import glob
import json
import subprocess as proc
import csv
import shlex
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

## Globals
procId = None
csvFileName = "commands.csv"
counter = 0
q = queue.Queue()

commands_df = None


class myHandler(http.server.SimpleHTTPRequestHandler):
    
    def check_my_ajax(self) :
        global counter
        global procId
        global commands_df
        
        if self.path.startswith( '/ajax.lst' ):
            global procId
            self.send_response(200)
            self.end_headers()
            ln = "not running"
            print(procId)
            if procId :
                rsp = procId.poll()
                print("Process terminated",rsp)
                if rsp == None :
                    ln = "Process running"
           
            self.wfile.write("{} [{}]".format(ln,counter).encode("utf-8"))
            return True
        
        if self.path.startswith( '/queue.put' ):
            self.send_response(200)
            self.end_headers()
            q.put("reset me")
            self.wfile.write("".encode("utf-8"))
            return True

        if self.path.startswith('/cmdlst'):
            # # reload the commands csv if it exists (it should) and also wait until its done
            refresh_commands()
            
            self.send_response(200)
            self.end_headers()
            j = json.dumps(commands_df.values.tolist())
        
            self.wfile.write(j.encode("utf-8"))
            return True

        if self.path.startswith('/cmdrun'):
            class_name = self.path.split("?")[1]
            
            row = commands_df[commands_df.class_name == class_name].iloc[0]
            
            if not row.empty:
                print(f"Running {row.class_name}")
                counter = 0
                if procId != None:
                    stop_animation()
                argv = shlex.split(row.command)
                if argv[0] != "animation_test.py":
                    raise ValueError("Unexpected animation command")
                procId = proc.Popen([sys.executable, str(ROOT / "lights" / argv[0]), *argv[1:]], cwd=ROOT / "lights")
            
            self.send_response(200)
            self.end_headers()
            self.wfile.write("".encode("utf-8"))
            return True

        if self.path.startswith('/ABORT'):
            if procId != None:
                stop_animation()
                counter = 0

            self.send_response(200)
            self.end_headers()
            self.wfile.write("".encode("utf-8"))
            return True
        
        return False 

    def do_GET(self):
        print(self.path)
        if self.check_my_ajax(): 
            return
       
        # let base class fill other requests
        return http.server.SimpleHTTPRequestHandler.do_GET(self)



def stop_animation():
    global procId
    if procId is not None:
        procId.terminate()
        try:
            procId.wait(timeout=10)
        except proc.TimeoutExpired:
            procId.kill()
            procId.wait()
        procId = None


def refresh_commands():
    global commands_df
    commands_df = pd.read_csv(Path(__file__).with_name("commands.csv")).sort_values(by="name")



def worker():
    global counter
    while True:
        if q.empty():
            counter += 1
        else :
            value = q.get()
            print(value)
            counter = -100
            q.task_done()
        time.sleep(1)



#### MAIN ####
def server():
    HTTP_PORT = 8800
    proc.run([sys.executable, str(ROOT / "lights" / "gen_commands.py")], cwd=ROOT / "web", check=True)
    refresh_commands()

    ## web server
    socketserver.TCPServer.allow_reuse_address=True
    httpd = socketserver.TCPServer(("0.0.0.0", HTTP_PORT), myHandler)
    myHandler.extensions_map['.txt'] = 'text/plain'    
    
    print("Web server at port", HTTP_PORT)
    httpd.serve_forever()

if __name__ == "__main__":    
    # turn-on the worker thread
    os.chdir(ROOT / "web")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    threading.Thread(target=worker, daemon=True).start()
    try:
        server()
    finally:
        stop_animation()
