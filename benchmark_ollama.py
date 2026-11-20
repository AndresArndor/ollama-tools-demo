#!/usr/bin/env python3
"""Run a coordinated benchmark through the app, so chats cannot overlap it."""
import argparse
import base64
import json
import os
import time
import requests


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--server',default='http://127.0.0.1:8080')
    parser.add_argument('--context',type=int,default=4096)
    parser.add_argument('--tokens',type=int,default=64)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    token=os.environ.get('OLLAMA_WEB_TOKEN','')
    headers={'X-Ollama-Token':base64.b64encode(token.encode()).decode()}
    base=args.server.rstrip('/')
    response=requests.post(base+'/api/benchmarks',headers=headers,json={
        'model':args.model,'context_tokens':args.context,'tokens':args.tokens,'repeats':args.repeats},timeout=15)
    if not response.ok:
        parser.exit(1,response.json().get('error',f'HTTP {response.status_code}')+'\n')
    job=response.json();identifier=job['id'];last=''
    try:
        while True:
            response=requests.get(base+'/api/benchmarks/current',headers=headers,timeout=10);response.raise_for_status();job=response.json()
            if job.get('id')!=identifier:raise RuntimeError('The server now reports a different benchmark.')
            message=job.get('message','')
            if message!=last:print(message,flush=True);last=message
            if job['state']!='running':break
            time.sleep(2)
    except KeyboardInterrupt:
        requests.post(base+f'/api/benchmarks/{identifier}/cancel',headers=headers,timeout=10)
        print('Cancellation requested; server is restoring automatic GPU selection.')
        return 130
    print(json.dumps(job.get('report',{}).get('summary',{}),indent=2),flush=True)
    if job.get('report_file'):print('Report: benchmark_results/'+job['report_file'])
    return 0 if job['state']=='complete' else 1

if __name__=='__main__':raise SystemExit(cli())
