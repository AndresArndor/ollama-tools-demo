#!/usr/bin/env python3
"""Isolated HTTP/native-UI simulation. Never contacts Ollama or real chat data."""
import base64
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
SDK = Path(os.environ.get('POCKETBOOK_SDK', Path.home() / '.cache/ollama-pocketbook-build/sdk-6.5/SDK-B288'))
SYSROOT = SDK / 'usr/arm-obreey-linux-gnueabi/sysroot'

def main():
    with tempfile.TemporaryDirectory(prefix='ollama-pocketbook-test-') as directory:
        work = Path(directory)
        shutil.copytree(SYSROOT / 'usr/include/curl', work / 'include/curl')
        common = ['gcc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-g', '-I' + str(ROOT / 'vendor'), '-I' + str(ROOT / 'src')]
        protocol = [str(ROOT / 'src/protocol.c'), str(ROOT / 'vendor/cJSON.c'), str(ROOT / 'src/client_settings.c')]
        subprocess.run(common + [str(ROOT / 'tests/protocol_test.c')] + protocol + ['-o', str(work / 'protocol'), '-lm'], check=True)
        subprocess.run([str(work / 'protocol')], check=True)
        subprocess.run(common + ['-I' + str(work / 'include'), '-I' + str(SYSROOT / 'usr/local/include'), '-DCONFIG="' + str(work / 'settings.json') + '"', str(ROOT / 'src/app.c'), str(ROOT / 'src/network.c'), str(ROOT / 'tests/fake_inkview.c')] + protocol + ['-o', str(work / 'client'), '-l:libcurl.so.4', '-lpthread', '-lm'], check=True)
        subprocess.run([str(work / 'client')], env={**os.environ, 'PB_TEST_STARTUP_ONLY': '1'}, check=True, timeout=10)
        subprocess.run([str(work / 'client')], env={**os.environ, 'PB_TEST_LAYOUT_ONLY': '1'}, check=True, timeout=10)
        subprocess.run(common + ['-I' + str(work / 'include'), '-I' + str(SYSROOT / 'usr/local/include'), '-DCONFIG="' + str(work / 'controls-settings.json') + '"', str(ROOT / 'tests/controls_test.c'), str(ROOT / 'src/network.c'), str(ROOT / 'tests/fake_inkview.c')] + protocol + ['-o', str(work / 'controls'), '-l:libcurl.so.4', '-lpthread', '-lm'], check=True)
        subprocess.run([str(work / 'controls')], check=True, timeout=10)
        subprocess.run(common + ['-I' + str(work / 'include'), str(ROOT / 'tests/network_test.c'), str(ROOT / 'src/network.c')] + protocol + ['-o', str(work / 'network'), '-l:libcurl.so.4', '-lm'], check=True)
        seen = []
        class SecurityHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                seen.append(self.path)
                if self.path == '/redirect':
                    self.send_response(302); self.send_header('Location', f'http://127.0.0.1:{self.server.server_port}/leak'); self.end_headers()
                elif self.path == '/unauthorized':
                    self.send_response(401); self.end_headers(); self.wfile.write(b'{"error":"invalid token"}')
                elif self.path == '/oversized':
                    self.send_response(200); self.end_headers()
                    try:
                        for _ in range(130):
                            self.wfile.write(b'x' * 65536)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                elif self.path == '/partial':
                    self.send_response(200); self.send_header('Content-Length', '100'); self.end_headers(); self.wfile.write(b'{"incomplete":')
                else:
                    raise AssertionError('Credentials followed a redirect')
        security = ThreadingHTTPServer(('127.0.0.1', 0), SecurityHandler)
        threading.Thread(target=security.serve_forever, daemon=True).start()
        try:
            for endpoint, expected in [('/redirect', (302, 0)), ('/unauthorized', (401, 0)), ('/oversized', (200, 1)), ('/partial', (200, 1))]:
                output = subprocess.check_output([str(work / 'network'), f'http://127.0.0.1:{security.server_port}', endpoint], text=True)
                status, error, length = map(int, output.split()); assert (status, error) == expected, output; assert length <= 8 * 1024 * 1024
            assert '/leak' not in seen
            print('Passed: redirect credential boundary, rejected auth, oversized/truncated responses', flush=True)
        finally:
            security.shutdown(); security.server_close()
        for scenario in ['success', 'cancel', 'cancel_early', 'uncertain', 'router']:
            state = {'posts': 0, 'cancelled': False, 'finished': False, 'active': False, 'cursors': [], 'model': 'fixture-model', 'patches': 0, 'router_disabled': True}
            generation_settings = {'temperature': 0.25, 'max_output_tokens': 512, 'max_tool_iterations': 3, 'timeout': 30, 'keep_alive': '1m'}
            class Handler(BaseHTTPRequestHandler):
                protocol_version = 'HTTP/1.1'
                def log_message(self, *args):
                    pass
                def auth(self):
                    assert self.headers.get('X-Ollama-Token') == base64.b64encode('test\nтест'.encode()).decode()
                def reply(self, value):
                    data = json.dumps(value).encode()
                    self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
                def events(self, cursor):
                    self.send_response(200); self.send_header('Content-Type', 'application/x-ndjson'); self.send_header('X-Generation-ID', 'fixture'); self.send_header('Connection', 'close'); self.end_headers()
                    if cursor == 0:
                        self.wfile.write((json.dumps({'id': 1, 'type': 'thinking', 'data': 'fixture thinking'}) + '\n').encode()); self.wfile.flush()
                        time.sleep(4.8)  # client deliberately detaches; server keeps running
                        return
                    if scenario.startswith('cancel') and not state['cancelled']:
                        time.sleep(4.8); return
                    events = [{'id': 1, 'type': 'thinking', 'data': 'fixture thinking'},  # duplicate must be ignored
                              {'id': 2, 'type': 'content', 'data': 'fixture answer'},
                              {'id': 3, 'type': 'cancelled' if state['cancelled'] else 'done', 'data': {'success': not state['cancelled'], 'answer': 'fixture answer', 'persisted': True, 'message': 'Stopped' if state['cancelled'] else 'Completed'}}]
                    state['active'] = False; state['finished'] = True
                    try:
                        for event in events:
                            self.wfile.write((json.dumps(event) + '\n').encode()); self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                def do_GET(self):
                    self.auth()
                    if self.path == '/api/config':
                        self.reply({'models': ['fixture-model', 'fixture-alt'], 'default_model': 'fixture-model', 'coding_workspace': True})
                    elif self.path == '/api/chats':
                        self.reply({'chats': [{'id': 'fixture-chat', 'title': 'Fixture', 'generating': state['active']}]})
                    elif self.path == '/api/chats/fixture-chat':
                        self.reply({'id': 'fixture-chat', 'title': 'Fixture', 'model': state['model'], 'router_disabled': state['router_disabled'], 'context_tokens': 8192, 'context_usage': {'used_tokens': 42, 'estimated': True}, 'generation_settings': generation_settings, 'turns': [{'instruction': 'fixture prompt', 'answer': 'fixture answer', 'thinking': 'fixture thinking', 'success': not state['cancelled'], 'active_branch': True, 'retry_key': 'a' * 64}] if state['finished'] else [], 'generation': {'id': 'fixture', 'text': 'fixture prompt', 'router_disabled': state['router_disabled'], 'generation_settings': generation_settings} if state['active'] else None})
                    elif '/generation/fixture?after=' in self.path:
                        cursor = int(self.path.split('after=')[1]); state['cursors'].append(cursor); self.events(cursor)
                    else:
                        raise AssertionError(self.path)
                def do_PATCH(self):
                    self.auth(); body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    assert self.path == '/api/chats/fixture-chat/model'; assert body['model'] == 'fixture-alt'
                    state['model'] = body['model']; state['patches'] += 1; self.reply({'model': state['model']})
                def do_POST(self):
                    self.auth(); body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    if self.path.endswith('/messages'):
                        state['posts'] += 1; assert body['message'] == 'fixture prompt'; assert body['device'] == 'cpu'; assert body['model'] == 'fixture-alt'; assert body['context_tokens'] == 8192; assert body['generation_settings'] == generation_settings; assert body['router_disabled'] == (scenario != 'router'); state['router_disabled'] = body['router_disabled']; state['active'] = True
                        if scenario == 'uncertain':
                            self.connection.shutdown(socket.SHUT_RDWR); self.connection.close(); return
                        self.events(0)
                    elif self.path.endswith('/cancel'):
                        state['cancelled'] = True; self.reply({'cancelled': True})
                    else:
                        raise AssertionError(self.path)
            http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=http.serve_forever, daemon=True); thread.start()
            (work / 'settings.json').write_text(json.dumps({'server': f'http://127.0.0.1:{http.server_port}', 'token': 'test\nтест', 'last_chat': 'fixture-chat'}))
            try:
                subprocess.run([str(work / 'client')], env={**os.environ, 'PB_TEST_SCENARIO': scenario}, check=True, timeout=45)
                assert state['posts'] == 1 and state['patches'] == 1, state
                display_log = (work / 'settings.json.display.log').read_text()
                assert 'phase=wifi_before' in display_log and 'phase=wifi_after' in display_log
                assert 'phase=show screen=1072x1448 canvas=320x400' in display_log
                assert 'fixture prompt' not in display_log and 'test\\nтест' not in display_log
                assert state['finished'] and state['cursors'], state
                assert state['cancelled'] == (scenario.startswith('cancel')), state
                print(f'Passed: {scenario}, one submission, reconnect cursors={state["cursors"]}', flush=True)
            finally:
                http.shutdown(); http.server_close()

if __name__ == '__main__':
    main()
