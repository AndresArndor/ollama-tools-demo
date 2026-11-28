"""Static-only preview origin and descriptor-confined site snapshots."""
import hashlib
import json
import os
import re
import stat
import threading

from flask import Flask, Response, abort, redirect
import workspace_filesystem as workspace

PREVIEW_PORT = int(os.getenv('OLLAMA_PREVIEW_PORT', '8082'))
MOBILE_VIEWPORT_MAX_WIDTH = 720
TYPES = {'.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript',
         '.json': 'application/json', '.svg': 'image/svg+xml', '.txt': 'text/plain'}
NAME = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$')
MAX_SITE_BYTES = 2 * 1024 * 1024
MAX_SITE_FILES = 128
CSP = ("sandbox allow-scripts; default-src 'none'; script-src 'self' 'unsafe-inline'; "
       "style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; "
       "connect-src 'none'; frame-src 'none'; worker-src 'none'; object-src 'none'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def site_name(name):
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError('Site name must be 1–64 letters, digits, underscores or hyphens, starting with a letter/digit.')
    return name


def asset_path(path):
    parts = workspace._parts(path)
    if any(part.startswith('.') for part in parts) or os.path.splitext(path)[1].lower() not in TYPES:
        raise ValueError('Only public HTML/CSS/JS/JSON/SVG/text site assets may be served.')
    return parts


def read_asset(name, path):
    site_name(name)
    parts = asset_path(path)
    with workspace._LOCK, workspace._root() as root:
        with workspace._directory(root, ['sites', name] + parts[:-1]) as parent:
            return workspace._read(parent, parts[-1])


def snapshot(name):
    """Bounded immutable input for a browser; never follow links or expose revisions."""
    site_name(name)
    files = {}
    size = 0
    def walk(fd, prefix='', depth=0):
        nonlocal size
        if depth > 5:
            raise ValueError('Site directory nesting exceeds preview limit.')
        for entry in sorted(os.listdir(fd)):
            if entry.startswith('.'):
                continue
            path = prefix + entry
            info = os.stat(entry, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                with workspace._directory(fd, [entry]) as child:
                    walk(child, path + '/', depth + 1)
            else:
                try:
                    asset_path(path)
                except ValueError:
                    continue
                text = workspace._read(fd, entry)
                size += len(text.encode())
                files[path] = text
                if len(files) > MAX_SITE_FILES or size > MAX_SITE_BYTES:
                    raise ValueError('Preview limit: 128 assets and 2 MiB per site.')
    with workspace._LOCK, workspace._root() as root:
        with workspace._directory(root, ['sites', name]) as directory:
            walk(directory)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return files, digest


def list_sites():
    # The list operation is paginated. Enumerate directory names safely here.
    names = []
    try:
        with workspace._LOCK, workspace._root() as root:
            with workspace._directory(root, ['sites']) as directory:
                for name in sorted(os.listdir(directory)):
                    if NAME.fullmatch(name):
                        try:
                            with workspace._directory(directory, [name]) as child:
                                workspace._read(child, 'index.html')
                            names.append(name)
                        except (OSError, ValueError):
                            continue
    except FileNotFoundError:
        pass
    return names


def create_preview_app():
    app = Flask('site-preview', static_folder=None)
    @app.after_request
    def headers(response):
        response.headers.update({'Content-Security-Policy': CSP, 'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer', 'Cache-Control': 'no-store',
            'Permissions-Policy': 'camera=(), microphone=(), geolocation=()'})
        return response

    @app.get('/sites/<name>/')
    @app.get('/sites/<name>/<path:path>')
    def asset(name, path='index.html'):
        if request_has_credentials():
            abort(403)
        try:
            text = read_asset(name, path)
            return Response(text, content_type=TYPES[os.path.splitext(path)[1].lower()] + '; charset=utf-8')
        except (OSError, ValueError, UnicodeError):
            abort(404)

    @app.get('/sites/<name>')
    def slash(name):
        try:
            site_name(name)
        except ValueError:
            abort(404)
        return redirect('/sites/' + name + '/')
    return app


def request_has_credentials():
    from flask import request
    return bool(request.headers.get('Authorization') or request.headers.get('X-Ollama-Token'))


def start_preview(host, chat_port):
    """Bind before starting chat; fail clearly instead of silently using another service."""
    if PREVIEW_PORT == chat_port:
        raise ValueError('Preview and chat must use different ports.')
    from waitress import create_server
    server = create_server(create_preview_app(), host=host, port=PREVIEW_PORT, threads=2)
    threading.Thread(target=server.run, name='site-preview', daemon=True).start()
    return server
