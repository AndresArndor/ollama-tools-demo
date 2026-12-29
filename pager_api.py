"""Local-only management of POCSAG receivers and their single transmitter."""

import re
from functools import wraps

from flask import jsonify, request

from pager_notifications import pager_settings, transmitter_settings
from pager_transport import fingerprint, scan_host


def local_request():
    return (
        request.remote_addr in ('127.0.0.1', '::1')
        and bool(re.fullmatch(r'(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?', request.host))
        and not any(h.lower().startswith(('x-forwarded-', 'forwarded')) for h in request.headers.keys())
        and request.headers.get('Origin', request.host_url.rstrip('/')) == request.host_url.rstrip('/')
    )


def register_pager_routes(app, device_admin, pages):
    registry = pages.registry

    def admin(view):
        @device_admin
        @wraps(view)
        def wrapped(**kwargs):
            if not local_request():
                return jsonify(error='Manage pagers from localhost on the server.'), 403
            body = {} if request.method in ('GET', 'HEAD') else request.get_json(silent=True)
            if not isinstance(body, dict):
                return jsonify(error='Expected a JSON object.'), 400
            try:
                return view(body, **kwargs)
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            except KeyError:
                return jsonify(error='Pager not found.'), 404
            except RuntimeError as exc:
                return jsonify(error=str(exc)), 503

        return wrapped

    @app.route('/api/pagers', methods=['GET', 'POST'])
    @admin
    def pager_list(body):
        if request.method == 'POST':
            return jsonify(registry.save('pager', pager_settings(body))), 201
        tx = pages.transmitter()
        checked, info = pages.last_check
        key = tx and tx.get('host_key')
        return (
            jsonify(
                transmitter=tx,
                connection=info if checked == tx else {},
                fingerprint=fingerprint(key) if key else None,
                public_key=pages.transport.public_key(),
                pagers=[{'completion_mode': 'notice', **pager} for pager in registry.list('pager')],
                deliveries=registry.recent_pages(),
            ),
            200,
            {'Cache-Control': 'no-store'},
        )

    @app.put('/api/pagers/transmitter')
    @admin
    def save_transmitter(body):
        previous = pages.transmitter() or {}
        tx = transmitter_settings({**previous, **body})
        return jsonify(registry.save('transmitter', tx))

    @app.post('/api/pagers/transmitter/scan')
    @admin
    def discover_host(body):
        return jsonify(scan_host(body.get('host'), body.get('port', 22)))

    @app.post('/api/pagers/transmitter/key')
    @admin
    def pager_key(body):
        return jsonify(public_key=pages.transport.public_key(generate=True))

    @app.post('/api/pagers/transmitter/check')
    @admin
    def check_transmitter(body):
        return jsonify(pages.check())

    @app.route('/api/pagers/<identifier>', methods=['PUT', 'DELETE'])
    @admin
    def manage_pager(body, identifier):
        pager = registry.get('pager', identifier)
        if not pager:
            raise KeyError(identifier)
        if request.method == 'DELETE':
            registry.delete('pager', identifier)
            return jsonify(deleted=True)
        return jsonify(registry.save('pager', pager_settings({**pager, **body}), identifier))

    @app.post('/api/pagers/<identifier>/test')
    @admin
    def test_pager(body, identifier):
        if body.get('confirm') is not True:
            raise ValueError('Confirm the public radio transmission first.')
        if not registry.get('pager', identifier):
            raise KeyError(identifier)
        result = pages.enqueue(identifier, body.get('message'), expected_ric=body.get('ric'))
        if result['status'] == 'failed':
            return jsonify(result), 409
        return jsonify(result), 202
