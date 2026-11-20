"""Schema-constrained raw completions, independent of model chat/thinking templates."""
import json
import threading
import time
from urllib.parse import urlsplit, urlunsplit

import requests

FIELDS = ('theme', 'user_requests', 'assistant_claims', 'preferences',
          'decisions', 'unresolved_questions', 'entities')
SCHEMA = {'type': 'object', 'properties': {key: {'type': 'array', 'maxItems': 6,
          'items': {'type': 'string', 'maxLength': 240}} for key in FIELDS},
          'required': list(FIELDS), 'additionalProperties': False}


def complete(session, chat_payload, ollama_url, timeout, cancel_event=None):
    """Stream a bounded JSON completion; cancellation closes stalled response reads."""
    parts = urlsplit(ollama_url)
    url = urlunsplit((parts.scheme, parts.netloc, parts.path.rsplit('/', 1)[0] + '/generate', '', ''))
    payload = {key: chat_payload[key] for key in ('model', 'options', 'keep_alive')}
    payload.update(raw=True, think=False, stream=True, format=SCHEMA,
                   prompt=chat_payload['messages'][0]['content'] + '\nReturn only the JSON object:\n')
    if cancel_event and cancel_event.is_set():
        raise InterruptedError('Compaction cancelled.')
    done = threading.Event()
    response = None
    started = time.monotonic()
    timed_out = threading.Event()
    def watcher():
        while not done.wait(.1):
            if (cancel_event and cancel_event.is_set()) or time.monotonic() - started > timeout:
                if not (cancel_event and cancel_event.is_set()):
                    timed_out.set()
                if response is not None:
                    try:
                        # Shutting down the socket wakes urllib3's blocking read.
                        import socket
                        response.raw._fp.fp.raw._sock.shutdown(socket.SHUT_RDWR)
                    except (AttributeError, OSError):
                        pass
                    response.close()
                return
    try:
        response = session.post(url, json=payload, timeout=(3, timeout), stream=True)
        response.raise_for_status()
        threading.Thread(target=watcher, daemon=True).start()
        chunks = []
        length = 0
        terminal = False
        for line in response.iter_lines():
            if cancel_event and cancel_event.is_set():
                raise InterruptedError('Compaction cancelled.')
            if timed_out.is_set():
                raise ValueError('Summary generation timed out.')
            if not line:
                continue
            item = json.loads(line)
            if item.get('error'):
                raise ValueError('Ollama rejected summary generation.')
            text = item.get('response') or ''
            if not isinstance(text, str):
                raise ValueError('Invalid summary response.')
            length += len(text)
            if length > 24000:
                raise ValueError('Summary exceeded the output size limit.')
            chunks.append(text)
            if item.get('done'):
                terminal = True
                if item.get('done_reason') == 'length':
                    raise ValueError('Summary reached its output-token limit before completion.')
                break
        if cancel_event and cancel_event.is_set():
            raise InterruptedError('Compaction cancelled.')
        if not terminal:
            raise ValueError('Summary stream ended before completion.')
        return {'message': {'content': ''.join(chunks)}}
    except (requests.RequestException, OSError, AttributeError) as exc:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError('Compaction cancelled.') from exc
        raise ValueError('Could not complete the summary request.') from exc
    finally:
        done.set()
        if response is not None:
            response.close()
