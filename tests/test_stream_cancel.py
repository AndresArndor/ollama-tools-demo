import json
import threading
import time
import unittest

import main


class BlockingResponse:
    status_code = 200
    reason = 'OK'
    headers = {}

    def __init__(self):
        self.closed = threading.Event()

    def raise_for_status(self):
        pass

    def iter_lines(self):
        self.closed.wait(3)
        if self.closed.is_set():
            raise main.requests.ConnectionError('stream closed')
        yield json.dumps({'message': {'content': 'too late'}}).encode()

    def close(self):
        self.closed.set()


class Session:
    def __init__(self, response):
        self.response = response

    def post(self, *args, **kwargs):
        return self.response


class StreamCancellationTests(unittest.TestCase):
    def test_cancel_closes_a_stream_blocked_waiting_for_ollama(self):
        response = BlockingResponse()
        cancel = threading.Event()
        outcome = []

        def run():
            try:
                main._ollama_chat_once(Session(response), {
                    'model': 'test', 'messages': [], 'options': {'num_ctx': 4096}
                }, 600, cancel_event=cancel)
            except Exception as exc:
                outcome.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        time.sleep(0.15)
        cancel.set()
        worker.join(1)

        self.assertFalse(worker.is_alive())
        self.assertTrue(response.closed.is_set())
        self.assertEqual(len(outcome), 1)
        self.assertIsInstance(outcome[0], InterruptedError)


if __name__ == '__main__':
    unittest.main()
