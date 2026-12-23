"""Nonblocking completion messages between the local vLLM worker and scheduler."""

import json
import socket


class CompletionMailbox:
    def __init__(self, name, *, receiver):
        self._address = "\0" + name
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self._socket.setblocking(False)
            if receiver:
                self._socket.bind(self._address)
        except BaseException:
            self._socket.close()
            raise

    def publish(self, request, generation):
        try:
            self._socket.sendto(json.dumps((request, generation)).encode(), self._address)
        except OSError:
            # vLLM's model output still carries the completion.
            pass

    def ready(self, pending):
        while True:
            try:
                message = self._socket.recv(65536)
            except BlockingIOError:
                return
            try:
                request, generation = json.loads(message)
            except (ValueError, TypeError):
                continue
            if isinstance(request, str) and type(generation) is int and pending.get(request) == generation:
                del pending[request]
                yield request

    def close(self):
        self._socket.close()
