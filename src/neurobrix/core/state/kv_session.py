"""Serving session turn decorator (pure Python)."""
from __future__ import annotations

import functools


def session_turn_steps(execute_steps):
    """Decorates a flow handler's `execute_steps(self, kv_session)`, a generator (one yield per unit of work): the request's
    session (`self.ctx.kv_session`, None for every other request) is handed in, and a turn that fails, or is closed before
    it ends (a cancelled request), leaves the session holding nothing."""
    @functools.wraps(execute_steps)
    def run(self):
        kv_session = getattr(self.ctx, "kv_session", None)
        try:
            return (yield from execute_steps(self, kv_session))
        except BaseException:
            if kv_session is not None:
                kv_session.forget()
            raise
    return run
