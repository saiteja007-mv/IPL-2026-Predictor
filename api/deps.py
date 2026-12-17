from fastapi import Request

from ipl_core.artifacts import Bundle


def get_bundle(request: Request) -> Bundle:
    return request.app.state.store.get()
