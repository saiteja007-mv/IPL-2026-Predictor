"""Thin Supabase REST client. Forwards the user's own JWT so row-level security decides access."""
import httpx


class SessionExpired(Exception):
    pass


class SupabaseUnavailable(Exception):
    pass


class SupabaseClient:
    def __init__(self, url: str, anon_key: str, transport: httpx.BaseTransport | None = None):
        self._url = url.rstrip("/")
        self._anon_key = anon_key
        self._http = httpx.Client(transport=transport, timeout=10.0)

    def _headers(self, token: str, extra: dict | None = None) -> dict:
        h = {"apikey": self._anon_key, "Authorization": f"Bearer {token}"}
        if extra:
            h.update(extra)
        return h

    def _request(self, method: str, path: str, token: str, **kw) -> httpx.Response:
        extra = kw.pop("extra_headers", None)
        try:
            resp = self._http.request(method, f"{self._url}{path}", headers=self._headers(token, extra), **kw)
        except httpx.HTTPError as e:
            raise SupabaseUnavailable(type(e).__name__) from None
        if resp.status_code == 401:
            raise SessionExpired()
        if resp.status_code >= 400:
            raise SupabaseUnavailable(f"status {resp.status_code}")
        return resp

    def _json(self, method: str, path: str, token: str, **kw):
        resp = self._request(method, path, token, **kw)
        try:
            return resp.json()
        except ValueError:
            raise SupabaseUnavailable("non-JSON response") from None

    def get_user(self, token: str) -> dict:
        data = self._json("GET", "/auth/v1/user", token)
        if not isinstance(data, dict) or "id" not in data:
            raise SupabaseUnavailable("bad user payload")
        return {"id": str(data["id"])}

    def list_predictions(self, token: str) -> list[dict]:
        data = self._json("GET", "/rest/v1/predictions?select=*&order=created_at.desc", token)
        if not isinstance(data, list):
            raise SupabaseUnavailable("bad list payload")
        return data

    def insert_prediction(self, token: str, row: dict) -> dict:
        data = self._json("POST", "/rest/v1/predictions", token, json=row,
                          extra_headers={"Prefer": "return=representation"})
        if isinstance(data, list):
            if not data:
                raise SupabaseUnavailable("empty insert result")
            data = data[0]
        return data

    def delete_prediction(self, token: str, id: int) -> None:
        self._request("DELETE", f"/rest/v1/predictions?id=eq.{int(id)}", token)
