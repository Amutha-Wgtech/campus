"""Analytics metrics and incident logging helper."""

def post_sample(model_key: str, run_id: str, zone_id: str, zone_name: str, sample: dict):
    pass

class IncidentLog:
    def __init__(self, model_key: str, run_id: str):
        self.model_key = model_key
        self.run_id = run_id
        self._open_incidents = {}
        self.history = []

    def open(self, zid: str, zname: str, kind: str, now: float):
        self._open_incidents[(zid, kind)] = (zname, now)

    def close(self, zid: str, kind: str, now: float):
        entry = self._open_incidents.pop((zid, kind), None)
        if entry:
            zname, start = entry
            self.history.append({
                "zone_id": zid,
                "zone_name": zname,
                "kind": kind,
                "start": start,
                "end": now,
                "duration": now - start,
            })

    def point(self, zid: str, zname: str, kind: str, now: float, peak: float = 0.0, meta: dict = None):
        self.history.append({
            "zone_id": zid,
            "zone_name": zname,
            "kind": kind,
            "time": now,
            "peak": peak,
            "meta": meta or {},
        })
