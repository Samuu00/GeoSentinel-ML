"""Accesso minimo all'API di iNaturalist: una richiesta al secondo, come chiedono le linee guida dell'API."""
import json
import time
import urllib.parse
import urllib.request

API = "https://api.inaturalist.org/v1"
# La v2 accetta "fields": per le osservazioni restituisce solo i campi chiesti (90 KB invece di 18 MB per 200).
API_V2 = "https://api.inaturalist.org/v2"
# Nessun dato personale nell'User-Agent: un nome generico del client.
HEADERS = {"User-Agent": "thesis-dataset-builder/0.1"}
# Licenze accettate per le foto: riuso per una tesi (non commerciale) con attribuzione.
LICENSES = ("cc0", "cc-by", "cc-by-nc")
_last = 0.0


def get(path, base=API, **params):
    """GET sull'API con al massimo una richiesta al secondo e tre tentativi sugli errori temporanei."""
    global _last
    url = f"{base}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(3):
        wait = 1.0 - (time.monotonic() - _last)
        if wait > 0:
            time.sleep(wait)
        _last = time.monotonic()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
