"""Scarica le foto delle classi di manifests/classes.csv e scrive manifests/photos.csv (autore, licenza, URL).

Per ogni specie: fino a 300 osservazioni verificate in Europa con foto a licenza aperta, una foto per osservazione
(più osservazioni diverse = più varietà di luce, età e sfondo). Le specie con meno di SMALL_CLASS osservazioni
(soprattutto tossiche rare) prendono tutte le foto aperte di ogni osservazione: nel notebook le foto in più vanno
solo in addestramento, validazione e test ne tengono una per osservazione. Le foto di manifests/excluded.csv
(duplicati, etichette dubbie) non si scaricano e non entrano in photos.csv. Le foto vanno in
data/images/<codice>/<id foto>.jpg, nella misura "medium" (lato lungo 500 px), sufficiente per allenare a 224-384 px.
Si può interrompere e rilanciare: l'elenco di ogni specie è salvato in data/meta e le foto già scaricate si saltano.

Uso: python scripts/download_photos.py [foto per specie, default 300]
"""
import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inat import API_V2, HEADERS, LICENSES, get

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EUROPE = 97391
SMALL_CLASS = 100


def observations(taxon_id, limit):
    """Foto a licenza aperta delle osservazioni più recenti, fino a limit osservazioni (vedi SMALL_CLASS)."""
    found, below = [], None
    while len(found) < limit:
        params = dict(taxon_id=taxon_id, place_id=EUROPE, quality_grade="research", photo_license=",".join(LICENSES),
                      per_page=200, order_by="id", order="desc",
                      fields="id,user.login,photos.id,photos.url,photos.license_code,photos.attribution")
        if below:
            params["id_below"] = below
        results = get("/observations", base=API_V2, **params)["results"]
        if not results:
            break
        for o in results:
            ok = [p for p in o.get("photos", []) if p.get("license_code") in LICENSES]
            if ok:
                # L'osservatore serve a dividere i dati per autore (ADR-0030): niente foto dello stesso autore in
                # addestramento e in test.
                found.append([{"observation_id": o["id"], "observer": o["user"]["login"], "photo_id": p["id"],
                               "license": p["license_code"],
                               "attribution": p.get("attribution", ""),
                               "url": p["url"].replace("/square.", "/medium.")} for p in ok])
        below = results[-1]["id"]
    found = found[:limit]
    return [p for obs in found for p in (obs if len(found) < SMALL_CLASS else obs[:1])]


def fetch(job):
    url, path = job
    if path.exists():
        return True
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
            data = r.read()
        path.write_bytes(data)
        return True
    except Exception:
        return False


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    classes = list(csv.DictReader((ROOT / "manifests" / "classes.csv").open(encoding="utf-8")))
    excluded = {int(r["photo_id"]) for r in csv.DictReader((ROOT / "manifests" / "excluded.csv").open(encoding="utf-8"))}
    (DATA / "meta").mkdir(parents=True, exist_ok=True)
    rows, failed = [], 0
    # 16 download insieme: il limite è la latenza di ogni richiesta, non la banda (misurato: 4 → 16 connessioni, da
    # circa 1 a 10 foto al secondo). Le foto stanno nel bucket pubblico di iNaturalist su AWS, non sui suoi server.
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, c in enumerate(classes, 1):
            meta = DATA / "meta" / f"{c['code']}.json"
            if meta.exists():
                photos = json.loads(meta.read_text(encoding="utf-8"))
            else:
                photos = observations(int(c["inat_taxon_id"]), limit)
                meta.write_text(json.dumps(photos), encoding="utf-8")
            photos = [p for p in photos if p["photo_id"] not in excluded]
            folder = DATA / "images" / c["code"]
            folder.mkdir(parents=True, exist_ok=True)
            # Estensione dall'URL (jpg nella quasi totalità, a volte png o jpeg)
            jobs = [(p["url"], folder / f"{p['photo_id']}.{p['url'].rsplit('.', 1)[-1].lower()}") for p in photos]
            ok = list(pool.map(fetch, jobs))
            failed += ok.count(False)
            for p, (_, path), good in zip(photos, jobs, ok):
                if good:
                    rows.append({"code": c["code"], **p, "file": path.relative_to(DATA).as_posix()})
            print(f"[{i}/{len(classes)}] {c['scientific_name']}: {sum(ok)}/{len(photos)}", flush=True)

    with (ROOT / "manifests" / "photos.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["code", "observation_id", "observer", "photo_id", "license", "attribution", "url", "file"])
        w.writeheader()
        w.writerows(rows)
    print(f"Fatto: {len(rows)} foto, {failed} non scaricate (rilanciare per riprovare)")


if __name__ == "__main__":
    main()
