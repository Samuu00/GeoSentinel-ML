"""Sceglie le specie (classi) del modello e scrive manifests/classes.csv.

Classi = le specie più osservate nel Sud Italia (osservazioni verificate di iNaturalist in Calabria, Basilicata,
Campania e Sicilia) più tutte le specie del catalogo del backend (R__mushroom_species.sql) e quelle tossiche di
manifests/toxic_candidates.csv. Per ognuna conta le foto
con licenza aperta delle osservazioni verificate in Europa, che sono quelle che si scaricano.

Uso: python scripts/build_classes.py <percorso di R__mushroom_species.sql> [numero di specie del Sud Italia]
"""
import csv
import re
import sys
from pathlib import Path

from inat import LICENSES, get

SOUTH_ITALY = "9323,8763,9703,96908"   # Calabria, Basilicata, Campania, Sicilia
MACROFUNGI = "50814,152032"            # Agaricomycetes, Pezizomycetes
EUROPE = 97391
OUT = Path(__file__).resolve().parent.parent / "manifests" / "classes.csv"


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def find_taxon(name):
    """Specie con quel nome, anche come sinonimo (iNaturalist usa il nome accettato oggi, es. Inosperma erubescens)."""
    results = get("/taxa", q=name, rank="species")["results"]
    return [t for t in results if t["name"] == name or t.get("matched_term") == name]


def catalogue(sql_path):
    """(codice, nome scientifico) delle righe del catalogo."""
    text = Path(sql_path).read_text(encoding="utf-8")
    return re.findall(r"\('([a-z-]+)', '([A-Z][a-z]+ [a-z-]+)'", text)


def main():
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    counts = get("/observations/species_counts", place_id=SOUTH_ITALY, taxon_id=MACROFUNGI,
                 quality_grade="research", rank="species", per_page=500)["results"]
    classes = {}
    for c in counts[:top_n]:
        t = c["taxon"]
        classes[t["name"]] = {"taxon_id": t["id"], "south_italy_obs": c["count"], "reason": "south-italy-top"}
    by_name = {c["taxon"]["name"]: c for c in counts}
    for code, name in catalogue(sys.argv[1]):
        if name in classes:
            classes[name]["reason"] += "+catalogue"
            continue
        found = by_name.get(name)
        if found is None:
            hits = find_taxon(name)
            if not hits:
                print(f"! {name}: non trovata su iNaturalist", file=sys.stderr)
                continue
            taxon_id, obs = hits[0]["id"], 0
        else:
            taxon_id, obs = found["taxon"]["id"], found["count"]
        classes[name] = {"taxon_id": taxon_id, "south_italy_obs": obs, "reason": "catalogue"}

    # Specie tossiche da non lasciare fuori anche se poco osservate al Sud: ognuna deve avere una fonte prima
    # dell'addestramento (colonna source di toxic_candidates.csv).
    extra = OUT.parent / "toxic_candidates.csv"
    if extra.exists():
        for row in csv.DictReader(extra.open(encoding="utf-8")):
            name = row["scientific_name"]
            if name in classes:
                continue
            hits = find_taxon(name)
            if not hits:
                print(f"! {name}: non trovata su iNaturalist", file=sys.stderr)
                continue
            obs = by_name[name]["count"] if name in by_name else 0
            classes[name] = {"taxon_id": hits[0]["id"], "south_italy_obs": obs, "reason": "toxic-candidate"}

    for name, c in classes.items():
        c["europe_photos"] = get("/observations", taxon_id=c["taxon_id"], place_id=EUROPE, quality_grade="research",
                                 photo_license=",".join(LICENSES), per_page=0)["total_results"]
        print(f"{name:40s} sud={c['south_italy_obs']:4d} europa={c['europe_photos']:6d} {c['reason']}")

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "scientific_name", "inat_taxon_id", "south_italy_obs", "europe_open_photos", "reason"])
        for name, c in sorted(classes.items()):
            w.writerow([slug(name), name, c["taxon_id"], c["south_italy_obs"], c["europe_photos"], c["reason"]])
    print(f"{len(classes)} classi in {OUT}")


if __name__ == "__main__":
    main()
