# GeoSentinel-ML — Piano

Riconoscimento dei funghi da una foto, sul telefono e senza rete, per l'app GeoSentinel. È la M14 del backend e la M16
dell'app; le decisioni sono nell'ADR-0030 del backend (`GeoSentinel-Backend/docs/adr/0030-riconoscimento-dei-funghi.md`).

## 0. Regole

- **Mai un via libera.** Il modello indica le specie probabili, non dice mai se un fungo è commestibile. L'app mostra
  le tre più probabili con la confidenza, i sosia tossici e il rimando all'ispettorato micologico dell'ASL; sotto la
  soglia risponde "non riconosciuto".
- **Niente specie a memoria.** Ogni specie tossica aggiunta a mano ha una fonte in `manifests/toxic_candidates.csv`;
  senza fonte esce dalle classi.
- **Foto e modelli fuori da git** (`data/`, `models/`): si rigenerano dai manifesti e dal notebook. In git vanno
  script, manifesti, notebook e documenti.
- **Il codice lo scrive l'utente**; Claude prepara il piano e revisiona. Eccezioni chieste dall'utente: script del
  dataset (F1, F2) e notebook (F4–F6), scritti da Claude. Niente attribuzioni a
  Claude nei commit.
- La metrica che conta di più è il **richiamo delle specie mortali**, riportato sempre a parte e mai nascosto nella
  media.

## 1. Struttura

```
GeoSentinel-ML/
├── docs/MASTER_PLAN.md       questo piano
├── manifests/
│   ├── classes.csv           classi: codice, nome scientifico, taxon iNaturalist, osservazioni al Sud, foto, motivo
│   ├── toxic_candidates.csv  specie tossiche aggiunte a mano, con la fonte
│   ├── excluded.csv          foto escluse (duplicati, etichette dubbie), saltate dal downloader
│   └── photos.csv            ogni foto: codice, osservazione, osservatore, licenza, autore, URL, file
├── scripts/                  inat.py, build_classes.py, download_photos.py
├── notebooks/
│   ├── train.ipynb           addestramento, valutazione ed esportazione (Kaggle, GPU)
│   └── quantize.ipynb        confronto fp32 / fp16 / int8 e scelta del formato (Kaggle, CPU)
├── data/                     (fuori da git) images/<codice>/<id>.jpg, meta/, download.log
└── models/                   (fuori da git) mushrooms-<versione>.onnx, labels.json, formats.csv, split.csv,
                              test_recall.csv, history.csv
```

## 2. Fasi

### F1 — Classi e dataset (08/12, scritto da Claude su richiesta)
- `build_classes.py`: le 100 specie più osservate nel Sud Italia (osservazioni verificate di iNaturalist in Calabria,
  Basilicata, Campania e Sicilia; classi Agaricomycetes e Pezizomycetes), più le 11 del catalogo del backend e le
  tossiche di `toxic_candidates.csv`: 114 classi, **113 dopo F2**. Accetta i sinonimi (es. *Inocybe erubescens* = *Inosperma
  erubescens*).
- `download_photos.py`: osservazioni verificate in Europa, licenze CC0 / CC BY / CC BY-NC, una foto per
  osservazione, al massimo 300 per specie, misura "medium" (lato lungo 500 px). API v2 con `fields` (90 KB per 200
  osservazioni invece di 18 MB), 16 download in parallelo dal bucket pubblico di iNaturalist su AWS. Interrompibile.

**Checkpoint:**
- [x] `classes.csv` con 114 classi
- **Non rilanciare `build_classes.py`:** la classifica di iNaturalist cambia nel tempo e sostituirebbe specie sotto un
  dataset già scaricato. Le classi si correggono a mano in `classes.csv` (come in F2).
- [x] download finito (08/12): 32.079 foto, 0 non scaricate, circa 4,8 GB
- [x] `photos.csv` con osservatore, autore e licenza di ogni foto: 9.947 osservatori; licenze CC BY-NC 27.951,
  CC BY 3.117, CC0 1.007

### F2 — Pulizia e fonti (08/12, scritta da Claude su richiesta)
- **Fonti delle specie tossiche**, tutte trovate (nessuna tolta), citate in `toxic_candidates.csv` con le pagine
  stampate:
  - Ministero della Salute, *I funghi: guida alla prevenzione delle intossicazioni*, a cura di F. Assisi (Centro
    Antiveleni di Milano), ristampa del 2015 (la stessa che cita il catalogo del backend); pp. 10–13, specie
    responsabili delle sindromi;
  - Siniscalco C., Bianco P.M., Floccia F., Campana L. (Eds), 2020. *Memorie del "Progetto Speciale Funghi"*, vol. I
    *Micotossicologia da funghi superiori. Sintomi e terapia*. ISPRA, Quaderni Natura e Biodiversità n. 15/2020,
    ISBN 978-88-448-1025-2.
  
  *Lepiota brunneoincarnata* e *Inocybe erubescens* le cita solo ISPRA. I sinonimi vengono da ISPRA: *Entoloma
  sinuatum* = *E. lividum*, *Galerina marginata* = *G. autumnalis*, *Inocybe erubescens* = *I. patouillardii*,
  *Clitocybe dealbata* sensu auct. mult. = *C. rivulosa*.
- **Immagini:** tutte aperte con PIL, nessuna illeggibile. Cinque sono RGBA: il notebook converte in RGB
  (`.convert("RGB")`).
- **Esclusioni in `manifests/excluded.csv`** (31 foto), saltate dal downloader, così un nuovo download non le
  riporta:
  - 28 duplicati identici nella stessa specie: la stessa immagine caricata in due osservazioni, che altrimenti
    potrebbe finire sia in addestramento sia in test;
  - 2 foto identiche in due specie diverse (*Amanita citrina* e *Neoboletus erythropus*, stesso autore): una delle
    due etichette è sbagliata, quindi escluse entrambe;
  - 1 striscia di 500×142 px.
- **Classi con poche foto:**
  - *Clitocybe dealbata* (8 foto) diventa `clitocybe-rivulosa` (taxon 1525557, 232 osservazioni). Per ISPRA sono
    la stessa specie.
  - *Tricholoma stans* (13 foto, nessuna al Sud) è tolta: non è tossica, e con la divisione per osservatore
    resterebbero circa 2 foto di test.
  - Le specie con meno di 100 osservazioni (`SMALL_CLASS` nel downloader) prendono tutte le foto aperte di ogni
    osservazione. Ne beneficiano le tossiche rare: *Amanita verna* 103 foto, *Cortinarius orellanus* 72, *Inocybe
    erubescens* 219, *Lepiota brunneoincarnata* 217. Le foto in più vanno solo in addestramento; validazione e test
    tengono una foto per osservazione (`drop_duplicates("observation_id")`).
- **Risultato:** 113 classi, 32.639 foto, file sul disco e righe di `photos.csv` coincidono.

**Checkpoint:**
- [x] ogni specie tossica con la fonte, o tolta
- [x] nessuna immagine illeggibile
- [x] elenco finale delle classi deciso e scritto in `classes.csv`

### F3 — Repository e dati per l'addestramento
- `GeoSentinel-ML` privato su GitHub; commit di script, manifesti, piano e (poi) notebook.
- `data/images` e `manifests/photos.csv` compressi e caricati su Google Drive (Colab) o come dataset privato di
  Kaggle (30 ore di GPU a settimana).

**Checkpoint:**
- [x] repository privato con script e manifesti
- [x] dati raggiungibili dal notebook: dataset privato su Kaggle, 32.639 foto trovate, nessuna mancante (08/12)

### F4 — Notebook di addestramento (`notebooks/train.ipynb`, scritto da Claude su richiesta, 08/12)
1. **Ambiente:** GPU T4 (Colab) o P100/T4 (Kaggle); `timm`, `onnx`, `onnxruntime`. Seme fisso per riprodurre la
   divisione.
2. **Divisione per osservatore:** per ogni specie gli osservatori (colonna `observer`), non le singole foto, vanno in
   addestramento, validazione e test (70/15/15). Le foto dello stesso autore non finiscono in parti diverse, così
   l'accuratezza misurata è onesta. La divisione si salva in un CSV, per riusarla uguale.
3. **Trasformazioni:**
   - addestramento: `RandomResizedCrop(224, scale=(0.6, 1))`, ribaltamento orizzontale, variazione leggera del
     colore (il colore conta per i funghi: niente cambi forti di tinta);
   - validazione e test: `Resize(256)` e `CenterCrop(224)`;
   - media e deviazione standard da `timm.data.resolve_data_config`;
   - ogni immagine aperta con `.convert("RGB")` (cinque sono RGBA).
4. **Modello pre-addestrato:** `timm.create_model("mobilenetv3_large_100", pretrained=True, num_classes=N)`; come
   confronto `efficientnet_b0`. I pesi vengono da ImageNet: forme e colori generici li conosce già, si insegnano solo
   le specie.
5. **Addestramento in due fasi:**
   - fase 1: rete congelata tranne il classificatore, 3–5 epoche, AdamW con learning rate 1e-3;
   - fase 2: tutto sbloccato, 15–25 epoche, learning rate 1e-4 con discesa graduale (cosine), `label_smoothing=0.1`,
     batch 64, mixed precision (`torch.autocast`);
   - classi sbilanciate (da circa 50 a 210 foto in addestramento): `WeightedRandomSampler` con peso 1/√n;
   - salvataggio del modello migliore sulla validazione, per richiamo medio.
6. **Prova breve prima di quella vera:** poche classi e una o due epoche, per controllare che il notebook arrivi fino
   all'esportazione.

**Checkpoint:**
- [x] divisione per osservatore salvata, nessun osservatore in due parti: 22.657 / 4.951 / 4.899 foto
- [x] prova breve fino all'esportazione senza errori
- [x] addestramento completo con le curve di loss e accuratezza: 4 + 20 epoche su una T4, circa 50 minuti; la
  validazione si ferma a 0,805 dall'epoca 13 (`history.csv`)

### F5 — Valutazione (per la tesi)
- Sul test: accuratezza top-1 e top-5, richiamo per classe e richiamo medio.
- **Richiamo delle specie mortali**, una per una (*Amanita phalloides*, *verna*, *virosa*, *Lepiota
  brunneoincarnata*, *Galerina marginata*, *Cortinarius orellanus*, ...), riportato come conteggio con
  l'intervallo di Wilson al 95% (es. 5/6, 0,44–0,97), non come percentuale secca: alcune hanno meno di 10 foto di
  test.
- Matrice di confusione sulle coppie pericolose: specie tossiche contro commestibili simili (es. *A. phalloides*
  contro *Russula* verdi, *A. pantherina* contro *A. rubescens*, *Omphalotus olearius* contro *Cantharellus*).
- **Soglia di "non riconosciuto"** scelta sulla validazione, guardando la probabilità più alta: quanti errori ferma e
  quante risposte giuste perde. La soglia si applica poi al test, senza ritoccarla.
- Opzionale: calibrazione con temperature scaling, così la confidenza mostrata ha un significato.
- Confronto MobileNetV3 contro EfficientNet-B0 (accuratezza, dimensione, tempo su CPU).

**Checkpoint:**
- [x] tabella delle metriche sul test, con il richiamo delle mortali a parte
- [x] soglia scelta e motivata
- [x] errori sulle coppie pericolose (elenco degli scambi con le mortali al posto della matrice completa)
- [ ] confronto con EfficientNet-B0 (facoltativo, per la tesi)

**Risultati sul test (modello `2026-12-08.1`, 4.899 foto, una per osservazione, autori mai visti):**

| metrica | valore |
|---|---|
| top-1 / top-5 | 0,806 / 0,947 |
| richiamo medio | 0,809 |
| soglia di "non riconosciuto" (scelta sulla validazione: risposte giuste ≥ 90%) | 0,33 |
| con la soglia | risponde all'82% delle foto, giuste l'89,5% |

| specie mortale | giuste / foto di test | IC 95% |
|---|---|---|
| *Amanita phalloides* | 30/40 | 0,60–0,86 |
| *Amanita verna* | 4/6 | 0,30–0,90 |
| *Amanita virosa* | 46/51 | 0,79–0,96 |
| *Galerina marginata* | 35/43 | 0,67–0,90 |
| *Lepiota brunneoincarnata* | 6/8 | 0,41–0,93 |
| *Cortinarius orellanus* | 4/4 | 0,51–1,00 |

- **Gli errori più gravi:** *A. phalloides* scambiata per specie commestibili (*Russula virescens* 2 volte,
  *A. caesarea* 1), cioè gli scambi delle intossicazioni vere. Per questo l'app avvisa quando una mortale compare
  tra le prime tre, non solo quando è la prima (F7).
- **Le classi più deboli** (`test_recall.csv`): *Boletus edulis* 0,43 (confuso con gli altri porcini),
  *Pleurotus eryngii* 0,45, *Psilocybe serbica* 0,53, *Cyclocybe cylindracea* 0,55.

### F6 — Esportazione (`train.ipynb` e `notebooks/quantize.ipynb`, scritti da Claude su richiesta, 09/12)
- `torch.onnx.export` con opset 17 e ingresso `N×3×224×224`: la differenza massima dalle uscite di PyTorch è circa
  5e-6.
- **Formato scelto: fp16** (`quantize.ipynb`, che confronta i formati sul test senza riaddestrare; `formats.csv`):

  | formato | MB | top-1 | mortali giuste (su 152) | ms per foto, CPU |
  |---|---|---|---|---|
  | fp32 | 17,4 | 0,807 | 125 | 6,2 |
  | **fp16** | **8,7** | **0,806** | **125** | 6,3 |
  | int8 statica, Percentile (primo strato, `conv_head` e classificatore in fp32) | 8,9 | 0,732 | 106 | 21,1 |
  | int8 statica, MinMax | 4,8 | 0,543 | 69 | 21,5 |
  | int8 statica, Entropy | 8,9 | 0,545 | 68 | 20,8 |
  | int8 dinamica | 4,6 | 0,129 | 7 | 83,6 |

  La quantizzazione int8 dopo l'addestramento non regge con MobileNetV3: le sue attivazioni hanno picchi rari che
  rovinano la scala a 8 bit, e su CPU l'int8 è anche più lento (converte avanti e indietro a ogni strato). Il fp16
  dimezza il file senza perdite. Dove il telefono non calcola in fp16, ONNX Runtime converte i pesi in fp32 al
  caricamento: il formato serve soprattutto a dimezzare il download. La quantizzazione durante l'addestramento (QAT)
  non serve con 8,7 MB.
- `labels.json` accanto al modello (valori veri della versione `2026-12-08.1`):

  ```json
  {
    "version": "2026-12-08.1",
    "model": "mobilenetv3_large_100",
    "input": { "width": 224, "height": 224, "resize": 256, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225] },
    "threshold": 0.33,
    "format": "fp16",
    "classes": ["aleuria-aurantia", "amanita-caesarea", "..."]
  }
  ```

  L'indice in `classes` è quello dell'uscita del modello; i codici sono gli stessi del catalogo del backend. L'app
  prepara l'immagine come il notebook: lato corto a `resize`, ritaglio centrale `width × height`, valori in [0, 1],
  poi media e deviazione standard per canale.

**Checkpoint:**
- [x] `models/mushrooms-2026-12-08.1.onnx` fp16 da 8,7 MB (al posto di un int8 di pochi MB, vedi sopra)
- [x] metriche di ogni formato sul test (`formats.csv`)
- [x] `labels.json` con versione, ingresso, soglia, formato e classi

### F7 — Consegna a backend e app
- **Backend (M14.4 del piano del backend, scritto dall'utente, revisionato da Claude):**
  - si caricano su MinIO, con `mc cp` in `mushroom-models/<versione>/`, il modello e il suo `labels.json`;
  - un ADMIN registra la versione (`POST /api/v1/mushroom-models`: il backend controlla le classi e calcola lo
    SHA-256) e la attiva (`PUT /{version}/active`); tabella `mushroom_models` in `V25`;
  - l'app legge `GET /api/v1/mushroom-models/current`: versione, URL firmato, hash, preparazione dell'immagine,
    soglia e una scheda ridotta per ogni classe (nome, pericolosità `TOXIC`/`DEADLY` con la fonte, sosia), mai la
    commestibilità;
  - le schede ridotte delle classi fuori dal catalogo stanno in `R__mushroom_model_classes.sql`: per le tossiche le
    fonti sono quelle di `manifests/toxic_candidates.csv` (Ministero della Salute, ISPRA QNB 15/2020).
- **App (M14.5 / M16 del piano mobile):** `MushroomClassifier` con `expect`/`actual` e ONNX Runtime Mobile (Android
  e iOS), stessa preparazione dell'immagine del notebook (ridimensionamento, ritaglio, media e deviazione standard),
  schermata dei risultati con gli avvisi, modello aggiornato quando cambia la versione.
- **Avviso sulle mortali:** se una specie mortale compare tra le prime tre, anche con una probabilità bassa o sotto la
  soglia, l'app lo dice in modo evidente (il modello scambia a volte *A. phalloides* per *Russula virescens* e
  *A. caesarea*, vedi F5).
- Un test dell'app controlla che "commestibile" non compaia mai nei risultati.

**Checkpoint:**
- [ ] il backend serve modello e versione
- [ ] l'app riconosce offline la stessa foto con la stessa classe del notebook
- [ ] nessun "commestibile" nei risultati
- [ ] avviso quando una mortale è tra le prime tre

### F8 — Tesi
- Descrizione del dataset (fonte, licenze, numero di foto per classe, divisione per osservatore) con le attribuzioni
  di `photos.csv`.
- Metriche di F5, limiti dichiarati (foto soprattutto del Centro-Nord Europa, specie tossiche con poche foto, specie
  fuori dalle classi), scelte dell'ADR-0030.

## 3. Ordine

```
F1 (download) → F2 (pulizia e fonti) → F3 (repository e dati) → F4 (notebook, prima la prova breve)
  → F5 (valutazione) → F6 (esportazione) → F7 (backend e app) → F8 (tesi)
```

## 4. Limiti noti

- Una specie fuori dalle 113 classi viene comunque scambiata per una di esse: soglia e "non riconosciuto" riducono
  il rischio ma non lo tolgono.
- Le licenze CC BY-NC permettono la tesi, non un uso commerciale.
- Non tutte le specie del catalogo del backend sono tra le classi (*Tricholoma stans* è tolta in F2): il modello
  può non riconoscere una specie che l'app descrive.
- Le specie mortali hanno poche foto di test (da 4 a 51): i loro intervalli di confidenza sono larghi.
- La seconda opinione dal backend con un modello più grande resta fuori da M14.
