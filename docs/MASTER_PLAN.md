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
- **Il codice lo scrive l'utente** (notebook compreso); Claude prepara il piano e revisiona. Niente attribuzioni a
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
├── notebooks/train.ipynb     addestramento su Colab o Kaggle
├── data/                     (fuori da git) images/<codice>/<id>.jpg, meta/, download.log
└── models/                   (fuori da git) mushrooms-<versione>.onnx, labels.json, metriche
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
- [ ] repository privato con script e manifesti
- [ ] dati raggiungibili dal notebook

### F4 — Notebook di addestramento (`notebooks/train.ipynb`, scritto dall'utente)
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
   - classi sbilanciate (da 8 a 300 foto): `WeightedRandomSampler` o pesi nella loss;
   - salvataggio del modello migliore sulla validazione (accuratezza e richiamo delle mortali).
6. **Prova breve prima di quella vera:** poche classi e una o due epoche, per controllare che il notebook arrivi fino
   all'esportazione.

**Checkpoint:**
- [ ] divisione per osservatore salvata, nessun osservatore in due parti
- [ ] prova breve fino all'esportazione senza errori
- [ ] addestramento completo con le curve di loss e accuratezza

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
- [ ] tabella delle metriche sul test, con il richiamo delle mortali a parte
- [ ] soglia scelta e motivata
- [ ] matrice di confusione delle coppie pericolose

### F6 — Esportazione
- `torch.onnx.export` con opset 17 e ingresso `1×3×224×224`; verifica con `onnxruntime` che le uscite coincidano con
  quelle di PyTorch (differenza massima piccola).
- Quantizzazione int8 con `onnxruntime.quantization.quantize_static`, calibrata su un centinaio di immagini di
  validazione (per le reti convoluzionali è meglio della dinamica). Accuratezza e richiamo delle mortali misurati di
  nuovo dopo la quantizzazione.
- `labels.json` accanto al modello:

  ```json
  {
    "version": "2026-12-xx.1",
    "input": { "width": 224, "height": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225] },
    "threshold": 0.0,
    "classes": ["aleuria-aurantia", "amanita-caesarea", "..."]
  }
  ```

  L'indice in `classes` è quello dell'uscita del modello; i codici sono gli stessi del catalogo del backend. I valori
  di `mean`, `std` e `threshold` vengono dal notebook, quelli sopra sono di esempio.

**Checkpoint:**
- [ ] `models/mushrooms-<versione>.onnx` int8 di pochi MB
- [ ] metriche prima e dopo la quantizzazione
- [ ] `labels.json` con versione, ingresso, soglia e classi

### F7 — Consegna a backend e app
- **Backend (M14.4, scritto dall'utente, revisionato da Claude):** il modello e `labels.json` su MinIO; una rotta
  con la versione e l'URL firmato per scaricarli; schede delle specie estese alle classi del modello, ognuna con la sua
  fonte in `R__mushroom_species.sql` (una `V25__...` se cambia lo schema).
- **App (M14.5 / M16 del piano mobile):** `MushroomClassifier` con `expect`/`actual` e ONNX Runtime Mobile (Android
  e iOS), stessa preparazione dell'immagine del notebook (ridimensionamento, ritaglio, media e deviazione standard),
  schermata dei risultati con gli avvisi, modello aggiornato quando cambia la versione.
- Un test dell'app controlla che "commestibile" non compaia mai nei risultati.

**Checkpoint:**
- [ ] il backend serve modello e versione
- [ ] l'app riconosce offline la stessa foto con la stessa classe del notebook
- [ ] nessun "commestibile" nei risultati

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
- La seconda opinione dal backend con un modello più grande resta fuori da M14.
