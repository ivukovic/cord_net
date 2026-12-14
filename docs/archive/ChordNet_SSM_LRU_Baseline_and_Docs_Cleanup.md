# ChordNet — odluka o SSM/LRU baselineu i uklanjanju duplikata

**Status:** predložena dokumentacijska izmjena  
**Datum:** 2026-12-12  
**Namjena:** uvrstiti u `docs/CHORDNET.md`, registar sukoba (dio B) i plan Faze 3.

---

## 1. Odluka: SSM/LRU baseline je obvezan

SSM/LRU baseline mora biti dio glavnog eksperimentalnog plana. GRU i mali causal Transformer nisu dovoljni za poštenu procjenu ChordNeta jer ne izoliraju dovoljno dobro doprinos oscilatorne dinamike.

Najvažnije pitanje nije samo može li ChordNet učiti, nego donose li rezonancija, dinamičko sprezanje i fazne značajke mjerljivu korist u odnosu na jednostavniji oscilatorni state-space model.

### Obvezne usporedne konfiguracije

| Model | Što izolira |
|---|---|
| Oscillator SSM / LRU | Osnovnu oscilatornu dinamiku i prijenos stanja bez ChordNetova rezonantnog usmjeravanja |
| ChordNet bez rezonancije i dinamičkog sprezanja | Doprinos preostalih ChordNet komponenti uz uklanjanje ključnog mehanizma usmjeravanja |
| Puni ChordNet | Rezonanciju, dinamičko sprezanje, fazne značajke i selektivnu memoriju |

Dodatni referentni modeli:

- GRU — klasični rekurentni baseline.
- Mali causal Transformer — attention baseline.

SSM/LRU mora biti usporediv po broju parametara, ali i po računalnom budžetu. Usporedba samo po broju parametara nije dovoljna.

### Obvezne metrike

Za svaki model bilježiti:

- broj parametara;
- trening FLOPs, ako ih je moguće pouzdano procijeniti;
- vrijeme treninga i inferencije;
- throughput u tokenima u sekundi;
- vršnu zauzetost VRAM-a;
- kvalitetu zadatka: loss, točnost i metrike specifične za eksperiment;
- duljinu sekvence i poziciju upita;
- skaliranje performansi s duljinom sekvence.

Za ChordNet dodatno bilježiti:

- stabilnost integracije;
- spektar i raspodjelu frekvencija;
- energiju i prigušenje;
- statistike rezonantnog gatea i sprezanja;
- doprinos faznih značajki;
- ponašanje memorijskih read/write/erase gateova.

---

## 2. Registar sukoba — dio B

Dodati sljedeći rizik:

### B-SSM — nije izoliran doprinos oscilatorne dinamike

**Rizik:** linearni prigušeni oscilator može se zapisati kao state-space sustav s kompleksnim vlastitim vrijednostima. ChordNet bez nelinearnog i dinamičkog sprezanja stoga je blizak dijagonalnim SSM pristupima. Ako se ChordNet usporedi samo s GRU-om i Transformerom, ne možemo znati donosi li rezonantno sprezanje stvarnu prednost ili rezultat uglavnom proizlazi iz oscilatornog SSM jezgra.

**Posljedica:** moguće je pogrešno pripisati doprinos rezonanciji, faznim značajkama ili dinamičkom sprezanju, iako bi sličan rezultat postigao jednostavniji SSM/LRU.

**Ublažavanje:**
1. Uvesti oscillator SSM/LRU kao obvezan baseline.
2. Usporediti puni ChordNet s kontroliranom ablacijom bez rezonancije i dinamičkog sprezanja.
3. Uskladiti parametarski i računalni budžet.
4. Objaviti rezultate po duljini sekvence, throughputu i vršnoj VRAM potrošnji.
5. Ne pripisivati poboljšanje pojedinoj komponenti bez odgovarajuće ablacije.

**Kriterij prolaza:** puni ChordNet mora pokazati ponovljivu i statistički uvjerljivu prednost nad odgovarajućim oscillator SSM/LRU baselineom na unaprijed definiranim zadacima, ili jasno pokazati drugu mjerljivu prednost (npr. robusnost, kapacitet asocijativnog prisjećanja ili skaliranje).

---

## 3. Plan Faze 3 — obvezna usporedba

U Fazu 3 dodati zaseban korak prije većeg jezičnog eksperimenta:

### Faza 3.x — Oscillator SSM/LRU kontrolna skupina

1. Implementirati minimalni oscillator SSM/LRU baseline s jasno dokumentiranim jednadžbama i stanjem.
2. Provjeriti da baseline koristi usporediv ulazni prikaz, izlazni decoder, podatke, splitove i trening protokol.
3. Uskladiti broj parametara u dogovorenom rasponu.
4. Prikazati i parametarski i compute-matched rezultat.
5. Izvesti usporedbe na:
   - asocijativnom prisjećanju iz Faze 2b;
   - zadacima modeliranja sekvenci;
   - malom jezičnom korpusu.
6. Napraviti ablacije:
   - bez rezonantnog faktora;
   - bez dinamičkog gatea/sprezanja;
   - bez faznih značajki;
   - bez selektivne memorije;
   - puni ChordNet.
7. Sačuvati konfiguracije, seedove, checkpointove, logove i rezultate za reprodukciju.

**Važno:** aktivni eksperiment Faze 2b ne treba prekidati radi ove dokumentacijske izmjene. SSM/LRU baseline dodaje se kao sljedeći kontrolirani eksperiment nakon dovršetka trenutačnog pokretanja.

---

## 4. Preciznost tvrdnji u arhitekturnoj usporedbi

Sljedeće formulacije koristiti u `docs/CHORDNET.md` i javnim opisima projekta.

### 4.1. Matrične operacije

ChordNet ne izbjegava množenje matrica. Embedding, projekcije, gateovi, Gramova matrica, sprezanje, chord projekcija, memorija i decoder uključuju matrične operacije.

Razlika u odnosu na Transformer nije izostanak matričnog računanja, nego način na koji se informacija miješa i kako se kontekst prenosi kroz stanje sustava.

### 4.2. Memorijska složenost

Ako je dimenzija unutarnjeg stanja fiksna, ChordNet može imati memoriju stanja koja je O(1) u odnosu na duljinu obrađene sekvence T. To ne znači da je ukupna memorija O(1): ovisi o dimenziji stanja N, veličini batcha, autograd grafu, checkpointingu i implementaciji sprezanja.

Gusto sprezanje može zahtijevati O(N²) memorije ili računanja. Trošak se mora navesti zasebno od tvrdnje o konstantnoj memoriji stanja po duljini sekvence.

### 4.3. Računska složenost i paralelizacija

Transformer s punim self-attentionom tipično ima O(T²) attention računanje u duljini sekvence, uz KV cache koji raste s T tijekom autoregresivne inferencije.

ChordNetov prijenos stanja može biti linearan u T ako je trošak po tokenu ograničen, ali dinamičko sprezanje i sekvencijalna integracija mogu biti skupi. Ako se gate računa iz prethodnog stanja, a sustav integrira kroz više podkoraka, računanje po tokenu nije zanemarivo i ne može se automatski tretirati kao paralelni scan.

Ne tvrditi da ChordNet ima bolju složenost bez mjerenja ukupnog troška, uključujući N, broj podkoraka, gustoću sprezanja i duljinu sekvence.

### 4.4. Vremenska struktura

Ne opisivati Transformer kao sustav „bez vremenske strukture”. Pozicijska kodiranja, causal mask i redoslijed tokena daju mu informaciju o položaju i vremenskom redoslijedu.

Preciznija razlika: ChordNet pokušava dio vremenske informacije nositi kroz evoluciju dinamičkog stanja — uključujući fazu, brzinu, prigušenje i sprezanje — umjesto da se oslanja samo na eksplicitne pozicijske reprezentacije i attention nad prethodnim tokenima.

### 4.5. Fizikalna interpretabilnost

ChordNet pruža dijagnostike motivirane dinamičkim sustavima, primjerice energiju, spektar, frekvencije, fazne odnose, prigušenje i stabilnost integracije.

Ne tvrditi da takve dijagnostike „nemaju smisla” za Transformer. Spektralne i druge matematičke analize mogu se primijeniti i na standardne neuronske mreže, ali u ChordNetu su te veličine izravno ugrađene u definiciju modela i njegovu dinamiku.

### 4.6. Rezonancija i novost

Rezonantno usmjeravanje koje ovisi o frekvencijama i kontekstu, fazne značajke i njihova kombinacija s memorijom potencijalno su važni doprinosi ChordNeta. Ne tvrditi da u standardnim modelima „ne postoji ekvivalent” bez sustavnog pregleda literature.

Tvrdnje o novosti ograničiti na točno definiranu kombinaciju mehanizama i potkrijepiti usporedbom s najbližim radovima, uključujući oscillator RNN-ove i SSM/LRU pristupe.

---

## 5. Uklanjanje duplikata iz `docs/`

Prema prijavljenom stanju:

- `docs/ChordNet_Challenge_the_Conventional_LLM_Paradigm_v1.0.md`
- `docs/archive/ChordNet_Challenge_the_Conventional_LLM_Paradigm_v1.0.md`

imaju identičan sadržaj bajt po bajt, a dokument je već uključen kao dio C u `docs/CHORDNET.md`.

**Odluka:** ukloniti samo kopiju iz `docs/`:

`docs/ChordNet_Challenge_the_Conventional_LLM_Paradigm_v1.0.md`

Zadržati arhivsku kopiju u `docs/archive/` i ugrađeni dio C u `docs/CHORDNET.md`.

Prije brisanja provjeriti da se hashovi obiju datoteka podudaraju. Ne brisati arhivsku kopiju. Nakon brisanja provjeriti da se nijedna interna poveznica ne referencira na uklonjenu putanju.

Primjer provjere:

```bash
sha256sum \
  docs/ChordNet_Challenge_the_Conventional_LLM_Paradigm_v1.0.md \
  docs/archive/ChordNet_Challenge_the_Conventional_LLM_Paradigm_v1.0.md
```

Hashovi moraju biti identični prije brisanja.

---

## 6. Predloženi commit

```text
docs(chordnet): add oscillator SSM/LRU baseline and remove duplicate
```

Promjene:

- dodan obvezni oscillator SSM/LRU baseline u registar sukoba;
- dodana kontrolna skupina i ablacije u plan Faze 3;
- precizirane tvrdnje o memorijskoj i računalnoj složenosti;
- precizirana usporedba vremenske strukture i interpretabilnosti;
- uklonjena redundantna kopija iz `docs/`, uz očuvanu arhivsku verziju.
