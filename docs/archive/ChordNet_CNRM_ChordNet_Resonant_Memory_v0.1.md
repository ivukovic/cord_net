# ChordNet — CNRM (ChordNet Resonant Memory)
## Istraživački koncept i prijedlog arhitekture v0.1

**Status:** koncept za istraživanje; nije potvrđena arhitektura niti zamjena za postojeći memorijski modul.  
**Odnos prema ChordNetu:** predložena eksperimentalna grana nakon dovršetka Phase 2d.

---

## 1. Temeljna ideja

**CNRM** je kratica za **ChordNet Resonant Memory**. To je radni naziv eksperimentalne memorijske arhitekture.

Istražiti može li se informacija pohranjivati i dohvaćati kroz distribuirane obrasce odnosa između oscilatora: frekvenciju, fazu, amplitudu, brzinu promjene stanja i dinamičko sprezanje.

Glavna ideja nije dodijeliti jednu frekvenciju jednoj informaciji. To bi bilo samo alternativno kodiranje adrese. Umjesto toga, jedan memorijski trag trebao bi biti distribuirani rezonantni obrazac u kojem informacija postoji u odnosima većeg broja dinamičkih elemenata.

Glazbene note, intervali i akordi služe isključivo kao intuitivna metafora. Ne smiju ograničavati prostor frekvencija, omjere, strukturu ili način učenja. Frekvencije moraju biti kontinuirane i naučive; model mora moći otkriti korisne odnose koji nisu harmonijski.

## 2. Istraživačke hipoteze

- H1: distribuirani oscilatorni trag može pohraniti informaciju bez jedinstvene eksplicitne adrese.
- H2: djelomična pobuda može aktivirati odgovarajući trag i omogućiti asocijativno dohvaćanje.
- H3: dinamičko sprezanje može pomoći razdvajanju konkurentskih tragova.
- H4: fazni odnosi mogu pružiti dodatnu diskriminativnu informaciju povrh amplitude ili frekvencije.
- H5: različite vremenske konstante plastičnosti mogu omogućiti brzo zapisivanje i sporije očuvanje dugoročnih tragova.
- H6: rezonantna memorija može dati korist iznad postojećeg `x,v` oscilatorskog stanja i postojećeg eksplicitnog `m` modula.

Sve su to hipoteze. Ne pretpostavlja se da su istinite niti da rezonantno kodiranje automatski ima veći kapacitet ili bolju otpornost na interferenciju.

## 3. Konceptualna arhitektura

### 3.1. Oscillator bank

Svaki element ima dinamičko stanje. Praktičan kompleksni prikaz:

`z_i(t) = A_i(t) * exp(j * phi_i(t))`

gdje su:
- `A_i`: amplituda;
- `phi_i`: faza;
- `omega_i`: trenutačna/naučena frekvencija;
- `v_i`: brzina ili dodatna dinamička komponenta, ovisno o formulaciji.

Implementacija može koristiti dva realna kanala umjesto kompleksne aritmetike. Ne treba unaprijed pretpostaviti da je kompleksna reprezentacija bolja.

### 3.2. Dinamičko sprezanje

Sprezanje može ovisiti o naučenim parametrima i trenutačnom kontekstu:

`K_t = g(Q_t, context_t, state_t)`

Za početni eksperiment zadržati simetrično, nenegativno sprezanje s kontroliranom dijagonalom. Ispitati barem:
- fiksno sprezanje;
- naučeno, ali statičko sprezanje;
- kontekstualno/dinamičko sprezanje.

Ne uvoditi sve oblike odjednom. Svaki mora imati vlastitu ablation kontrolu.

### 3.3. Plasticity / zapisivanje

Ulazna informacija pobuđuje distribuirani podskup elemenata. Plastičnost može mijenjati:
- lokalne frekvencije;
- fazne odnose ili fazne pomake;
- amplitude/pragove;
- veze između elemenata;
- trajnost traga ili brzinu promjene.

Ključni zahtjev: novo zapisivanje ne smije nekontrolirano degradirati postojeće tragove. Potrebna je mjerljiva selektivnost promjena i test interferencije.

### 3.4. Retrieval / dohvaćanje

Upit pobuđuje memorijski sustav. Dohvaćanje se može procjenjivati prema:
- podudaranju distribuiranog stanja;
- faznoj koherentnosti;
- stabilnosti odgovora kroz integracijske korake;
- energiji/ amplitudi odgovora;
- razlici između prvog i drugog kandidata;
- robusnosti odgovora na male promjene upita.

Ne treba se osloniti samo na najveću amplitudu jednog oscilatora. Izlaz treba biti čitljiv kao reprezentacija koja se vraća ostatku ChordNeta.

### 3.5. Vremenske razine

Kao istraživačku hipotezu ispitati tri brzine promjene:
1. aktivna dinamika — brzo reagira na trenutačni kontekst;
2. konsolidirani trag — mijenja se sporije;
3. strukturna plastičnost — mijenja se vrlo sporo.

To ne moraju biti tri zasebna memorijska vektora. Mogu biti različite vremenske konstante ili pravila plastičnosti unutar zajedničkog dinamičkog sustava. U prvoj verziji ne implementirati sve tri razine dok jednostavnija varijanta ne pokaže korist.

## 4. Što ne smijemo napraviti

- Ne mapirati svaku informaciju na jednu fiksnu frekvenciju.
- Ne ograničavati frekvencije na glazbene note, oktave ili harmonijske intervale.
- Ne tvrditi da distribuirani trag automatski povećava kapacitet.
- Ne tvrditi da faza automatski rješava interferenciju.
- Ne dodavati oscillator bank, plastičnost, replay i višerazinsku memoriju u jednom eksperimentu.
- Ne zamijeniti \(m\) s kompleksnim vektorom pa proglasiti to novom memorijskom paradigmom.
- Ne uspoređivati samo accuracy; mjeriti kapacitet, interferenciju, dohvaćanje, stabilnost, parametre, FLOPs gdje je moguće, vrijeme i vršnu memoriju.

## 5. Odnos prema postojećoj ChordNet memoriji

Trenutačni Phase 2b/2c pokazuje da:
- eksplicitni `m` modul snažno pomaže pod interferencijom 4;
- oscilatorsko stanje `x,v` ponekad zadržava informaciju i bez `m`;
- varijanca među seedovima je značajna;
- na kašnjenju 1000 model je blizu slučajnog pogotka;
- nulta saturacija iznad praga `|m| > 0.95M` ne dokazuje da nema drugih kapacitetnih ograničenja.

Prije CNRM implementacije dovršiti Phase 2d:
- reset `m`, zadržati `x,v`;
- reset `x,v`, zadržati `m`;
- reset svega;
- sham reset;
- norme `x,v,m` i read gate po primjeru;
- usporedba uspješnih i neuspješnih dohvaćanja.

To će pokazati što nova memorija treba nadmašiti.

## 6. Minimalni eksperimentalni plan

### CNRM-0: kontrola reprezentacije

Usporediti:
- postojeći memorijski modul `m`;
- jednostavan realni vektorski memory baseline jednakog kapaciteta;
- distribuiranu oscillator-bank reprezentaciju bez dinamičke plastičnosti.

Cilj: utvrditi daje li oscilatorna reprezentacija ikakvu korist prije dodavanja složenijih mehanizama.

### CNRM-1: faza i amplituda

Usporediti:
- amplitude-only;
- phase-only;
- amplitude + phase;
- amplitude + phase + frequency/state evolution.

Koristiti iste podatke, iste seedove i usporediv broj parametara.

### CNRM-2: dinamičko sprezanje

Usporediti fiksno, naučeno statičko i kontekstualno dinamičko sprezanje. Mjeriti koliko se tragovi međusobno ometaju pri rastu broja zapisa.

### CNRM-3: selektivna plastičnost

Uvesti zapisivanje uz zaštitu starih tragova. Mjeriti:
- uspjeh novog zapisa;
- očuvanje starih zapisa;
- interferenciju;
- broj zapisa prije degradacije;
- ponašanje nakon ponovljenog zapisivanja sličnih sadržaja.

### CNRM-4: vremenske konstante i konsolidacija

Tek nakon uspjeha prethodnih koraka testirati više brzina plastičnosti i replay/konsolidaciju.

## 7. Zadaci i metrike

Koristiti odvojene zadatke:
1. trenutačni single-marked-key delay task kao kompatibilnost s Phase 2;
2. pravi key-value associative recall s više proizvoljnih parova;
3. djelomični upit i dohvaćanje;
4. interferencija s kontroliranom sličnošću ključeva;
5. rast broja zapisa i test kapaciteta;
6. dugoročno zadržavanje kroz rast kašnjenja i nove zapise.

Metrike:
- exact-match accuracy;
- accuracy po kašnjenju;
- accuracy po broju pohranjenih zapisa;
- accuracy po broju distractora;
- stara memorija nakon novih zapisa;
- false retrieval rate za nepostojeći zapis;
- kalibracija pouzdanosti;
- varijanca po seedu;
- parametri, FLOPs gdje je moguće, tokens/s, wall-clock i peak VRAM.

## 8. Kriteriji za napredovanje

CNRM se ne smatra boljim zato što je složeniji ili zato što ima zanimljive oscilacije.

Napredovanje zahtijeva:
- reproducibilan dobitak kroz seedove;
- dobitak uparen s kontrolnim baselineom;
- korist na pravom višestrukom key-value recall zadatku;
- izmjeren kapacitet i interferenciju;
- stabilnost i prihvatljiv trošak računanja;
- ablation koji pokazuje koji rezonantni mehanizam uzrokuje dobitak.

Ako CNRM ne nadmaši jednostavnu vektorsku memoriju uz usporediv broj parametara i računanje, nema razloga zadržati njegovu složenost.

## 9. Predložena odluka

**Ne mijenjati postojeći ChordNet memorijski modul sada.**

Prvo dovršiti Phase 2d i SSM/LRU baseline plan. CNRM razvijati kao odvojenu istraživačku granu, uz čuvanje postojećeg modela kao kontrolne arhitekture.

Najvažnije pitanje nije može li memorija imati „više nota”, nego može li distribuirana rezonantna dinamika pohraniti, odvojiti i pouzdano dohvatiti više informacija nego jednostavniji kontrolni mehanizam.
