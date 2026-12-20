# ChordNet — B12 analiza i preporučeni sljedeći korak
**20. prosinca 2026. | Bez novih treninga**

## 1. Izvršni zaključak

B12 je zasad najjači dokaz da se prednost oscilatorskog WRITE puta prenosi do memorije `m`:

- recall probe iz `m`: WK0 0.508, G2 0.246;
- WK0−G2 = **+0.263** `[+0.229,+0.296]`, 15/15;
- chance = 0.0625.

Oscilatorske grane imaju i bolji bind probe na `c_write` (0.97–0.99) od G2 (0.81). To povezuje bolju reprezentaciju ključ–vrijednost prije upisa s boljom linearnom dostupnošću pohranjenog para iz memorije.

Međutim, postoji ključan dodatni nalaz: probe iz samog stanja pisača `[x̂; v̂]` gotovo savršeno dekodira konjunkciju u **svim** granama, uključujući G2 (0.996–1.000). Zato B12 ne pokazuje da oscilatorska dinamika sama stvara informaciju koju GRU nema. Pokazuje da se ta informacija u oscilatorskoj grani bolje prenosi kroz projekciju `c_write` i završava dostupnija u `m`.

To pomiče glavnu hipotezu:

> Prednost možda nije u tome da oscilatorski transport stvara više informacija, nego u tome da WRITE projekcija i put do memorije bolje čuvaju i organiziraju informaciju koja već postoji u stanju transporta.

B12 je snažan, ali preliminaran nalaz jer unaprijed zadana provjera reprodukcije model accuracy nije zadovoljena u pet grana.

## 2. B12 rezultati

### Primarni endpoint: recall iz memorije

Probe predviđa vrijednost ključa `j` iz `m` na zadnjem gap tokenu, prosjek 16 ključeva.

| Grana | Recall probe iz `m` |
|---|---:|
| W | 0.511 |
| WK0 | 0.508 |
| WKH | 0.518 |
| WKP | 0.514 |
| WKA | 0.478 |
| G2 | 0.246 |

Primarni kontrast WK0−G2: **+0.263** `[+0.229,+0.296]`, 15/15.

Bind probe:
- iz `c_write`: oscilatorske grane 0.97–0.99; G2 0.81;
- WK0−G2 na `c_write`: +0.163, 15/15;
- iz `m` na SEP: oscilatorske grane 0.44–0.46; G2 0.175.

Recall probe iz `[x̂;v̂]` ili `c_write` je približno 0.08–0.10 u svim granama. To je u skladu s time da se prethodni parovi ne zadržavaju primarno u trenutačnom transportnom stanju, nego u memoriji `m`.

### Najvažnija dijagnostika

Probe iz `[x̂;v̂]` dekodira konjunkciju gotovo savršeno u svim granama (0.996–1.000). To uključuje G2.

Ali bind probe iz `c_write` iznosi oko 0.81 za G2 i 0.97–0.99 za oscilatorske grane.

Stoga je gubitak u G2 vidljiv **između stanja transporta i `c_write`**, a ne nužno u samom transportnom stanju. Moguće je da GRU projekcija odbacuje ili nepovoljno kodira informaciju koju GRU stanje već sadrži.

To je zasad korelacijska/dijagnostička interpretacija probe rezultata, ne dokaz uzročnog mehanizma.

### Fazne značajke

- Bind na `c_write`: WKA−WK0 približno ±0.01; fazne značajke ne mijenjaju mjerljivo ovaj probe.
- Recall iz `m`: WKA−WK0 = −0.031 `[−0.073,+0.012]`.
- WKH−WKA = +0.040 `[−0.004,+0.085]`.
- WKP−WKA = +0.036 `[+0.002,+0.071]`.

To je u skladu s time da fazno-osjetljive značajke imaju skroman doprinos kvaliteti memorijskog zapisa, ali intervali su široki i nisu svi kontrasti uvjerljivi. B11 end-task rezultat ostaje jači dokaz da fazne značajke mogu pridonijeti krajnjoj točnosti uz uparenu veličinu projekcije.

Korelacija recall probe točnosti s model accuracy po seedu:
- oscilatorske grane: +0.48 do +0.74;
- G2: +0.17.

To je zanimljivo, ali korelacija po seedu nije dokaz da model koristi iste linearne smjerove koje koristi probe.

## 3. Važna ograda: validacija B12 nije prošla

Pre-registrirana provjera zahtijevala je da model accuracy na spremljenim evaluacijskim batch-evima odstupa najviše 0.01.

Provjera nije zadovoljena u pet grana:
- maksimalno odstupanje po seedu: 0.010–0.022;
- razlike srednjih vrijednosti: do 0.004;
- prijavljeni uzroci okruženja: BF16 i drukčiji broj CPU threadova.

To ne poništava automatski sve probe rezultate, ali znači da B12 ne treba predstavljati kao potpuno čistu potvrđujuću analizu. Različita numerička putanja može promijeniti checkpoint inference i aktivacije, a time i probe ulaze.

**Preporučeni status:** snažan preliminarni dokaz, uz otvorenu reproducibilnostnu ogradu.

Prije daljnje mehanističke interpretacije treba:
1. zabilježiti točne checkpoint hash-eve;
2. zabilježiti dtype, CPU/GPU backend, broj threadova, determinističke postavke i verzije biblioteka;
3. ponoviti samo ekstrakciju aktivacija i probe inference iz istih checkpointa, bez treninga;
4. provjeriti model accuracy na točno spremljenim evaluacijskim batch-evima;
5. ako se odstupanje ne može ukloniti, prikazati B12 kao analizu osjetljivosti, ne kao strogo validiran primarni rezultat.

## 4. Što B12 mijenja u glavnoj hipotezi

Ranija formulacija bila je: “Oscilatorski WRITE transport stvara bolju reprezentaciju za memoriju.”

To je sada preširoko.

B12 pokazuje da GRU stanje također sadrži ključ–vrijednost konjunkciju. Razlika se pojavljuje nakon stanja transporta, na `c_write` i u memoriji `m`.

Preciznija radna hipoteza:

**Oscilatorski WRITE put — uključujući njegovu značajkovnu/projekcijsku transformaciju — bolje čuva i kodira relacije ključ–vrijednost u vektoru koji se upisuje u memoriju.**

Mogući uzroci:
- projekcija PairFeatures;
- geometrija ulazne reprezentacije;
- normalizacija i skala aktivacija;
- interakcija projekcije s write gateom i memorijskim updateom;
- optimizacijska dinamika cijelog WRITE puta.

B12 sam ne razdvaja te mogućnosti.

## 5. Preporučeni sljedeći korak

### Sada: bez novih treninga

Korisnik je naveo da neće pokretati ništa novo bez odobrenja vlasnika. To je ispravno. Preporuka je vlasniku predati kratku odluku s dva jasno razdvojena koraka.

### Korak A — reproducibilnostni audit B12 (bez treninga)

Prvo ponoviti samo inference/ekstrakciju aktivacija i probe, uz identično okruženje i checkpointove. Cilj nije poboljšati rezultat, nego zatvoriti odstupanje pre-registrirane provjere.

Ako se validacija ne može zadovoljiti, dokumentirati točan uzrok i ograničiti zaključke.

### Korak B — uzročno izolirati projekciju WRITE puta

Ako vlasnik odobri novi trening, sljedeći eksperiment ne bi trebao biti još jedan opći benchmark. Trebao bi razdvojiti transportno stanje od projekcije koja ga pretvara u `c_write`.

Predloženi dizajn je parametarski kontroliran test projekcijskog uskog grla:
- zadržati isti broj dimenzija i približno isti broj parametara;
- kontrolirati projekcijsku arhitekturu i normalizaciju;
- usporediti projekcije nad `[x̂;v̂]`/transportnim stanjem uz isti downstream memory update;
- ne mijenjati GRU READ, memoriju, podatke ni evaluaciju;
- primarni endpoint: recall probe iz `m`;
- sekundarni endpoint: bind probe iz `c_write` i model accuracy;
- unaprijed odrediti ekvivalencijsku marginu i pravilo analize.

Prije konačnog dizajna treba pregledati točnu implementaciju `c_write` u obje grane. Ne treba unaprijed pretpostaviti da se postojeće projekcije mogu jednostavno zamijeniti ili dijeliti bez promjene distribucije ulaza.

### Dodatna dijagnostika bez treninga

Ako se mogu koristiti spremljene aktivacije:
- mjeriti normu, varijancu i efektivni rang `c_write` po grani;
- usporediti singularne vrijednosti i kovarijacijski spektar;
- provjeriti koliko bind probe performanse ovise o dimenziji i regularizaciji probea;
- usporediti probe s istim regularizacijskim odabirom i istim brojem primjera.

To može pomoći objasniti zašto GRU projekcija gubi konjunkciju, bez novih modelskih treninga.

## 6. Formulacija za vlasnika

“B12 pokazuje znatno bolju linearnu dostupnost pohranjenih ključ–vrijednost veza u memoriji `m` kod oscilatorskih WRITE grana nego kod G2: WK0 0.508 nasuprot G2 0.246, uz uparenu razliku +0.263 `[+0.229,+0.296]`, 15/15. Oscilatorske grane također imaju bolji bind probe na `c_write`. Međutim, probe iz samog transportnog stanja `[x̂;v̂]` gotovo savršeno dekodira konjunkciju u svim granama, uključujući G2. To upućuje da se razlika pojavljuje u transformaciji transportnog stanja u `c_write` i daljnjem memorijskom upisu, a ne nužno u informaciji koju transportno stanje sadrži. Pre-registrirana validacija reprodukcije model accuracy nije prošla u pet grana zbog odstupanja inference okruženja, pa nalaz treba tretirati kao snažan preliminarni dokaz dok se ne ponovi ekstrakcija aktivacija u kontroliranom okruženju. Preporuka je prvo zatvoriti taj audit, a zatim — uz odobrenje — izolirati projekcijski WRITE mehanizam.”

## 7. Konačna preporuka

Ne pokretati B13 odmah.

B12 je dovoljno informativan da promijeni istraživačku hipotezu. Sljedeća faza treba provjeriti:
1. je li B12 reproducibilan pod identičnim inference uvjetima;
2. zašto GRU `c_write` gubi konjunkciju koju GRU stanje sadrži;
3. je li oscilatorska prednost zapravo prednost projekcije/feature mapiranja i memorijskog upisa, a ne jedinstvenost oscilatorske dinamike.

**Trenutačni status:** snažan signal boljeg memorijskog zapisa u oscilatorskoj WRITE grani; mehanizam nije izoliran; B12 ima otvorenu reproducibilnostnu ogradu.
