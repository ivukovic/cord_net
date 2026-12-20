# ChordNet — kritička analiza eksperimentalnog ciklusa B5–B10
**Datum:** 20. prosinca 2026.  
**Status:** sinteza rezultata; bez novih treninga

## 1. Izvršni zaključak

Ciklus B5–B10 daje reproducibilan, ali zasad uzak nalaz:

> U testiranom zadatku asocijativnog prisjećanja, oscilatorski WRITE transport u kombinaciji s GRU READ transportom postiže bolji rezultat od GRU WRITE + GRU READ kontrole, uz približno jednak broj parametara. Prednost ostaje i kada se ukloni coupling, koriste fiksne frekvencije te ukloni dio fazno-osjetljivih parnih značajki.

To je stvaran eksperimentalni signal. Nije dokaz da je ChordNet općenito bolji od GRU-a, da oscilatori daju prednost na različitim vrstama zadataka, niti da je otkriven novi računalni princip. B9 nije potvrdio prijenos prednosti na temporal XOR; njegov rezultat je neodlučan zbog velike varijance.

Najvažniji istraživački objekt sada nije “ChordNet protiv LLM-a”, nego mnogo preciznije pitanje:

**Koja transformacija ulaza u oscilatorskom WRITE putu stvara reprezentaciju koju postojeća memorija `m` može iskoristiti bolje nego reprezentaciju koju stvara GRU WRITE put?**

## 2. Rezultati po eksperimentu

### B5 — početna podjela WRITE/READ

B5 je pokazao velik kontrast:
- W = oscilatorski WRITE / GRU READ
- Q = GRU WRITE / oscilatorski READ

Na P8/G10: W 0.692, Q 0.315; W−Q = +0.377 `[+0.351,+0.404]`, 15/15.

Faktorski efekti:
- WRITE: +0.235 `[+0.218,+0.253]`
- READ: −0.142 `[−0.158,−0.126]`

B5 je bio sugestivan, ali nije bio dovoljan za čistu atribuciju jer W/Q imaju dva transportna modula, dok A/R imaju drukčiju strukturu i manje parametara.

### B6 — kontrola strukture

B6 je ključni eksperiment jer sve četiri varijante imaju dva neovisna transportna modula.

Na P8/G10:
- W: 0.692
- G2: 0.573
- O2: 0.562
- Q: 0.315

Primarni kontrast:
- W−G2 = +0.119 `[+0.091,+0.146]`, 15/15.

Faktorski efekti:
- WRITE: +0.183 `[+0.167,+0.199]`, 15/15
- READ: −0.195 `[−0.214,−0.176]`, 0/15

O2−Q = +0.247, 15/15. Smjer efekata bio je dosljedan u svim ćelijama i seedovima.

**Zaključak:** B5-ov WRITE/READ obrazac nije samo posljedica dvomodulne strukture. B6 daje najjači dokaz da se prednost nalazi u tipu WRITE transporta, dok je oscilatorski READ u ovoj postavci lošiji od GRU READ-a.

Parametri su bili približno usklađeni: W/Q 245.325; G2 243.307; O2 247.343. To je dovoljno blizu da razlika u broju parametara nije uvjerljivo objašnjenje za W−G2, premda ne predstavlja strogo parametarsko uparivanje.

### B7 — coupling / rezonantno sprezanje

WK0 je W s `kappa=0` samo u oscilatorskom pisaču.

- WK0−G2: +0.116 `[+0.087,+0.145]`, 14/15.
- W−WK0 na P8/G10: +0.003 `[−0.016,+0.022]`.
- P16: −0.002 `[−0.018,+0.014]`.
- P8/G50: −0.003 `[−0.025,+0.019]`.

Uz unaprijed zadanu granicu ekvivalencije ±0.03, sva tri navedena in-distribution intervala nalaze se unutar granice.

**Zaključak:** coupling nije potreban za opaženu prednost na tim in-distribution endpointima. To je jači zaključak od “nije statistički značajno”: proveden je test ekvivalencije s unaprijed određenom marginom.

Held-out P2/P4 intervali su preširoki. Za held-out distribuciju ne može se zaključiti ni ekvivalencija ni odsutnost doprinosa coupling-a.

WK0 je oko 35% brži od W (600 nasuprot 922 s/seed). U ovoj konfiguraciji coupling je, dakle, dodatni trošak bez mjerljive in-distribution koristi.

### B8 — naučene nasuprot fiksnim frekvencijama

- WW−W: −0.015 `[−0.040,+0.011]`, 8/15.
- WW−G2: +0.104, 15/15.

Primarni interval prelazi nulu i izlazi iz unaprijed zadane ekvivalencijske granice na negativnoj strani.

**Zaključak:** nema dokaza da učenje omega pomaže, ali nije dokazano ni da su naučene i fiksne frekvencije ekvivalentne. Najjednostavniji opravdani izbor za iduću fazu jest fiksni omega, jer nema potvrđene koristi od učenja frekvencija, a time se izbjegava nepotrebna sloboda modela.

### B9 — temporal XOR

Primarni endpoint:
- W−G2 na g=128: −0.001 `[−0.184,+0.182]`, 8/15.

Svi sekundarni intervali uključuju nulu. Rasponi po seedu na g=128 bili su vrlo široki:
- W: 0.44–1.00
- G2: 0.48–1.00

Sve grane naučile su g=32, pa osnovna validnost treninga nije zakazala. Međutim, g=128 u ovoj postavci nije dovoljno diskriminativan uz toliku varijancu.

**Zaključak:** prednost nije potvrđena na temporal XOR-u. Rezultat ne dokazuje da prednosti nema; CI je preširok. B9 je upozorenje protiv generalizacije nalaza iz asocijativnog recall zadatka na sve sekvencijske zadatke.

Usporedbe s ranijim B3c rezultatima korisne su samo deskriptivno: to nisu upareni kontrasti i ne treba ih predstavljati kao potvrđenu razliku.

Trošak je također važan: W 1987 s/seed, G2 688 s/seed, gotovo 2,9× sporije za W u ovom zadatku.

### B10 — amplitude-only PairFeatures u pisaču

WKA je WK0 s amplitude-only značajkama samo u pisaču; čitač zadržava full značajke.

Na P8/G10:
- WK0: 0.690
- WKA: 0.655
- G2: 0.573

Primarni kontrast:
- WKA−WK0 = −0.035 `[−0.063,−0.007]`, 4/15.

WKA i dalje pobjeđuje G2:
- WKA−G2 = +0.081 `[+0.054,+0.109]`, 15/15.

P16 razlika WKA−WK0 = −0.033 `[−0.053,−0.012]`; P8/G50 = −0.020 `[−0.039,−0.002]`. Held-out intervali su neodlučni.

**Oprez oko interpretacije:** rezultat je u skladu s time da fazno-osjetljive značajke pridonose kvaliteti pisača. Međutim, WKA ima 31.744 parametra manje (213.581 nasuprot 245.325). Stoga se pad ne može pripisati isključivo uklanjanju faznog člana: istodobno se promijenila veličina projekcije/parametarski kapacitet.

S druge strane, WKA je i dalje +0.081 iznad G2, iako ima manje parametara od G2 (243.307). To je dodatni dokaz da cijela prednost ne može biti objašnjena većim ukupnim brojem parametara WKA. Ipak, razlika arhitekture i kapaciteta projekcija ostaje.

### Terminološka preciznost za B10

Naziv “amplitude-only” treba tretirati kao naziv eksperimentalne konfiguracije, a ne kao strogu tvrdnju da se koristi fizička amplituda oscilatora.

Prema definicijama u arhitekturi:
- `A_ij = xhat_i * xhat_j` je produkt pomaka dvaju oscilatora;
- `P_ij = xhat_i * vhat_j - xhat_j * vhat_i` je antisimetrična, fazno-osjetljiva kombinacija pomaka i brzine.

`A_ij` nije isto što i amplituda `|z_i|` kompleksnog oscilatora. Za izvještaj je preciznije pisati “displacement-product-only” nasuprot “full phase-sensitive PairFeatures”, uz zadržavanje WKA kao naziva konfiguracije.

## 3. Zajednička interpretacija

### Što je potkrijepljeno

1. **Uloga je lokalizirana:** najjači i najčišći nalaz odnosi se na WRITE put, ne na cijeli ChordNet.
2. **Prednost je reproducibilna u asocijativnom recall zadatku:** B6, B7 i B10 daju dosljednu prednost nad G2 u glavnim usporedbama.
3. **Coupling nije nužan:** B7 pokazuje ekvivalenciju W i WK0 na nekoliko in-distribution endpointa unutar ±0.03.
4. **Naučeni omega nema potvrđenu korist:** B8 ne opravdava dodatnu složenost učenja frekvencija.
5. **Fazno-osjetljive PairFeatures vjerojatno dodaju vrijednost:** B10 je konzistentan s tim, ali je konfuzija brojem parametara/projekcijom neriješena.
6. **GRU READ je bolji izbor od oscilatorskog READ-a u ovoj postavci:** B5/B6 pokazuju snažan i dosljedan efekt.
7. **Prednost nije univerzalno potvrđena:** B9 nije pokazao prednost na temporal XOR-u.

### Što nije potkrijepljeno

- da je ChordNet bolji od GRU-a općenito;
- da oscilatorski WRITE poboljšava sve vrste sekvencijskih zadataka;
- da je coupling, rezonantno usmjeravanje ili naučena frekvencija izvor prednosti;
- da je prednost posljedica “rezonancije” u širem fizičkom smislu;
- da je oscilatorska dinamika dokazano novi računalni princip;
- da je ovaj rezultat već relevantan za jezično modeliranje ili LLM-ove.

## 4. Najvažnija alternativna objašnjenja

Rezultati pokazuju prednost određene implementacije oscilatorskog WRITE bloka, ali još ne identificiraju jedinstven uzročni mehanizam.

Moguća objašnjenja koja još treba razdvojiti:

1. **Dinamika drugog reda:** stanje `(x,v)` i njegova vremenska evolucija daju korisnu transformaciju ulaza.
2. **Induktivna pristranost fiksne frekvencijske banke:** različiti vremenski odzivi mogu stvarati raznolike tragove ulaza.
3. **Nelinearna projekcija PairFeatures:** parni produkti mogu stvarati separabilnost koju GRU WRITE ne stvara jednako dobro.
4. **Optimizacijska geometrija:** oscilatorski blok može promijeniti gradijente i dinamiku učenja memorije, čak i ako se ne radi o jedinstvenom računalnom principu.
5. **Interakcija s memorijom `m`:** korist se može pojaviti zato što određena transformacija bolje odgovara postojećem write-gate/memory/readout mehanizmu.
6. **Kapacitet projekcije:** B10 posebno pokazuje da promjene PairFeatures dimenzionalnosti mogu promijeniti broj parametara i time zamagliti atribuciju.

Zato nije dovoljno reći “oscilatori bolje zapisuju memoriju”. Preciznije je: “u ovom zadatku i ovoj arhitekturi, oscilatorski WRITE put stvara ulaz u postojeći memorijski sustav koji daje bolji end-task rezultat od GRU WRITE kontrole.”

## 5. Što bih napravio u sljedećoj fazi

Ne bih odmah širio broj zadataka niti dodavao coupling/CNRM. Sljedeća faza trebala bi biti mala i mehanistička.

### Prioritet 1 — riješiti B10 parametarski konfaund

Napraviti parametarski/kapacitetno uparenu usporedbu:
- full phase-sensitive PairFeatures;
- displacement-product-only PairFeatures;
- jednake dimenzije projekcije i približno jednak broj parametara;
- nepromijenjen GRU READ;
- ista memorija, trening i seedovi.

Ako je moguće, dodati kontrolu koja zadržava broj parametara bez vraćanja fazne informacije (npr. odgovarajuća neinformativna/neutralizirana projekcijska dimenzija), ali kontrola mora biti jasno definirana i ne smije slučajno dodati novu korisnu informaciju.

Primarni endpoint: WK0-full minus amplitude/displacement-only matched control na P8/G10. Unaprijed odrediti ekvivalencijsku marginu i sekundarne endpointove.

### Prioritet 2 — testirati izvor koristi prije širenja na jezik

Usporediti reprezentacije koje se šalju u memoriju:
- linear probe na `m` nakon WRITE;
- linear probe na oscilatorskom stanju prije PairFeatures;
- probe na PairFeatures projekciji;
- probe na `m` nakon upisa;
- modelov stvarni readout.

Probe moraju biti trenirane na istim splitovima i bez curenja između train/test sekvenci. Važno je razlikovati “informacija postoji u stanju” od “model može iskoristiti informaciju”.

### Prioritet 3 — tek potom drugi zadatak

B9 nije dovoljan da se zaključi da nema generalizacije, ali ne opravdava tvrdnju da je ima. Za novi XOR test trebalo bi prvo popraviti diskriminativnost: smanjiti varijancu, provjeriti režim težine zadatka i unaprijed definirati minimalno zanimljivu razliku. Ne ponavljati isti eksperiment samo s više seedova bez razumijevanja izvora rasapa.

## 6. Preporučena formulacija za vlasnika

“U nizu unaprijed definiranih eksperimenata izolirali smo ponovljivu prednost oscilatorskog WRITE transporta nad GRU kontrolom u zadatku asocijativnog prisjećanja, uz približno jednak broj parametara. Prednost ostaje kada se ukloni coupling i koriste fiksne frekvencije. Amplitudno/displacement-only značajke zadržavaju velik dio prednosti, dok fazno-osjetljive PairFeatures pokazuju dodatni doprinos, uz neriješen konfaund broja parametara projekcije. Prednost nije potvrđena na temporal XOR zadatku, a oscilatorski READ je slabiji od GRU READ-a. Rezultati opravdavaju daljnje mehanističko istraživanje WRITE transformacije, ali ne dokazuju opću superiornost ChordNeta niti novu računalnu paradigmu.”

## 7. Konačna ocjena

**Istraživački status: obećavajući specifičan efekt, mehanizam još nije identificiran.**

Najveći uspjeh ciklusa nije dokaz “oscilatori su bolji”. To je izolacija jedne uloge u kojoj oscilatorski transport dosljedno nadmašuje GRU kontrolu. Najveći rizik sada je prerano pripisati efekt rezonanciji, fazi ili nekoj novoj teoriji računanja prije nego što se uklone konfaundi projekcije i ispita što se stvarno prenosi u memoriju.

Preporuka: zadržati minimalni model `WK0` kao radni eksperimentalni baseline, zadržati GRU WRITE/READ kao obveznu kontrolu, ne vraćati coupling ni naučeni omega bez nove hipoteze i sljedeći ciklus posvetiti atribuciji WRITE efekta.
