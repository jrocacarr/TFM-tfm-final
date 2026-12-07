# Diccionari de dades

El projecte utilitza diversos conjunts derivats. Cal distingir el
panell mensual, el panell setmanal, els índexs descriptius i els
objectius predictius.

## Identificadors i temps

| Variable | Descripció |
|---|---|
| `iso3` | Codi de país ISO alfa-3 |
| `country` | Nom del país |
| `who_region` | Regió OMS |
| `date` | Primer dia del mes |
| `week_start` | Dilluns de la setmana ISO |
| `year`, `week` | Any i setmana ISO |

## Variables epidemiològiques

| Variable | Descripció |
|---|---|
| `owid_cases_index` | Nous casos per milió agregats al mes |
| `owid_deaths_index` | Noves defuncions per milió agregades al mes |
| `owid_rt_clean` | Taxa de reproducció depurada; ús complementari |
| `weekly_cases_per_million` | Casos setmanals per milió |
| `weekly_deaths_per_million` | Defuncions setmanals per milió |
| `rt_mean` | Mitjana setmanal de la taxa de reproducció |
| `who_hospitalizations_*` | Indicadors clínics OMS; cobertura limitada |
| `who_icu_admissions_*` | Indicadors d'UCI OMS; cobertura limitada |

Els recomptes negatius de correcció i les absències s'han de tractar
segons les regles de qualitat de cada font. No s'han de convertir
automàticament en zeros.

## Variables climàtiques

Les variables `clim_*` provenen del processament CRU-CY. Inclouen
anomalies o transformacions climàtiques mensuals, com ara temperatura,
precipitació, pressió de vapor, rang diürn de temperatura i
nuvolositat.

Les anomalies utilitzen 1991–2020 com a període de referència.
No s'assumeix que un valor climàtic més alt impliqui necessàriament
més gravetat.

## Variables socioeconòmiques i demogràfiques

Les variables `wb_*` provenen del World Bank. Entre d'altres:

- PIB per càpita i creixement del PIB.
- Despesa sanitària.
- Esperança de vida.
- Població de 65 anys o més.
- Densitat i urbanització.
- Accés a aigua potable i sanejament.
- Exposició a PM2.5.
- Disponibilitat de professionals i recursos sanitaris.

Són indicadors anuals. Quan s'incorporen a dades mensuals o setmanals
s'aplica el retard definit en el procés de preparació. La repetició
d'un valor anual no el converteix en una mesura mensual o setmanal.

## Índexs descriptius

### IES

Índex d'impacte epidemiològic-sanitari. El nucli implementat combina:

- T: transmissibilitat, representada principalment per incidència.
- M: mortalitat, representada principalment per defuncions per milió.

La dimensió clínica S s'analitza com a extensió separada quan la
cobertura d'hospitalitzacions i UCI ho permet.

La normalització robusta utilitza transformació logarítmica quan
correspon i percentils de referència. Els pesos s'analitzen amb
sensibilitat.

### VSE i IGC

El VSE implementat resumeix vulnerabilitat socioeconòmica mitjançant
indicadors demogràfics, econòmics i de condicions de vida.

L'IGC combina l'IES i el VSE. La configuració principal és 0,75 per
a l'IES i 0,25 per al VSE, amb sensibilitat a pesos alternatius.

En la implementació actual, el VSE no incorpora encara un component
climàtic explícit. Les variables climàtiques es mantenen com a
predictores contextuals independents.

## Objectius predictius

### Objectiu mensual

`target_future_deaths_per_100k_1m`

Defuncions COVID-19 reportades per cada 100.000 habitants durant
el mes natural següent. Es construeix a partir de la sèrie OWID
mensual i s'exclou el període contemporani.

### Objectiu setmanal

`target_future_deaths_per_100k_4w`

Suma de les defuncions reportades per milió durant les quatre
setmanes ISO posteriors, convertida a defuncions per 100.000.

L'objectiu només es calcula quan hi ha informació vàlida per a
les quatre setmanes futures.

Aquests dos objectius són proxies de mortalitat reportada futura.
No són mesures clíniques universals de gravetat i no s'han de
comparar directament entre freqüències.

## Retards i finestres

- `*_lag1`, `*_lag2`, etc.: valor retardat respecte del període
  d'origen.
- `*_previous_4w_mean`: mitjana retrospectiva de les quatre
  setmanes anteriors.
- `*_lag12`: valor anual retardat dotze mesos, quan correspon.

Les variables predictives han d'estar disponibles en el moment
en què s'emet la predicció. No s'han d'incorporar observacions
futures ni components directes de l'objectiu.

## Valors absents

Les absències no s'interpreten com a zeros. Els imputadors s'ajusten
només amb les dades d'entrenament. Els indicadors amb cobertura
insuficient s'utilitzen en anàlisis complementàries o subconjunts
justificats.

## Arquitectures de deep learning

Les arquitectures seqüencials disponibles al codi són:

- `MLP`: perceptró multicapa aplicat a la finestra temporal aplanada.
- `GRU`: xarxa recurrent amb unitats gated recurrent.
- `LSTM`: xarxa recurrent amb memòria de llarg termini.
- `Transformer`: encoder amb autoatenció i codificació posicional.

Totes reben finestres país-setmana de longitud fixa i retornen una predicció escalar. La disponibilitat d'una arquitectura al codi no implica que s'hagi entrenat ni que existeixi un resultat experimental per a ella.
