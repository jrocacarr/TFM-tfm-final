# Dades del projecte

Les dades d'origen i els panells derivats no es distribueixen dins del repositori. Abans de descarregar-les o compartir-les, comprova les condicions d'ús, citació i redistribució de cada proveïdor. Les rutes següents són relatives a l'arrel del projecte.

## COVID-19 — Our World in Data i OMS

- **OWID** és la font principal dels casos i defuncions utilitzats en els panells mensual i setmanal.
- **OMS** aporta informació geogràfica i indicadors clínics complementaris. Les sèries OMS i OWID del mateix fenomen no s'han de tractar com a observacions independents.
- La descàrrega OMS configurada es desa a `data/raw/who/who_covid19.csv`; consulta `configs/sources.yaml` per a la URL i les opcions.
- Les dades notificades poden ser revisades i depenen de definicions, detecció i pràctiques de vigilància. Una observació absent no equival automàticament a zero.

## World Bank — World Development Indicators

- Catàleg: <https://databank.worldbank.org/source/world-development-indicators>
- API v2: <https://api.worldbank.org/v2/>
- Indicadors i retard de disponibilitat configurats: `configs/sources.yaml`.
- Les dades anuals s'uneixen als panells amb un retard conservador definit a la configuració. Repetir un valor anual en files setmanals o mensuals no el converteix en una mesura d'aquesta freqüència.
- La cobertura varia segons l'indicador i el país. No s'han d'imputar absències a zero.

## Clima — CRU-CY 4.10

El repositori inclou un processador per als fitxers mensuals CRU-CY 4.10:

- Carpeta d'entrada esperada: `data/raw/cru_cy_4.10/`.
- Script: `scripts/process_cru_cy.py`.
- Sortida principal: `data/processed/climate_country_monthly.csv` (també intenta generar Parquet si hi ha un motor instal·lat).
- Variables processades: `tmp`, `tmn`, `tmx`, `pre`, `dtr`, `vap`, `cld`, `wet`, `frs` i `pet`.

El processador interpreta fitxers `.per` amb valors mensuals i codis de valors absents documentats al codi. La integració posterior requereix harmonitzar noms de país i codis ISO3. Les anomalies utilitzades en el panell s'han de distingir dels valors climàtics originals; el període de referència es documenta al diccionari de dades i al codi de construcció. El clima encara no forma part del VSE/IGC actual: és una font contextual i un conjunt de predictors.

## Dades per a transfer learning

El repositori no inclou sèries de grip A ni de grip espanyola. Quan estiguin disponibles, harmonitza-les al format país-setmana i desa-les a:

- `data/processed/influenza_a_weekly.csv`
- `data/processed/spanish_flu_weekly.csv`

Cada fitxer ha de contenir `iso3`, `week_start`, l'objectiu configurat i tots els predictors del conjunt indicat a `configs/weekly_model.yaml`. Configura `train_years` i `test_years` a `configs/transfer.yaml` només després de comprovar els anys presents. La transferència de pesos requereix arquitectura, noms i ordre de predictors, longitud de seqüència i dimensions de capes compatibles. Les definicions històriques de grip espanyola no són directament equivalents a les sèries modernes.

## Privacitat i versionat

Les dades brutes, intermèdies i processades es mantenen fora de Git. No hi afegeixis dades personals, dades amb llicència incompatible o arxius que no es puguin redistribuir. Les rutes locals estan excloses per `.gitignore`.
