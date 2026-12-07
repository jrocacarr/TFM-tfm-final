# Decisions metodològiques i limitacions

Aquest document diferencia les decisions implementades dels
experiments encara pendents.

## Fonts i integració

1. OWID és la font principal dels casos i defuncions COVID-19
   utilitzats en els panells mensual i setmanal.
2. L'OMS aporta metadades geogràfiques i indicadors clínics
   complementaris. Les sèries OMS i OWID no es tracten com si fossin
   fonts independents del mateix fenomen.
3. CRU-CY v4.10 aporta variables climàtiques mensuals.
4. World Bank WDI aporta variables socioeconòmiques i demogràfiques
   anuals.
5. Les dades brutes i processades no es versionen al repositori.

## Índexs descriptius

1. L'IES representa l'impacte epidemiològic-sanitari observat.
2. El nucli de l'IES combina transmissibilitat i mortalitat.
3. La dimensió clínica es manté com a extensió per la cobertura
   limitada d'hospitalitzacions i UCI.
4. El VSE actual resumeix vulnerabilitat socioeconòmica.
5. L'IGC combina IES i VSE amb pesos principals 0,75/0,25.
6. Es fa sensibilitat amb pesos alternatius.
7. El VSE actual no incorpora encara un component climàtic explícit.
   Les variables climàtiques es mantenen en el panell predictiu i
   s'analitzen separadament.
8. No s'interpreta el PIB, la despesa sanitària, la densitat ni les
   variables climàtiques amb una direcció universal sense justificació.

## Objectius predictius

1. L'objectiu mensual és la mortalitat reportada del mes següent.
2. L'objectiu setmanal és la suma de la mortalitat reportada durant
   les quatre setmanes següents.
3. Ambdós són proxies predictius, no escales clíniques universals.
4. No es comparen directament les mètriques dels objectius mensual
   i setmanal.
5. No es converteixen absències en zeros sense evidència que
   representin absència real d'esdeveniments.

## Models i validació

1. Els models clàssics mensuals i setmanals es comparen amb
   referències simples.
2. Les particions temporals s'ajusten a la freqüència i l'horitzó
   de cada objectiu.
3. La validació geogràfica LORO deixa fora una regió OMS cada vegada.
4. Els intervals bootstrap es calculen per país quan és possible.
5. Les etiquetes setmanals de quatre setmanes consecutives poden
   compartir part del període futur; les observacions no s'han de
   tractar com a episodis independents.
6. La comparació de MAE, RMSE, R² i correlacions ha de considerar
   la distribució del target, especialment la proporció elevada
   de zeros en algunes regions.

## Deep learning

1. Les arquitectures profundes implementades són MLP, GRU, LSTM i Transformer.
2. Les seqüències es construeixen per país i només amb setmanes
   consecutives.
3. Les setmanes amb objectiu absent poden continuar formant part
   de l'historial predictor; només cal que l'objectiu de la setmana
   final de la seqüència sigui vàlid.
4. Imputació i escalat s'ajusten exclusivament amb dades de train.
5. S'utilitza validació temporal interna i early stopping.
6. Els checkpoints s'han de generar amb el mateix panell, objectiu
   i predictors que s'utilitzaran en la comparació final.

## Interpretabilitat

1. Tree SHAP s'utilitza per als models d'arbres.
2. Gradient SHAP s'utilitza per als models profunds quan hi ha
   checkpoints compatibles.
3. En les seqüències, les contribucions s'agreguen al llarg de
   l'eix temporal.
4. SHAP descriu el comportament del model i no demostra causalitat.

## Transfer learning

1. Els dominis objectiu previstos són grip A i grip espanyola.
2. Es comparen entrenament des de zero, encoder congelat i
   fine-tuning complet per a cada arquitectura amb checkpoint font compatible.
3. L'arquitectura, els noms i l'ordre dels predictors, la longitud de seqüència i les dimensions de capes han de coincidir.
4. La transferència només es considera executada quan existeixen
   dades harmonitzades, checkpoints compatibles i mètriques calculades.
5. La grip espanyola pot requerir proxies històrics parcials. No
   s'han d'equiparar automàticament amb les definicions modernes.

## Limitacions que s'han de declarar

- Canvis en la vigilància i notificació de COVID-19.
- Cobertura limitada dels indicadors clínics.
- Cobertura desigual de les variables socioeconòmiques i climàtiques.
- Desplaçament de distribució entre períodes.
- Objectiu de mortalitat reportada amb una distribució asimètrica
  i molts valors zero.
- Dependència entre etiquetes setmanals consecutives.
- Transferència entre malalties amb definicions i registres diferents.