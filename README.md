# Day-Ahead-Preisprognose DE-LU – Energy Arena (KIT IIP Seminar)

Prognose der deutschen Day-Ahead-Strompreise (Gebotszone DE-LU, 96 Viertelstunden
pro Liefertag) für die Energy Arena (energy-arena.org), Wettbewerb
10.12.2026 – 10.01.2027. Dieses Repo enthält die komplette Pipeline:
Datensammlung, Feature-Bau ohne Look-ahead, alle getesteten Modelle mit
Backtests und den Dauerbetrieb, der automatisch abgibt.

> Starter-Doku der Arena (Installation, Starter-Skripte): [docs/STARTER_README.md](docs/STARTER_README.md)

---

## 1. Die Challenge

| | |
|---|---|
| Challenge 2 | Punktprognose Day-Ahead DE-LU, 96 × 15 min (**operativ umgesetzt**) |
| Challenge 8 / 14 | Quantile / Ensemble (noch nicht umgesetzt) |
| Bewertung | RMSE je Abgabezeitpunkt; gewertet wird die **letzte Abgabe vor jedem Cut-off** (`latest_before_deadline`) |
| Cut-offs | D-3 12:00, D-2 12:00, D-1 07:00, 08:00, 09:00, 10:00, 11:00, 12:00 (D-7 12:00 wird bewusst nicht bedient) |
| Abgabe | `POST /api/v1/submissions`, Header `X-API-Key`, `{"challenge_id":"2","target_start":"YYYY-MM-DDT00:00:00+01:00","values":[96 Werte]}` |

Die Day-Ahead-Auktion (EPEX/Market Coupling) schließt um 12:00 an D-1. Jeder
Cut-off hat daher eine andere **Informationsmenge** – je näher an 12:00, desto
mehr ist bekannt (neuere Wetterläufe, Lastprognose, EXAA-Auktion). Das ist der
Kern des Ansatzes: jedes Modell bekommt exakt die Daten, die zum jeweiligen
Zeitpunkt veröffentlicht waren.

---

## 2. Energiewirtschaftliche Grundüberlegung

Der Day-Ahead-Preis ergibt sich aus der **Merit Order**: Die Nachfrage wird
zuerst durch Erzeugung mit Grenzkosten ≈ 0 (Wind, PV, Must-run) gedeckt, die
**Residuallast** (Last − Wind − PV) durch thermische Kraftwerke. Das teuerste
noch benötigte Kraftwerk setzt den Preis. Daraus folgen die Modellbausteine:

| Treiber | Warum | Umsetzung |
|---|---|---|
| **Residuallast** | entscheidet, welches Kraftwerk preissetzend ist | Last-Prognose minus geschätzte Wind-/PV-Einspeisung |
| **Wind** | größter Hebel auf die Residuallast; Leistung ∝ v³ bis zur Nennwindgeschwindigkeit | Wind 10 m je Wettercluster, **Nabenhöhe (100/120 m) hoch 3**, gekappt bei 13 m/s |
| **PV** | drückt Mittagspreise, formt das Tagesprofil | direkte + diffuse Strahlung je Cluster |
| **Gas + CO₂** | Gaskraftwerke sind meist preissetzend → Brennstoffkosten = Preisniveau | TTF, EUA, Grenzkosten GuD ≈ TTF/0,55 + 0,37·EUA |
| **Interaktionen** | der Preiseffekt von Wind/Last skaliert mit den Brennstoffkosten (Steigung der Merit Order) | Last×Gas, Wind×Gas, PV×Gas, Last×Wind, Knappheit = Last×Gas×(Flaute) |
| **Preisniveau / Persistenz** | Preise sind stark autokorreliert (Kraftwerksverfügbarkeit, Importe, Speicher) | Preisvektoren D-1/D-2/D-7, Tagesmittel/-min/-max, 7-Tage-Mittel |
| **Regelleistung** | Knappheitssignal für flexible Kapazität | FCR/aFRR/mFRR-Kapazitätspreise des Cut-off-Tages |
| **EXAA 10:15** | Wiener Auktion für denselben Liefertag, 1:45 h vor EPEX → bester einzelner Prädiktor für 12:00 | ab D-1 12:00 Feature und 50/50-Mischung mit dem Modell |
| **Kalender** | Nachfrage an Wochenenden/Feiertagen | Wochentag, Feiertag, Anteil Bundesländer mit Feiertag |

Wettercluster: die festen KMeans-Cluster von Eiser et al. (Raster ICON-D2,
Deutschland + 50 km, C = 5 von Nord nach Süd), damit die Ergebnisse mit dem
Referenzpapier vergleichbar sind.

---

## 3. Daten und Look-ahead-Freiheit

Alle Quellen und Pfade: [DATA.md](DATA.md). Kurz:

| Daten | Quelle | ab wann nutzbar |
|---|---|---|
| ICON-D2 (00/03/06/09Z, 10 m + 120 m) | DWD / Open-Meteo | nur D-1-Cut-offs (Horizont 48 h); jeweils neuester fertiger Lauf |
| ECMWF IFS 00Z (10 m + 100 m) | Open-Meteo | ab ~08:00 an D-1; einzige Wetterquelle für D-2/D-3 |
| Lastprognose DA | ENTSO-E | ab D-1 11:00 (Pflichtveröffentlichung bis 10:00) |
| EXAA 10:15 | exaa.at (live), ENTSO-E `sequence=2` (Historie ab 2019) | nur D-1 12:00 |
| Day-Ahead-Preise | ENTSO-E, Ersatz Energy-Charts/SMARD | bis einschließlich Cut-off-Tag |
| TTF / EUA | Yahoo | Schlusskurs des Vortags |
| Regelleistung | regelleistung.net | Ergebnisse des Cut-off-Tages |
| ICON-D2-Proxy (Vortageslauf) | Open-Meteo Previous Runs | nur für Trainingstage ab 10/2024 (ICON-Einzelläufe erst ab 04/2026) |

Regeln ([modeling/cutoffs.py](modeling/cutoffs.py), [modeling/features.py](modeling/features.py)):
- Ein Wert darf nur genutzt werden, wenn er **15 min vor dem Cut-off** veröffentlicht war.
- Jede Speicherung trägt `fetched_at` bzw. die Laufzeit; `check_no_lookahead` prüft jede Feature-Tabelle.
- Offizielle Wind/PV-Prognosen der ÜNB kommen erst nachmittags → nur als Trainingsziel der ersten LightGBM-Stufe, nie als Feature.

`data/` ist im Repo enthalten (Stand des Commits). Der Datenjob
(`update_data.py`, alle 3 h) muss laufen, weil DWD nur den neuesten Lauf
vorhält.

---

## 4. Vorgehen: getestete Modelle

Alle Backtests sind **rollierend**: für jeden Testtag und jeden Cut-off wird
mit dem damaligen Informationsstand neu trainiert und vorhergesagt.
RMSE in €/MWh, Mittel über die Cut-offs. Der 03.12.2026 war ein extremer
Spike-Tag (alle Modelle RMSE > 280) und wird deshalb zusätzlich ausgeklammert.

### 4.1 Drei Modellfamilien, 10 Tage (25.11.–04.12.)
| Modell | Mittel | D-1 12:00 | Fit-Zeit |
|---|---|---|---|
| Naiv (Vortagesprofil) | 84,7 | 72,5 | – |
| Eiser LEAR überarbeitet | 63,9 | 37,7 | 4 s |
| Elastic Net + ARMA(1,1) („SARIMAX-artig“) | 60,4 | 36,6 | 7 s |
| LightGBM zweistufig + Feature Engineering, 90 Tage | **44,3** | **23,4** | 10 s |
| EXAA allein | | 52,9 | |

### 4.2 Lineare Modelle, 30 Tage (05.11.–04.12.)
| Modell | Mittel | ohne 03.12. | D-1 12:00 ohne 03.12. |
|---|---|---|---|
| Eiser klassisch | 81,7 | 55,5 | 50,4 |
| Eiser erweitert (Fuel, Regelleistung, EXAA, Merit-Interaktionen) | 75,7 | 49,5 | 31,5 |
| Komplex linear (+ Nabenwind³, Niveau, Rampen, ARMA, Winterhistorie) | **67,5** | **44,7** | 29,3 |
| EXAA allein | | | 29,1 |
| 50/50 Komplex + EXAA | | | **27,3** |

→ Interaktionen, Preisniveau und Nabenwind³ helfen; ARMA brachte kaum etwas;
das komplexe Modell ist 6× langsamer. Die **Mischung mit EXAA** schlägt beide
Einzelprognosen.

### 4.3 LightGBM mit langer Historie und TimesFM (23.–29.11.)
| Modell | Mittel | D-1 12:00 |
|---|---|---|
| Naiv | 63,4 | 59,8 |
| LightGBM 90 Tage | 41,4 | 18,1 |
| **LightGBM lange Historie (ab 01.10.2025, inkl. Winter)** | **38,6** | 18,7 |
| TimesFM 2.5 univariat (zero-shot) | 91,9 | 65,1 |
| TimesFM 2.5 + Kovariaten (XReg) | 34,4 | 17,8 |
| EXAA allein | | 16,5 |

Feature-Importance LightGBM: `thermal_cost` (Gas × Residuallast) 53–64 %, an
D-1 12:00 dominiert EXAA (74 %) – genau die Merit-Order-Logik aus Abschnitt 2.
TimesFM+XReg war in dieser einen Woche gut, braucht aber eine eigene Umgebung
(JAX) und wurde nur 7 Tage getestet; operativ wurde LightGBM gewählt.

### 4.4 EiserPlus: Trainingsfenster (21.11.–04.12.)
| Fenster | Mittel | ohne 03.12. | 12:00 Mischung mit EXAA, ohne 03.12. |
|---|---|---|---|
| 56 Tage | 98,7 | 52,1 | 27,1 |
| **90 Tage** (Halbwertszeit 21 Tage) | **91,3** | **47,6** | **25,6** |
| EXAA allein | | | 27,4 |

Ergebnisse und Rohprognosen: `logs/*.log`, `data/backtest/`.

---

## 5. Die zwei operativen Modelle

### Account A – LightGBM, lange Historie ([modeling/gbm.py](modeling/gbm.py), Variante `two_stage_fe`)
1. **Stufe 1:** Wetter je Cluster → Wind onshore/offshore und PV in MW (trainiert auf ENTSO-E-Ist-Werten, out-of-fold für Stufe 2).
2. **Residuallast** = Last − geschätzte Erneuerbare.
3. **Stufe 2 Preis** mit Feature Engineering: Residuallast-Form (Abweichung vom Tagesmittel, Rang, Min/Max, 1-h-Rampe, Anteil an der Last), `thermal_cost` = Gaskosten × positive Residuallast, Preisform D-k und D-7, Regelleistung, EXAA-Niveau/-Form/-Differenz zum Vortag, Fuel, Kalender.
- Training auf allen Tagen seit **01.10.2025** (inkl. Winter 2025/26 über den ICON-Proxy), feste Hyperparameter, ~11 s pro Fit.

### Account B – EiserPlus ([modeling/eiser_plus.py](modeling/eiser_plus.py))
- Eiser-LEAR-Kern: **ein Lasso je Viertelstunde** (96 Modelle), asinh-Transformation, Preisvektoren D-k/D-k-1/D-7, Wetter je Cluster, Last, Kalender.
- Erweiterungen: TTF/EUA/Gaskosten, Regelleistung, EXAA, **Merit-Order-Interaktionen** ([modeling/linear.py](modeling/linear.py), Gruppe `merit`), **Preisniveau** (Mittel/Min/Max des Vortags, 7-Tage-Mittel/Std), **Nabenwind³** je Cluster (fehlende Nabenwerte aus 10-m-Wind geschätzt).
- **90 Tage Training, Gewichte 0,5^(Alter/21 Tage)** → jüngste Wochen dominieren. ~5 s pro Fit.

### Beide
- **D-1 12:00:** Abgabe = ½ · (Modell + EXAA 10:15). Fehlt EXAA → Modell allein mit dem 11:00-Informationsstand.
- Fehlende/veraltete Daten: letzter verfügbarer Wert (Fuel, Regelleistung, Last) bzw. Gruppe weglassen; Wetter: neuester verfügbarer Lauf.

---

## 6. Dauerbetrieb und Abgabelogik

[live_runner.py](live_runner.py) + [operational/](operational/):

| Cut-off | Job startet | Ziel | Abgabe |
|---|---|---|---|
| D-1 07:00 … 11:00 | 30 min vorher | morgen | Modell |
| 12:00 | 11:15 | morgen | ½ (Modell + EXAA) |
| | | übermorgen, in 3 Tagen | Modell (D-2 / D-3) |

Ablauf je Slot: Daten aktualisieren (~2 min) → beide Modelle in eigenen
Prozessen mit Timeout (Modell-Deadline 7 min vor Cut-off) → Abgabe je Account
(spätestens 3 min vorher, 3 Wiederholungen) → Archiv unter
`data/live/payloads/<A|B>/<Tag>/`.

Fallbacks: Modell scheitert → frühere Abgabe des Tages bleibt stehen (sie
wird ja weiter gewertet), sonst naives Vortagesprofil. Upload scheitert →
einmal naiv versuchen.

```bash
python live_runner.py plan                                   # nächste Slots
python live_runner.py job --slot "2026-12-04 12:00" --replay # Probelauf (sendet nichts)
python live_runner.py daemon            # Dauerbetrieb, DRY RUN
python live_runner.py daemon --live     # scharf: gibt ab
```

- macOS: `scheduling/*.plist` (launchd) · Windows-VM: `install_windows_tasks.ps1`, Anleitung [WINDOWS_LIVE.md](WINDOWS_LIVE.md)
- **Nur eine Maschine darf `--live` laufen.**
- `.env` (nicht im Repo): `ARENA_API_KEY` (Account A), `ARENA_API_KEY_2` (Account B), `ENTSOE_API_KEY`.

---

## 7. Repo-Struktur

| Pfad | Inhalt |
|---|---|
| `update_data.py`, `data_pipeline/` | Datensammlung (DWD, Open-Meteo, ENTSO-E, EXAA, Yahoo, regelleistung.net, Ersatzquellen) |
| `modeling/` | Cut-offs, As-of-Features, Modelle (`linear`, `linear_plus`, `sarimax_en`, `eiser_plus`, `gbm`, `lstm`) |
| `*_backtest.py`, `linear_ablation.py` | rollierende Backtests der Abschnitte 4.1–4.4 |
| `operational/`, `live_runner.py` | Zeitplan, Live-Prognose, Abgabe, Daemon |
| `scheduling/`, `*.ps1`, `*.sh` | launchd / Windows-Taskplaner |
| `data/` | Datenspeicher (Parquet), Backtest-Ergebnisse |
| `logs/` | Logs der Datenjobs und Backtests (`linear_ablation.log.gz` komprimiert) |
| `tests/` | Tests zu Daten-Pipeline, Look-ahead, DST |
| `docs/STARTER_README.md` | ursprüngliche Starter-Doku der Arena |

Setup: `python -m venv .venv` → `pip install -r requirements.txt`
(Windows/Live-only: `requirements-live.txt`) → `.env` anlegen → `python update_data.py --status`.

---

## 8. Bekannte Grenzen und offene Punkte

- **Preisspitzen** (z. B. 03.12.2026) sagt kein Modell vorher; an 12:00 dämpft EXAA.
- **Weihnachten/Neujahr:** EiserPlus sieht in 90 Tagen keinen Feiertag; LightGBM kennt Weihnachten 2025.
- Backtests nur über 1–4 Wochen im Spätherbst 2026.
- Quantile (Challenge 8) und Ensemble (14) fehlen noch.
- Verpasste Slots (Rechner aus/offline) werden nicht nachgeholt.

## Quellen
- Eiser et al.: LEAR mit ICON-D2-Clustern (Clusterdefinition unter MIT-Lizenz in `data_pipeline/clustering/`).
- Daten: DWD Open Data, Open-Meteo, ENTSO-E Transparency, EXAA, Energy-Charts (CC BY 4.0), SMARD, regelleistung.net, Yahoo Finance.
