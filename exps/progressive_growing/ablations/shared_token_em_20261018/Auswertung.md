# Ablation: Token-Nachtraining bei unveränderter Struktur

Der neue Test unterstützt die Hypothese auf den ausgewählten Clustern: Das Nachtraining auf tatsächlicher Token-Likelihood verbessert die reservierte Vergleichshälfte bei den beiden größeren Clustern. Das Ausgangsmodell bleibt beim kleinen Cluster die bessere Wahl für diese Variante. Zusätzliches Training auf Cluster-IDs erklärt nur einen kleinen Teil des Gewinns.

## Prüfung vorhandener Ablationen

Geprüft wurden die vorhandenen Ablationstabellen, die Rohprotokolle, die Bewertungsroutinen und die verwendeten Trainingspfade. Die verschiedenen Tokenisierungen wurden getrennt behandelt. Niedrige Werte aus einem gemeinsamen OOV-Zustand wurden nicht als echte Token-Perplexity gewertet.

Die gewählte vorhandene Vollvokabular-F2LLM-Konfiguration verwendet 800 Tokencluster, 200 äußere Satzcluster sowie initial 2 und final 4 Heads. Für die bereits fertigen 114 Cluster ergibt der direkte Vergleich mit derselben Clusterauswahl bei 200 Tokenclustern:

- 800 Tokencluster: 9,5500 Bits pro echtem Token.
- 200 Tokencluster: 9,7180 Bits pro echtem Token.

Diese retrospektiven Werte stammen aus auf vier Nachkommastellen gedruckten Protokollen und sind nach echten Validierungstokens gewichtet. Sie verwenden die bisherigen bedingten Head-Zuordnungen. Der neue Vergleich unten marginalisiert dagegen über die inneren Heads. Die beiden Zahlenarten sind deshalb nicht unmittelbar gleichzusetzen. Die bereits getesteten headabhängigen Emissionen und die kombinierte postestep-Variante waren kein sauberer Test des hier untersuchten Nachtrainings mit fest geteilten Emissionen.

## Versuchsaufbau

Es wurden ausschließlich die fertigen äußeren Satzcluster 61, 24 und 14 verwendet. Die Auswahl erfolgte nach Trainingsgröße unter fertigen Checkpoints, nicht nach beobachteter Verbesserung. Alle anderen Satzcluster wurden in diesem Test nicht nachtrainiert und blieben unverändert.

| Arm | Änderung gegenüber dem gleichen gespeicherten Ausgangsmodell |
|---|---|
| Ausgangsmodell | Innere Head-Prioren einmal anhand der Trainingstokens angepasst; keine weiteren PC-Updates. |
| Cluster-Kontrolle | Zusätzliches EM auf den ursprünglichen Tokencluster-IDs. |
| Token-Nachtraining | EM mit weicher Evidenz aus tatsächlichen Token-IDs; Padding wird marginalisiert. |

Beide Nachtrainingsarme verwenden dieselbe Struktur, feste geteilte Vollvokabular-Emissionen, gleiche Startparameter und Prioren, gleiche Zufallsseeds, Batchgröße 256, Pseudocount 0,1, Inertia 0,99, maximal 10 Epochen und Early Stopping mit Geduld 2. Es entstehen keine neuen Cluster, Knoten oder Kanten. Die trainierten Parameter sind die Verteilungen über Tokencluster an den HCLT-Blättern und die Summengewichte; die Token-Emissionstabellen selbst bleiben unverändert.

Die vorhandene Validierungsmenge jedes Clusters wurde mit festem Seed in zwei Hälften geteilt. Eine Hälfte wählte den Checkpoint einschließlich Epoche 0, die andere lieferte den abschließenden Vergleich. Diese Daten wurden schon in früheren explorativen Ablationen verwendet; dies ist kein neuer unabhängiger Benchmark-Test.

## Ergebnisse auf der reservierten Vergleichshälfte

| Satzcluster | Trainingssätze | Ausgangs-PPL | Cluster-Kontrolle | Token-Nachtraining | Gewählte Epoche Cluster / Token |
|---|---:|---:|---:|---:|---:|
| 61 | 3943 | 1487,1 | 1486,6 | 1487,1 | 4 / 0 |
| 24 | 33323 | 940,9 | 935,6 | 882,3 | 4 / 10 |
| 14 | 57869 | 1520,8 | 1513,8 | 1421,3 | 1 / 10 |
| **Tokengewichtet** | — | **1318,3** | **1312,2** | **1238,2** | — |

Der Vergleich umfasst 243253 echte Tokens. Das Token-Nachtraining senkt die aggregierte Perplexity um 6,08 % gegenüber dem Ausgangsmodell und um 5,64 % gegenüber dem zusätzlichen Cluster-Training.

Berechnung aus den aufsummierten natürlichen Log-Likelihoods und echten Tokenzahlen:

`BPT = -sum(LL) / (ln(2) * sum(nonpad_tokens))`

`PPL = exp(-sum(LL) / sum(nonpad_tokens))`

Es werden weder Cluster-Perplexities noch Sätze gleichgewichtet gemittelt. Zwischenwerte behalten volle Präzision; angezeigt werden PPL auf eine, BPT auf vier und Prozentänderungen auf zwei Nachkommastellen, jeweils auf den nächsten Wert mit gerader Endziffer bei exakten Halbwerten. Die Aggregation wurde unabhängig mit Decimal bei 50-stelliger Präzision gegengeprüft.

## Einordnung

Der Gewinn erfordert in diesem Test keine zusätzlichen Leaf-Cluster. Das spricht dafür, zunächst das Trainingsziel an tatsächliche Tokens anzupassen und die vorhandene Parameterteilung beizubehalten. Beim kleinen Cluster greift Early Stopping auf das Ausgangsmodell zurück. Die beiden größeren Token-Läufe wählen die letzte erlaubte Epoche; der Test bestimmt daher keinen optimalen Trainingsumfang.

Zusätzliches Leaf-Growing wurde hier nicht getestet. Der Befund zeigt weder, dass es nötig ist, noch dass es schaden muss. Ebenso belegen die drei ausgewählten Cluster noch keine Verbesserung des vollständigen Modells: Die berichtete Perplexity ist bedingt auf den jeweiligen äußeren Satzcluster, während innerhalb dieses Clusters exakt über die Heads marginalisiert wird.

## Prüfungen und Nachvollziehbarkeit

- Vollvokabular-Normierung und Padding-Verhalten an einem unabhängig durchgezählten kleinen Beispiel geprüft.
- GPU-Likelihoods je Cluster mit einer unabhängigen Float64-CPU-Auswertung des PC-DAG verglichen.
- Marginalisierung aller Positionen ergibt Wahrscheinlichkeit eins.
- Unveränderte Knoten- und Kantenzahlen beim Nachtraining geprüft.
- Gleiche Checkpoint-Hashes, Seeds, Vergleichssätze und Tokenzahlen zwischen den Armen überprüft.
- Beide Trainingsjobs mit Exitcode 0 abgeschlossen; frühere Benutzerjobs unverändert.

Jobs: Token-Arm `47340495`, Cluster-Kontrolle `47340503`. Der erste Anlauf `47340487` scheiterte vor dem Training an der Protokollausgabe; der Fehler wurde korrigiert.

Remote-Verzeichnis: `/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/shared_token_em_20261018`.

Rohwerte: `results-47340495/*.jsonl` und `results-47340503/*.jsonl`. Aggregation und unabhängige Gegenprüfung: `compare_arms.py`, vollständige Ausgabe: `comparison.json`. Quellen, Parameter und Audit: `manifest.json`, `existing_audit.jsonl`, `README.md`. Die neuen Checkpoints liegen ausschließlich im isolierten Remote-Testverzeichnis; bestehende Modelle wurden nicht überschrieben.
