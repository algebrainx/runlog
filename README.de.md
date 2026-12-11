# runlog

Ein lokaler Experiment-Tracker ohne Abhängigkeiten für ML-Entwickler: eine einzige Python-Datei, kein Server, kein Account.
Jeder Lauf ist ein Ordner in `.runlog/` - zum Committen oder Ignorieren.

Kernfunktion: `compare A B` beantwortet **"Warum unterscheiden sich diese beiden Läufe?"** - Parameter, Metriken,
Git-Commit, uncommittete Änderungen, installierte Pakete, Python und GPU.

## Schnellstart

```bash
python runlog.py wrap --param lr=0.1 --parse "loss=(?P<loss>[\d.]+)" -- python train.py --lr 0.1
python runlog.py ls
python runlog.py summary         # kompakte Übersicht: Status, Zeit, pro Projekt, letzte Läufe
python runlog.py compare <ID-A> <ID-B>      # IDs dürfen abgekürzt werden
python runlog.py best --metric val_loss --min
python runlog.py export --csv runs.csv
```

Als Bibliothek:

```python
from runlog import Run

with Run("mein-projekt", params={"lr": 1e-3, "seed": 42}, tags=["baseline"]) as run:
    run.log(loss=0.5, step=1)
    run.set_summary(best_val_acc=0.91)
    run.save_artifact_path("model.pt")   # speichert Pfad + sha256 + Größe
```

Bei einer Exception wird der Lauf als `failed` markiert und der Fehlertext gespeichert.
Speicherort: `Run(..., root=...)`, sonst `$RUNLOG_DIR`, sonst `./.runlog`.

Befehle: `ls`, `show`, `compare`, `best`, `tail`, `export`, `rm`, `wrap` (Details im englischen [README](README.md)).

Grenzen: keine Oberfläche, keine Plots, Artefakte werden nur referenziert. Python 3.8+, nur Standardbibliothek, MIT-Lizenz.

Hart beendete Läufe (kill -9, Stromausfall): Während ein Lauf aktiv ist, aktualisiert ein Hintergrund-Thread alle 5 s
die Datei `heartbeat` (`Run(..., heartbeat=SEKUNDEN)` oder `RUNLOG_HEARTBEAT`; `0` schaltet ab). `ls`/`show` zeigen einen
Lauf mit Status `running`, dessen Heartbeat älter als das Dreifache des Intervalls ist (und dessen Prozess auf diesem Rechner
nicht mehr existiert), als `crashed`. `runlog gc --mark-crashed` schreibt den Status dauerhaft.
