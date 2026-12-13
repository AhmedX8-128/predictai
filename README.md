# PredictAI · Machine condition monitoring

[العربية](README.ar.md) · [Demo video](docs/demo.mp4) · [Portfolio copy](docs/portfolio.md)

Which machine readings need attention? PredictAI scores six inputs with a random forest and saves each named machine’s history in SQLite. An operator can check a reading, compare recent scores and identify machines over the alert threshold.

**59 of 68 failures detected** with eight false alerts on 2,000 synthetic AI4I rows. The model classifies a current reading. Predicting failure within a future time window requires timestamped machine histories.

![Dashboard running on demo inputs](docs/dashboard.png)

## Run locally

Use Python 3.12 from the repository root. Only load trusted joblib artifacts. Loading a model can execute code.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe start.py
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python start.py
```

**Docker Compose** · Run `docker compose up --build` instead of the local launcher. Use `docker compose down` to stop the containers.

Open the [dashboard](http://127.0.0.1:8501) or [API docs](http://127.0.0.1:8101/docs). The API exposes `GET /health`. Stop the local launcher with Ctrl+C.

## Try the demo

Select **M-002** and **Assess & save**. The supplied model scores the sample at 81%, above its 30% threshold. Switch to M-001 for a low-score example. Submit several readings under one ID to see its trend. The dashboard shows the last ten readings per selected machine.

The API accepts an optional machine ID. Omit it for a stateless prediction. Named readings persist in `data/readings.db` locally or the Compose volume `readings`. The demo has no authentication. Keep it local and use fictional IDs.

```bash
curl -H "Content-Type: application/json" --data-binary @examples/reading.json http://127.0.0.1:8101/predict
curl http://127.0.0.1:8101/machines
curl "http://127.0.0.1:8101/machines/M-002/readings?limit=10"
```


## Model and evaluation

```mermaid
flowchart LR
  A[Streamlit] --> B[FastAPI validation]
  B --> C[Feature engineering]
  C --> D[Random forest]
  D --> E[Score above 0.30]
  E --> A
  E -->|Named readings| F[(SQLite)]
  F --> A
```

The pipeline derives temperature difference, torque × wear and mechanical power. It scales numeric inputs and one-hot encodes product type. Failure indicators and identifiers stay outside the feature set. The stratified split uses seed 15. Five-fold cross-validation runs within the 8,000 training rows.

| Evaluation | Detected | Missed | False alerts | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Pooled cross-validation | 228 | 43 | 29 | 84.13% | 88.72% |
| 2,000-row test split | 59 | 9 | 8 | 86.76% | 88.06% |

![Precision and recall across evaluations](docs/evaluation.png)

The test split was reviewed during development. The original analysis found only 5 of 38 tool-wear failures in cross-validation. Before use in a plant, validate on new machine histories, calibrate scores and quantify the costs of missed failures and unnecessary interventions.

### Reproduce

The bundled synthetic dataset is **AI4I 2020 Predictive Maintenance Dataset** (2020), UCI Machine Learning Repository, [DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV is included unchanged from the supplied project.

```bash
python -m src.model.evaluate
# Optional. Replaces the local model. Restart the API afterwards.
python -m src.model.train
```

The two notebooks cover exploration and model comparisons. Run them in order with the optional notebook dependencies.

## Development

Use the virtual environment's Python for the commands below. In PowerShell replace `python` with `.\.venv\Scripts\python.exe`.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
# Optional notebook kernel
python -m pip install -r requirements-notebooks.txt
```

GitHub Actions runs tests and validates Compose on pushes and pull requests. The application code lives in `api/`, `src/` and `dashboard/`. The research workflow lives in `notebooks/`.
