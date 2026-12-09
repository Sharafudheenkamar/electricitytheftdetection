# Electricity Theft Detection System

A Django + scikit-learn academic project that simulates smart electricity
meters, monitors transformer energy balance, trains a Random Forest theft
detector on synthetic data, raises investigation alerts, and produces
tariff-based bills and payments.

> **Academic simulation only.** This project never proves electricity theft.
> All data is synthetic, alerts are indicators for human investigation, and the
> tariff rates are illustrative rather than official. See
> [Academic limitations](#academic-limitations).

---

## Features

- **Role-based access control** — custom `User` with `admin` and `consumer`
  roles; strict page permissions and object-level bill isolation.
- **Smart-meter simulation** — cumulative readings with normal, high,
  sudden-drop, irregular, disconnection, missing and abnormal scenarios.
- **Transformer energy monitoring** — supplied vs. consumed energy with
  technical and unexplained loss, missing-data handling and trend charts.
- **Synthetic ML dataset** — reproducible generation, 12,000 default records,
  3,000 consumer groups, group-aware train/test splitting and no single-feature
  labelling.
- **Random Forest classifier** — `n_estimators=150`, `max_depth=12`,
  `random_state=42`, balanced class weights, median imputation and a real
  evaluation report.
- **Prediction history and alerts** — every prediction is stored with its
  feature snapshot and model version; alerts cover suspicious predictions,
  abnormal readings, offline meters, transformer loss and missing data.
- **Automatic billing** — configurable progressive slabs, fixed charges, tax,
  duplicate-period prevention, simulated payments and overdue tracking.
- **Reports** — previews plus CSV and PDF exports for consumption, transformer
  loss, predictions, alerts, billing, payments and ML performance.
- **Dashboards** — Bootstrap 5, Chart.js, stat cards, filters, pagination,
  flash messages and consumer self-service pages.
- **Test suite** — 110 automated tests covering authentication, roles,
  isolation, meters, energy balance, dataset, training, prediction, missing
  models, alerts, tariffs, duplicate bills and payments.

---

## Tech stack

| Layer | Technology |
| --- | --- |
| Web framework | Django 5.1 |
| Database | SQLite for the demo, PostgreSQL-compatible settings |
| ML | scikit-learn, pandas, numpy, Joblib |
| Frontend | Django templates, Bootstrap 5, Chart.js |
| Exports | CSV, ReportLab PDF |
| Configuration | `python-dotenv` |

---

## Project structure

```text
.
├── manage.py
├── requirements.txt
├── .env.example
├── electricity_theft_system/       # settings, root URLs, WSGI/ASGI
├── core/
│   ├── models.py                   # all project models
│   ├── views.py
│   ├── forms.py
│   ├── urls.py
│   ├── decorators.py
│   ├── services/                   # simulation, analysis, billing, alerts, reports
│   ├── ml/                         # dataset generator, trainer, predictor, evaluation
│   │   ├── datasets/               # generated CSV
│   │   └── saved_models/           # Joblib model + metadata JSON
│   ├── management/commands/        # generate_dataset, train_theft_model, simulate_meters, seed_demo
│   ├── templates/core/
│   ├── static/core/css/
│   └── tests/
├── static/
└── media/
```

Only one custom Django app (`core`) is used, and every model lives in
`core/models.py`.

---

## Quick start

Requires Python 3.10+ (tested with Python 3.12).

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your local environment file
cp .env.example .env
# Edit .env and set a real DJANGO_SECRET_KEY

# 4. Create the database schema
python manage.py migrate

# 5. Create demo transformer, tariff, consumers, meters and readings
python manage.py seed_demo --with-admin

# 6. Generate the synthetic dataset and train the model
python manage.py generate_dataset
python manage.py train_theft_model

# 7. Start the development server
python manage.py runserver
```

Open <http://127.0.0.1:8000/>.

### Demo logins

| Role | Username | Password |
| --- | --- | --- |
| Administrator | `admin` | `admin123` |
| Consumer | `consumer1` … `consumer10` | `consumer123` |

The `--with-admin` flag creates the demo administrator. For any non-demo use,
create your own superuser instead:

```bash
python manage.py createsuperuser
```

Superusers automatically receive the `admin` role.

The repository includes a generated dataset and trained model so the ML pages
work immediately. Regenerate them with steps 6 above whenever you change the
feature pipeline or simulation logic.

---

## Environment variables

Copy `.env.example` to `.env`. The important values are:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DJANGO_SECRET_KEY` | dev-only key | Django signing secret. Always change it. |
| `DJANGO_DEBUG` | `True` | Debug mode. Set `False` outside local development. |
| `DJANGO_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Comma-separated allowed hosts. |
| `DB_ENGINE` | `sqlite` | Use `postgres` to enable PostgreSQL. |
| `DB_NAME` | `electricity_theft` | PostgreSQL database name. |
| `DB_USER` | `postgres` | PostgreSQL user. |
| `DB_PASSWORD` | `postgres` | PostgreSQL password. |
| `DB_HOST` | `127.0.0.1` | PostgreSQL host. |
| `DB_PORT` | `5432` | PostgreSQL port. |
| `THEFT_PROBABILITY_THRESHOLD` | `0.60` | Initial suspicious-probability threshold; editable in Settings. |

For PostgreSQL, install a driver such as `psycopg[binary]` and set
`DB_ENGINE=postgres`.

---

## Demo walkthrough

1. Sign in as `admin`.
2. Open **Simulation** and run 30 cycles of 24 simulated hours across all
   meters. Optionally set an extra transformer loss (for example `10%`) to
   demonstrate an energy-loss alert.
3. Review the dashboard, transformer detail and **Energy analysis** pages.
4. Open **Predictions** to see stored probabilities, feature snapshots and
   model version. Run detection again from the page if needed.
5. Open **Alerts** and update an alert to *Under investigation* or *Resolved*
   with remarks. Consumers receive an investigation notification.
6. Open **Billing → Generate bills** for the last 30 days. Generated bills use
   the progressive tariff, fixed charge and tax.
7. Record a simulated payment from a bill page and confirm the status changes
   to *Paid* when the full balance is settled.
8. Export a report from **Reports** as CSV or PDF.
9. Sign in as `consumer1` to see only that consumer's consumption, bills,
   alerts and notifications.

---

## Management commands

| Command | Description | Example |
| --- | --- | --- |
| `seed_demo` | Idempotently create demo transformer, tariff, consumers, meters and readings. | `python manage.py seed_demo --with-admin --days 30` |
| `generate_dataset` | Generate the synthetic CSV dataset. | `python manage.py generate_dataset --records 12000 --seed 42` |
| `train_theft_model` | Train, evaluate and save the Random Forest and metadata. | `python manage.py train_theft_model` |
| `simulate_meters` | Run a finite number of simulation cycles. | `python manage.py simulate_meters --cycles 10 --interval 0 --interval-hours 24` |
| `test` | Run the automated test suite. | `python manage.py test core` |

Simulation is always explicit and finite — nothing runs continuously when the
server starts. Use `--scenario`, `--meter`, `--extra-loss` and
`--no-detection` to control a run.

Useful examples:

```bash
# Simulate one meter with a sudden drop and no waiting between cycles
python manage.py simulate_meters --meter MTR-003 --scenario sudden_drop \
  --cycles 3 --interval 0 --interval-hours 24

# Simulate all meters with extra transformer loss
python manage.py simulate_meters --cycles 5 --interval 0 \
  --interval-hours 24 --extra-loss 12
```

---

## How it works

### 1. Synthetic data

`core/ml/dataset_generator.py` builds consumer groups and four monthly records
per group. Labels come from scenario combinations, with added noise and
overlap. The CSV stores a `consumer_group` column so training can split by
group instead of leaking near-identical rows between train and test.

Default generated data:

- 12,000 records
- 3,000 consumer groups
- 8,308 normal and 3,692 suspicious records in the current artifact
- Fixed seed (`42`) for reproducibility

### 2. ML pipeline

Features (in the exact order used by training and prediction):

1. `avg_daily_consumption`
2. `previous_month_units`
3. `current_month_units`
4. `consumption_change_percent`
5. `night_consumption_ratio`
6. `weekend_consumption_ratio`
7. `meter_reading_variation`
8. `meter_offline_hours`
9. `transformer_loss_ratio`
10. `sudden_drop_flag`
11. `unusual_pattern_score`

Pipeline:

```text
median imputation → RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    random_state=42,
    class_weight="balanced"
)
```

- 80/20 group-aware split.
- Metrics, confusion matrix, classification report and feature importance are
  written to `core/ml/saved_models/model_metadata.json`.
- No metric or prediction is hardcoded. Dashboards read the saved metadata and
  live model results.
- The current illustrative artifact reports accuracy 0.9988, precision 1.0000,
  recall 0.9964 and F1 0.9982 on synthetic test data. These numbers indicate
  fit to the simulation, not real-world performance.

### 3. Prediction and alerts

`core/services/theft_detector.py` extracts features from stored readings in the
last 30 days, calls the persisted model, saves a `TheftPrediction`, and raises
alerts when the suspicious probability exceeds the configured threshold.
Alerts are deduplicated for unresolved alerts in a 24-hour window.

Alert types:

- suspicious ML prediction
- abnormal meter reading
- extended meter offline time
- high transformer energy loss
- missing meter data

Missing or incomplete data produces a low-severity data alert, never a theft
conclusion.

### 4. Transformer energy balance

```text
E_consumed    = sum of consumer interval consumption
E_technical   = E_supplied × technical loss %
E_unexplained = E_supplied − E_consumed − E_technical
loss_percent  = E_unexplained / E_supplied × 100
```

Statuses explicitly distinguish `ok`, `missing_data`, `negative_unexplained`
and `no_supply`.

### 5. Billing

- Configurable progressive slabs (the demo uses ₹3 / ₹4 / ₹5 / ₹6 per unit).
- Fixed charge and percentage tax.
- Bill items store the slab breakdown, fixed charge and tax.
- A database unique constraint plus a service check prevents duplicate bills for
  the same consumer and billing period.
- Payments are simulated; partial payments keep the bill issued, full payment
  marks it paid, and overpayment is rejected.
- Illustrative tariff values only — these are not official utility tariffs.

---

## Authorization model

- `admin` users manage consumers, transformers, meters, simulation, predictions,
  alerts, billing, payments, tariffs, reports, ML operations and settings.
- `consumer` users can only access their own dashboard, consumption, bills,
  notifications and read-only alert information.
- Bills enforce object-level authorization: consumers receive a 404 for another
  consumer's bill, PDF or print page.
- Administrators cannot use consumer-only self-service pages.
- An authenticated consumer without a linked profile is logged out with a clear
  message instead of crashing the dashboard.

---

## Tests

```bash
python manage.py test core
```

Expected: **110 tests passing**. The suite covers:

- login/logout, anonymous redirects, role restrictions and object isolation
- meter reading derivation, scenarios, simulation limits and offline handling
- transformer energy-balance formulas and statuses
- dataset size, reproducibility, validation and group-aware splitting
- model hyperparameters, persisted artifacts, real metrics and prediction shape
- missing-model errors, feature validation and insufficient data
- prediction persistence, thresholds, alert severity, deduplication and views
- progressive slabs, tax, bill items, duplicate prevention and edge cases
- partial/full/over payments, notifications, overdue status and bill PDF/print

The test package switches to a fast password hasher inside the test process so
the suite runs in seconds without affecting normal settings.

---

## Academic limitations

This project is suitable for coursework, demonstrations and architecture
discussion. It is **not** a production theft-detection or billing platform.

- **Synthetic data only.** The model learns simulated scenario patterns. Its
  metrics do not transfer to real utility data.
- **No proof of theft.** A prediction or alert is a review indicator, not
  evidence. Field verification and due process are always required.
- **Simplified feature engineering.** Real systems need weather, holidays,
  occupancy, load profiles, historical tamper evidence and data-quality
  pipelines.
- **No concept drift handling.** The model is trained once and has no automatic
  retraining, monitoring or drift detection.
- **Scenario-based labels.** Dataset labels derive from simulated scenarios, so
  observed performance largely reflects how well the model learns the
  generator's rules.
- **Illustrative tariffs.** Slab rates, fixed charges and taxes are invented for
  the demo and do not represent any official tariff order.
- **Simulated payments.** No payment gateway, reconciliation, refunds or
  financial audit trail exists.
- **Security scope.** Django defaults, role checks and CSRF protection are used,
  but the project is not hardened for public deployment (no rate limiting, MFA,
  audit logging, secret rotation or infrastructure hardening).
- **No hardware integration.** Smart meters, transformer sensors, tamper
  detection and communication protocols are simulated in Python.
- **Single-node execution.** Simulation and detection run synchronously; there
  is no task queue, scheduling service or horizontal scaling.
- **SQLite demo database.** SQLite is convenient for coursework; production
  workloads should use PostgreSQL with backups and operational monitoring.

---

## License and use

Created for academic and educational purposes. Use real consumer data and
automated enforcement only with appropriate legal, privacy and regulatory
oversight.
