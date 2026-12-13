# NEXUS Commerce Intelligence

**NEXUS 2.0 — AI-Powered Commerce Intelligence & Predictive Analytics Platform**

NEXUS Commerce Intelligence is an end-to-end portfolio project built around the Brazilian Olist e-commerce dataset. It brings together commerce analytics, a PostgreSQL data warehouse, a Python/FastAPI backend, a Next.js dashboard, SQL analytics and machine-learning workflows in one project.

> **Project status:** Active development. This README records the implementation and repository contents available as of **14 December 2026**. Features described as planned or in progress should not be interpreted as completed or production-deployed.

---

## Project goals

- Organise e-commerce data into a structured PostgreSQL warehouse.
- Build reusable SQL and Python analytics for sales, customers, products and operations.
- Provide API services for dashboard and analytical workflows.
- Develop predictive workflows for delivery delays, repeat purchases and category demand.
- Present business metrics through a web dashboard.
- Keep the codebase structured, reproducible and ready for further AI-assisted analytics work.

## Current implementation snapshot

The repository currently contains the following work:

| Area | Work present in the repository |
|---|---|
| Data platform | PostgreSQL project setup and documented `raw`, `staging`, `mart` and `analytics` schema organisation |
| SQL analytics | Sales, product, operations, customer segmentation and repeat-purchase analysis scripts |
| Backend | FastAPI application, configuration/database modules, and customer, delivery, health, operations, product and sales routers |
| Customer intelligence | RFM segmentation workflow and repeat-purchase feature/model experiments |
| Predictive analytics | Delivery-delay prediction and repeat-purchase classification workflows, including evaluation and calibration artifacts |
| Demand forecasting | Category-demand forecasting scripts, prepared datasets and evaluation artifacts |
| Frontend | Next.js application under `frontend/`; dashboard UI is under active development |
| Application assets | Existing application package under `app/` |
| Documentation | Project scope and KPI glossary under `docs/` |
| Container setup | `Dockerfile` and `docker-compose.yml` are present |

The repository also contains generated analytical artifacts such as plots, CSV evaluation outputs, JSON metrics and saved model files. Their presence documents experimentation; it does not by itself imply that every model or dashboard workflow is integrated into the running application.

## Main analytics domains

### 1. Sales analytics
- Sales and revenue analysis using the Olist order and payment data.
- SQL assets for sales analytics.
- Dashboard work for sales KPIs, trends, payment methods and order status is in progress.

### 2. Customer intelligence
- Customer-level analysis and RFM segmentation.
- Repeat-purchase feature engineering, model comparison, calibration and evaluation work.

### 3. Product and category analytics
- Product/category analysis using order-item and product data.
- SQL assets for product analytics.
- Category-demand forecasting workflow and forecast outputs.

### 4. Operations intelligence
- Delivery and operational analytics.
- Delivery-delay feature engineering, model training, threshold analysis and evaluation artifacts.

### 5. Predictive analytics
- Repeat-purchase prediction experiments.
- Delivery-delay prediction workflow.
- Category-level demand forecasting workflow.

## Technology stack

| Layer | Technologies |
|---|---|
| Database | PostgreSQL 17; project database: `nexus_commerce` |
| Data organisation | PostgreSQL schemas: `raw`, `staging`, `mart`, `analytics` |
| Backend | Python, FastAPI, Pydantic, SQL/database integration |
| Frontend | Next.js 16, React 19, TypeScript |
| Analytics / ML | Python, pandas, NumPy, scikit-learn and supporting scientific Python libraries |
| Query layer | SQL |
| Deployment setup | Docker, Docker Compose |
| Version control | Git and GitHub |

Exact dependency versions should be taken from `pyproject.toml` and `requirements.txt` in this repository.

## Dataset

The project uses the **Brazilian Olist e-commerce public dataset**. The working source inventory includes these CSV datasets:

- `olist_customers_dataset.csv`
- `olist_geolocation_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`

Raw source data is intended to remain local and is excluded from Git using `.gitignore` rules for `data/raw/`.

## Repository structure

```text
nexus-commerce-intelligence/
├── api/
│   ├── core/                 # Configuration and database modules
│   ├── routers/               # Customer, delivery, health, operations, product and sales APIs
│   ├── schemas/               # API schemas
│   ├── services/              # Backend business services
│   └── main.py                # FastAPI application entry point
├── app/                       # Application package and UI-related work
├── artifacts/                 # Generated datasets, charts, metrics and model artifacts
├── docs/
│   ├── data_dictionary/       # KPI definitions and glossary
│   └── project_scope.md       # Project scope
├── frontend/                  # Next.js / React / TypeScript application
├── sql/
│   ├── analytics/             # Sales, product, operations and customer/ML SQL
│   ├── mart/                  # Mart-layer SQL
│   └── staging/               # Staging-layer SQL
├── src/
│   ├── customer_analytics/    # Customer segmentation
│   ├── data/                  # Data profiling and quality checks
│   ├── forecasting/           # Demand forecasting workflow
│   └── models/                # Delivery-delay and repeat-purchase ML workflows
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Local development setup

### 1. Clone the repository

```bash
git clone https://github.com/mr-akash12/nexus-commerce-intelligence.git
cd nexus-commerce-intelligence
```

### 2. Configure environment variables

Create local environment configuration based on the variables required by the backend and database configuration. Keep credentials, API keys and `.env` files out of Git. Never commit real passwords or secrets.

### 3. Set up Python dependencies

Create and activate a virtual environment, then install the dependencies declared by the project:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. Database

The local PostgreSQL database used during development is named `nexus_commerce`. The project is organised around the `raw`, `staging`, `mart` and `analytics` schemas. Use the SQL scripts under `sql/` and the project documentation when setting up or loading the database.

### 5. Backend and frontend

Backend and frontend startup commands should be followed from their respective project configuration and scripts. Check `api/`, `frontend/package.json`, `pyproject.toml`, `requirements.txt` and `docker-compose.yml` for the current commands and required environment variables.

> Setup instructions will be expanded after a clean-clone installation and Docker Compose workflow have been verified.

## Data and security practices

- Keep `.env` files, passwords, tokens and API keys out of version control.
- Keep raw source datasets local; do not commit private or restricted data.
- Review generated artifacts and model files before publishing changes.
- Treat model metrics as experiment-specific results and consult the corresponding evaluation files for their validation context.
- Do not expose database credentials or unrestricted database access through the API or dashboard.

## Current development status — 14 December 2026

- [x] Git repository initialised locally.
- [x] Initial project commit created locally (`b9c15d5`).
- [x] Backend, SQL, documentation, application and analytics/ML artifacts included in the initial commit.
- [x] `.gitignore` includes rules for environment files, Python environments, Node/Next.js build output and raw data folders.
- [ ] Confirm successful push of the complete repository to GitHub.
- [ ] Verify that the `frontend/` source is tracked as ordinary files in the main repository, not as an embedded Git repository.
- [ ] Complete and verify the Sales Analytics dashboard UI.
- [ ] Verify clean-clone setup, database initialisation and Docker Compose startup.
- [ ] Add verified screenshots, API documentation, tests and demo instructions as those items are completed.

## Next development session

The next session should begin by confirming the GitHub push and checking the repository contents, especially the frontend directory. After that, continue the Sales Analytics dashboard implementation, validate it against the existing API data, and update this README only with work that has actually been completed and checked.

## Author

**Akash Kumar Nayak**

GitHub: [@mr-akash12](https://github.com/mr-akash12)

Repository: [nexus-commerce-intelligence](https://github.com/mr-akash12/nexus-commerce-intelligence)

---

*This is an actively developed portfolio project. The README will be updated as implementation, testing and integration progress.*
