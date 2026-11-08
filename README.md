# Customer Personality Segmentation & Real-Time Categorization

An end-to-end production-grade Machine Learning system that partitions customer behavioral and demographic data into distinct personality archetypes using an **Unsupervised-to-Supervised Hybrid Pipeline** (PCA + K-Means Clustering ➔ Logistic Regression Classifier) with **MongoDB Atlas**, **AWS S3 Model Registry**, **FastAPI**, **Docker**, and **GitHub Actions CI/CD**.

---

## 📌 Problem Statement

In modern commerce, understanding customer personas is essential for personalized marketing, optimizing promotional spend, reducing churn, and maximizing Customer Lifetime Value (LTV).

Real-world customer data does not arrive with pre-existing labels (e.g., *"High Spender"*, *"Discount Hunter"*, *"Family Shopper"*). This system dynamically discovers optimal customer clusters using unsupervised learning on raw demographic and transactional data, trains a lightweight classifier on these discovered archetypes, and serves real-time classifications with sub-second latency.

---

## 💡 Proposed Solution & Methodology

This project employs a two-stage **Unsupervised-to-Supervised Transition**:

1. **Unsupervised Discovery (Training Phase):**
   * Raw customer demographic & transaction records are fetched from **MongoDB Atlas**.
   * Feature engineering computes metrics: `Age`, `Total_Spending`, `Days_as_Customer`, `Family_Size`, and `Parental Status`.
   * Outliers are transformed via `PowerTransformer` and features are scaled via `StandardScaler`.
   * **Principal Component Analysis (PCA)** reduces dimensionality while preserving maximum variance.
   * **K-Means Clustering** groups customers into 3 optimal persona clusters (`0`, `1`, `2`).

2. **Supervised Production Classification (Inference Phase):**
   * The discovered cluster labels become target classes.
   * A high-performing **Logistic Regression** classifier is trained and evaluated against the production champion model in **AWS S3**.
   * The accepted champion model is packaged and pushed to the S3 bucket (`customer-segmentation-arpan-1`).

3. **Production Serving (FastAPI Web App):**
   * User inputs customer details via an interactive web interface or API.
   * The model is retrieved/cached directly from AWS S3, instantly categorizing incoming customers into their archetype.

---

## 📊 Dataset

* **Source:** Customer Personality Analysis Dataset
* **Attributes:** 29 features capturing customer demographics (birth year, education, marital status, income, household children), purchase behaviors across channels (wines, fruits, meat, fish, sweets, gold), and engagement metrics (web visits, promotions accepted, recency).
* **Location in Repo:** `notebooks/marketing_campaign.csv`

---

## 🛠️ Tech Stack & Cloud Infrastructure

| Category | Technology |
|---|---|
| **Programming Language** | Python 3.8+ / 3.10+ / 3.13 |
| **Web Framework & API** | FastAPI, Uvicorn, Jinja2, HTML5/CSS3 |
| **Machine Learning** | Scikit-Learn, NumPy, Pandas, Imbalanced-Learn |
| **Unsupervised & Supervised Models** | PCA, K-Means Clustering, Logistic Regression, GridSearchCV |
| **Database** | MongoDB Atlas (Cloud NoSQL DB) |
| **Cloud Model Storage** | AWS S3 Bucket (`customer-segmentation-arpan-1`), Boto3 |
| **Containerization** | Docker, Dockerfile |
| **CI/CD & Deployment** | GitHub Actions, Azure Web App Service / AWS App Runner |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Cloud_Storage["Data & Cloud Storage"]
        DB[(MongoDB Atlas - db1.Customer_Categorizer)]
        S3[(AWS S3 - Model Bucket)]
    end

    subgraph Training_Pipeline["Training Pipeline (Triggered via /train)"]
        DI["1. Data Ingestion\n(Fetch from MongoDB -> Train/Test Split)"]
        DV["2. Data Validation\n(Schema Validation & Drift Detection)"]
        DT["3. Data Transformation\n(Feature Engineering + Scaling + PCA + KMeans Labelling)"]
        MT["4. Model Trainer\n(GridSearchCV / Logistic Regression)"]
        ME["5. Model Evaluation\n(Challenger Model vs S3 Champion Model)"]
        MP["6. Model Pusher\n(Upload Accepted model.pkl to AWS S3)"]
        
        DI --> DV --> DT --> MT --> ME
        ME -- "If Accepted" --> MP
    end

    subgraph Serving_Layer["Real-Time Inference Layer"]
        UI["Web Browser Client (customer.html)"]
        API["FastAPI Backend (app.py)"]
        PP["Prediction Pipeline (prediction_pipeline.py)"]
        
        UI -->|POST Form Data| API
        API --> PP
        PP -->|Download & Cache| S3
        PP -->|Predict Cluster Class| API
        API -->|Render Cluster Result| UI
    end

    DB -->|Read 2,240 records| DI
    MP -->|Push model.pkl| S3
```

---

## ⚙️ Environment Variables & Configuration

Create a `.env` file in the project root (refer to `.env.example`):

```env
# MongoDB Atlas Connection URI
MONGO_DB_URL=mongodb+srv://<username>:<password>@cluster1.n44q6bn.mongodb.net/?retryWrites=true&w=majority

# AWS IAM Credentials
AWS_ACCESS_KEY_ID=AKIA...
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_DEFAULT_REGION=us-east-1

# AWS S3 Bucket Names
TRAINING_BUCKET_NAME=customer-segmentation-arpan-1
PREDICTION_BUCKET_NAME=customer-segmentation-arpan-1

# Local Server Host & Port
APP_HOST=127.0.0.1
APP_PORT=5000
```

> [!IMPORTANT]
> The `.env` file is protected and ignored by `.gitignore` and `.dockerignore`. Never commit real credentials to GitHub.

---

## 🚀 How to Run Locally

### Step 1: Clone the Repository
```bash
git clone https://github.com/Arpan-9907/EndtoEnd_ML_Projects.git
cd EndtoEnd_ML_Projects
```

### Step 2: Create and Activate Virtual Environment
* **Using Python venv:**
  ```powershell
  python -m venv env
  .\env\Scripts\activate      # Windows
  # source env/bin/activate   # Linux / macOS
  ```
* **Or using Conda:**
  ```bash
  conda create -n customer_seg python=3.10 -y
  conda activate customer_seg
  ```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
pip install boto3 certifi python-dotenv mypy-boto3-s3 dill pyyaml imbalanced-learn python-multipart
```

### Step 4: Populate MongoDB Atlas (One-Time Setup)
Import `notebooks/marketing_campaign.csv` into MongoDB Atlas:
* **Database Name:** `db1`
* **Collection Name:** `Customer_Categorizer`
* **Network Access in Atlas:** Ensure your IP address (or `0.0.0.0/0`) is whitelisted in MongoDB Atlas Network Access.

### Step 5: Start the Application Server
```bash
python app.py
```
Terminal output:
```text
=================================================================
🚀 Customer Categorizer Server started successfully!
👉 Local Web App URL:   http://127.0.0.1:5000/
👉 Model Training URL:  http://127.0.0.1:5000/train
=================================================================
INFO:     Uvicorn running on http://127.0.0.1:5000 (Press CTRL+C to quit)
```

### Step 6: Train the Model & Push to S3
Open your browser and navigate to:
```text
http://127.0.0.1:5000/train
```
* Reads records from MongoDB Atlas.
* Runs validation, PCA, and KMeans clustering.
* Trains and evaluates the model.
* Pushes `model.pkl` to your AWS S3 bucket.
* Returns `Training successful !!`.

### Step 7: Make Live Real-Time Predictions
Open your browser and navigate to:
```text
http://127.0.0.1:5000/
```
Enter customer demographic and transaction parameters into the form and click **Predict Customer Cluster** to see instant cluster categorization.

---

## 🐳 Running with Docker Locally

1. **Build Docker image:**
   ```bash
   docker build -t customer-categorizer:latest .
   ```
2. **Run container with your `.env` configuration:**
   ```bash
   docker run -d -p 5000:5000 --name customer-app --env-file .env customer-categorizer:latest
   ```
3. Open `http://localhost:5000/` in your browser.

---

## ☁️ Cloud CI/CD Deployment (Azure Web App)

The repository includes [`.github/workflows/main.yml`](.github/workflows/main.yml) for automated deployments on git push to `main`:

1. **Add Secrets in GitHub:**
   In your repository: **Settings** > **Secrets and variables** > **Actions** > **New repository secret**:
   * `AZURE_LOGIN_SERVER` (e.g. `youracr.azurecr.io`)
   * `REGISTRY_USERNAME` (ACR admin username)
   * `REGISTRY_PASSWORD` (ACR admin password)
   * `REPO_NAME` (Docker image name, e.g. `customerseg`)
   * `AZURE_CREDENTIALS` (Service principal JSON credentials)

2. **Configure Azure App Service Environment Variables:**
   Under **Configuration > Application Settings** in the Azure Portal:
   * `MONGO_DB_URL`
   * `AWS_ACCESS_KEY_ID`
   * `AWS_SECRET_ACCESS_KEY`
   * `AWS_DEFAULT_REGION` = `us-east-1`
   * `TRAINING_BUCKET_NAME` = `customer-segmentation-arpan-1`
   * `WEBSITES_PORT` = `5000`

---

## 📂 Project Directory Structure

```text
├── .github/workflows/       # GitHub Actions CI/CD workflows (Azure deployment)
├── config/                  # Schema & model configuration YAML files
│   ├── model.yaml           # Model hyperparameters (GridSearchCV & LogisticRegression)
│   ├── schema.yaml          # Data schema definition & validation rules
│   └── prediction_schema.yaml # Input schema for prediction pipeline
├── notebooks/               # EDA & feature engineering notebooks
├── src/                     # Core project source code
│   ├── cloud_storage/       # AWS S3 file upload/download/sync operations
│   ├── components/          # 6 core ML pipeline components
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   ├── data_clustering.py
│   │   ├── model_trainer.py
│   │   ├── model_evaluation.py
│   │   └── model_pusher.py
│   ├── configuration/       # MongoDB Atlas & AWS S3 connection clients
│   ├── constant/            # Application, database, S3, & pipeline constants
│   ├── data_access/         # MongoDB collection export to DataFrame
│   ├── entity/              # Pipeline ConfigEntity and ArtifactEntity definitions
│   ├── exception/           # Custom exception handling with script & line tracking
│   ├── logger/              # Production logging with dual file & console streaming
│   ├── ml/                  # S3 model wrappers & evaluation metrics
│   ├── pipeline/            # TrainPipeline and PredictionPipeline orchestrators
│   └── utils/               # Generic utilities (YAML I/O, object serialization)
├── static/                  # Web static files (CSS styling)
├── templates/               # Jinja2 HTML templates (customer.html)
├── .dockerignore            # Docker ignore patterns (excludes .env and artifacts)
├── .env.example             # Safe environment variable template
├── .gitignore               # Git ignore rules for credentials, artifacts, & venv
├── app.py                   # FastAPI application & entrypoint
├── Dockerfile               # Production container image definition
├── requirements.txt         # Project package dependencies
└── setup.py                 # Source code distribution package setup
```

---

## 👨‍💻 Author & Contributions
* **Project Name:** Customer Personality Segmentation & Categorization
* **Repository:** [EndtoEnd_ML_Projects](https://github.com/Arpan-9907/EndtoEnd_ML_Projects)
