# Customer Personality Segmentation (End-to-End MLOps)

An end-to-end production Machine Learning application designed to segment customers into distinct behavioral personas based on demographic data, purchasing behavior, and campaign engagement. Built with **FastAPI**, **Scikit-learn**, **MongoDB Atlas**, **AWS S3**, and containerized using **Docker** for cloud deployment on **Render.com** (with AWS EC2 support).

---

## 📌 Problem Statement

Customer segmentation is crucial for modern businesses, e-commerce platforms, and retail stores to tailor marketing campaigns, personalize product recommendations, and optimize customer lifetime value (LTV). 

This project solves customer segmentation using an automated, end-to-end MLOps workflow:
1. **Unsupervised Clustering**: Identifies distinct customer groups using PCA dimensional reduction and K-Means clustering.
2. **Supervised Classification**: Trains a robust classification pipeline to dynamically predict which cluster/persona a new customer belongs to in real-time.
3. **Automated Retraining**: Triggers full pipeline retraining on fresh MongoDB data and automatically publishes production-ready models to AWS S3.
4. **Interactive Web App**: Provides an intuitive UI to submit customer profile attributes and receive instant segmentation results.

---

## 🛠️ Tech Stack

- **Core Language**: Python 3.10+
- **Web Framework**: FastAPI, Uvicorn, Jinja2 Templates
- **Machine Learning**: Scikit-Learn (PCA, KMeans, LogisticRegression), Imbalanced-Learn, NumPy, Pandas
- **Database**: MongoDB Atlas (Cloud NoSQL for customer training records)
- **Model Storage**: AWS S3 (Cloud artifact repository for production `model.pkl`)
- **Containerization**: Docker
- **Deployment**: Render.com (Primary Web Service) / AWS EC2

---

## 🏗️ Architecture & Pipeline Flow

```mermaid
flowchart TD
    subgraph Data Layer
        A[MongoDB Atlas Cluster] -->|Customer Data| B[Data Ingestion]
    end

    subgraph MLOps Pipeline [/train]
        B --> C[Data Validation]
        C --> D[Data Transformation & Feature Engineering]
        D --> E[PCA & K-Means Clustering]
        E --> F[Supervised Model Training]
        F --> G[Model Evaluation]
        G -->|Approved Model| H[Model Pusher]
    end

    subgraph Cloud Storage
        H -->|Push model.pkl| I[AWS S3 Bucket]
    end

    subgraph Production Serving [/predict]
        I -->|Load model.pkl| J[FastAPI Web Application]
        K[User / Client Form] -->|Customer Demographics| J
        J -->|Real-time Persona Prediction| L[Predicted Cluster Output]
    end
```

---

## 📁 Repository Structure

```text
Customer_Categorizer/
├── .github/                      # CI/CD Workflows
├── config/
│   └── schema.yaml               # Dataset schema and column types
├── src/                          # Main project source package
│   ├── components/               # Pipeline components
│   │   ├── data_ingestion.py     # MongoDB data extraction
│   │   ├── data_validation.py    # Schema & drift validation
│   │   ├── data_transformation.py# Feature engineering & scaling
│   │   ├── model_trainer.py      # Clustering & classifier training
│   │   ├── model_evaluation.py   # Model performance vs S3 baseline
│   │   └── model_pusher.py       # Uploads approved model.pkl to S3
│   ├── configuration/            # MongoDB & AWS connection managers
│   ├── constant/                 # App and pipeline constants
│   ├── entity/                   # Config & artifact entity definitions
│   ├── pipeline/
│   │   ├── training_pipeline.py  # End-to-end retraining coordinator
│   │   └── prediction_pipeline.py# Real-time inference engine
│   ├── exception.py              # Custom centralized exception handler
│   └── logger.py                 # Structured file and console logging
├── templates/
│   └── customer.html             # Web UI for interactive customer prediction
├── static/css/style.css          # Frontend styling
├── app.py                        # FastAPI web application server
├── Dockerfile                    # Production Docker container definition
├── requirements.txt              # Production Python dependencies
├── .env.example                  # Environment variable blueprint
└── README.md                     # Project documentation
```

---

## ⚙️ Environment Variables

The project requires the following environment variables. Create a `.env` file in the project root based on `.env.example`:

| Variable | Description | Example |
| :--- | :--- | :--- |
| `MONGODB_URL` | MongoDB Atlas Connection String | `mongodb+srv://user:pass@cluster.mongodb.net/?retryWrites=true&w=majority` |
| `AWS_ACCESS_KEY_ID` | AWS IAM Access Key | `AKIA...` |
| `AWS_SECRET_ACCESS_KEY` | AWS IAM Secret Access Key | `wJalrXUtnFEMI/K7MDENG/bPxRfiCY...` |
| `AWS_DEFAULT_REGION` | AWS Region where S3 bucket resides | `us-east-1` |
| `TRAINING_BUCKET_NAME` | S3 Bucket to store `model.pkl` | `customer-segmentation-arpan-1` |
| `PORT` | Web server listening port (optional) | `5000` |

> 🔒 **Security Notice:** The `.env` file is included in `.gitignore` and must never be committed to Git.

---

## 🚀 Local Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Arpan-9907/EndtoEnd_ML_Projects.git
cd EndtoEnd_ML_Projects
```

### 2. Create and Activate a Virtual Environment
**Using Python venv (Windows PowerShell):**
```powershell
python -m venv env
.\env\Scripts\Activate.ps1
```

**Using Python venv (macOS / Linux):**
```bash
python3 -m venv env
source env/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your MongoDB and AWS S3 credentials:
```bash
cp .env.example .env
```

### 5. Run the Application
```bash
python app.py
```
The server will start locally at:
👉 **`http://127.0.0.1:5000`**

---

## 🌐 Application Endpoints

- **Customer Prediction Web UI**: `http://127.0.0.1:5000/`
  - Fill in customer details (Age, Education, Income, Spending in categories, Days as customer, etc.).
  - Click **Predict Customer Cluster** to see the predicted persona (e.g. Cluster 0, 1, or 2).
- **Trigger Pipeline Retraining**: `http://127.0.0.1:5000/train`
  - Fetches latest customer dataset from MongoDB Atlas.
  - Executes data validation, transformation, clustering, and model training.
  - Evaluates accuracy and pushes the resulting `model.pkl` directly to your AWS S3 bucket.

---

## 🐳 Running with Docker Locally

### 1. Build the Docker Image
```bash
docker build -t customer-segmentation .
```

### 2. Run the Container with Environment Variables
```bash
docker run -d -p 5000:5000 --env-file .env customer-segmentation
```
Open `http://localhost:5000` in your web browser.

---

## ☁️ Deployment Guides

### Option 1: Deploy on Render.com (Recommended)

1. **Sign in to Render**: Log in at [Render.com](https://render.com).
2. **New Web Service**: Click **New +** -> **Web Service**.
3. **Connect Repository**: Select `Arpan-9907/EndtoEnd_ML_Projects`.
4. **Configure Service**:
   - **Name**: `customer-segmentation`
   - **Region**: Choose closest to your S3 bucket (e.g., `Oregon (US West)` or `Ohio (US East)`).
   - **Environment**: **Docker** (Render auto-detects `Dockerfile`).
   - **Instance Type**: **Free** or **Starter**.
5. **Add Environment Variables**: Under the **Environment Variables** tab, add:
   - `MONGODB_URL`
   - `AWS_ACCESS_KEY_ID`
   - `AWS_SECRET_ACCESS_KEY`
   - `AWS_DEFAULT_REGION`
   - `TRAINING_BUCKET_NAME`
6. **Deploy**: Click **Create Web Service**. Render builds the Docker image and publishes a live URL (`https://<service-name>.onrender.com`).

---

### Option 2: Deploy on AWS EC2 (Alternative)

1. Launch an **Ubuntu 24.04 LTS (t2.micro / t2.small)** instance on AWS EC2.
2. Ensure Security Group allows inbound traffic on port `80` and `5000`.
3. SSH into the EC2 instance and run the automated deployment script:
   ```bash
   chmod +x deploy_ec2.sh
   ./deploy_ec2.sh
   ```
4. Paste your environment credentials when prompted. The script automatically installs Docker, builds the project image, and launches the container in detached mode.

---

## 📜 License

This project is licensed under the Apache 2.0 License.
