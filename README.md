# 🏥 IoMT Intrusion Detection System using Machine Learning

A **Machine Learning-based Intrusion Detection System (IDS)** designed for **Internet of Medical Things (IoMT)** environments. The project detects suspicious network activity targeting connected medical devices and explores a **privacy-preserving federated learning approach** for healthcare cybersecurity.

The system provides two detection approaches:

* **Path A — Random Forest:** Supervised baseline intrusion classifier.
* **Path B — Federated Autoencoder:** Privacy-oriented anomaly detection with **SHAP-based explainability**.

The complete system is visualized through an interactive **Streamlit dashboard**.

---

## 🌐 Live Demo

🔗 **Deployed Application:**
https://iomt-ids.streamlit.app

Select a detection model, choose the number of traffic events, and start the simulation to observe intrusion detection in real time.

---

## 📌 Problem Statement

Modern healthcare environments increasingly rely on connected medical devices such as:

* ECG monitors
* Infusion pumps
* SpO2 sensors
* Blood pressure monitors
* Patient monitoring systems
* Insulin pumps
* Smart bed sensors

These IoMT devices communicate over networks and may become targets for attacks such as:

* DoS attacks
* DDoS attacks
* Port scanning
* Flooding attacks
* Other abnormal network activities

Traditional centralized intrusion detection approaches may require collecting data from multiple healthcare environments in a single location.

This creates challenges related to:

* Patient and organizational privacy
* Sensitive healthcare data
* Data-sharing restrictions
* Centralized security risks
* Scalability across multiple hospitals

This project explores machine-learning and federated-learning techniques for detecting suspicious IoMT network traffic while reducing the need to centralize raw training data.

---

## 🎯 Project Objectives

The main objectives of this project are to:

* Detect malicious IoMT network traffic using Machine Learning.
* Build a baseline supervised intrusion detection model.
* Explore decentralized/federated learning for healthcare environments.
* Detect previously abnormal traffic using an Autoencoder.
* Provide explainable alerts using SHAP.
* Simulate network activity from multiple medical devices.
* Visualize detections through a real-time dashboard.
* Compare centralized and privacy-oriented detection approaches.

---

# 🏗️ System Architecture

```text
                 IoMT Network Dataset
                         │
                         ▼
                   Preprocessing
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
         PATH A                  PATH B
      Random Forest       Federated Autoencoder
              │                     │
              │              Simulated Hospitals
              │                     │
              │               Local Training
              │                     │
              │              Model Aggregation
              │                     │
              ▼                     ▼
     Binary Classification     Reconstruction Error
              │                     │
              │               Threshold Check
              │                     │
              └──────────┬──────────┘
                         ▼
                  Normal / Suspicious
                         │
                         ▼
                 SHAP Explanation
                   (Advanced Path)
                         │
                         ▼
                Streamlit Dashboard
```

---

# 🔍 Detection Approaches

## 🌲 Path A — Random Forest Baseline

Path A uses a **Random Forest classifier** as the supervised baseline.

The network traffic is treated primarily as a binary classification problem:

```text
Network Traffic
      ↓
Feature Processing
      ↓
Random Forest
      ↓
Normal / Attack
      ↓
Prediction Confidence
```

The trained model is stored as:

```text
models/baseline_rf.pkl
```

The feature order required during inference is stored in:

```text
models/feature_columns.txt
```

During simulation, each traffic sample is passed through the trained model and classified as:

* 🟢 **Normal**
* 🔴 **Suspicious**

The dashboard also displays the model's prediction confidence.

---

## 🧠 Path B — Federated Autoencoder

Path B implements the advanced anomaly-detection approach.

Instead of relying only on supervised attack classification, an **Autoencoder** learns patterns associated with network traffic and uses **reconstruction error** for anomaly detection.

```text
Network Traffic
      ↓
    Encoder
      ↓
Compressed Representation
      ↓
    Decoder
      ↓
Reconstructed Traffic
      ↓
Reconstruction Error
      ↓
Threshold Comparison
   ↙             ↘
Normal        Suspicious
```

If the reconstruction error exceeds the stored threshold, the traffic is flagged as suspicious.

---

# 🌐 Federated Learning

Healthcare data can be sensitive and difficult to share between organizations.

The project therefore explores a **Federated Learning-based architecture**.

Multiple hospital clients are simulated during model development.

```text
 Hospital 1 ──┐
 Hospital 2 ──┤
 Hospital 3 ──┼──► Model Aggregation ──► Global Model
 Hospital 4 ──┤
 Hospital 5 ──┘
```

Each simulated client performs local model training using its own data partition.

Instead of transferring all raw training data to a central location, model information is aggregated to produce a global model.

### Key idea

> **Bring model training to the data instead of bringing all raw data to the model.**

This approach is particularly relevant to healthcare environments where privacy and data-sharing restrictions are important considerations.

---

# 🔎 Explainable AI with SHAP

A security system should not only generate an alert — analysts should also have information that helps them understand the model's decision.

The advanced detection path therefore integrates **SHAP-based explainability**.

For suspicious traffic, the dashboard can provide explanations such as:

```text
ALERT — flagged mainly due to:

Telnet
IGMP
DHCP
fin_count
IPv
...
```

The associated values indicate how strongly particular features contributed to the model's anomaly decision.

> **Note:** SHAP identifies feature contributions to the model's decision. It does not prove that an individual feature caused the cyberattack.

---

# 📊 Streamlit Dashboard

The project includes an interactive Streamlit dashboard for demonstrating the IDS.

### Dashboard Features

* Detection model selection
* Path A / Path B switching
* Configurable number of traffic events
* Configurable event delay
* Live medical-device status
* Normal/suspicious visualization
* Detected attack-category chart
* Live alert feed
* Random Forest confidence
* Autoencoder reconstruction error
* SHAP-based alert explanation
* Ground-truth dataset labels

---

## 📟 Simulated Medical Device Fleet

For visualization, dataset traffic samples are assigned to simulated IoMT device identities such as:

```text
ECG Monitor - Room 101
Infusion Pump - Room 102
SpO2 Sensor - Room 103
Patient Vitals Hub - ICU-1
Insulin Pump - Room 104
EEG Monitor - Room 105
Smart Bed Sensor - Room 106
Blood Pressure Monitor - Room 107
```

These device names are used for **simulation and dashboard visualization**. The network traffic features originate from the IoMT dataset.

---

# 📂 Dataset

The project uses an **IoMT cybersecurity network traffic dataset obtained from Kaggle**.

The dataset contains network-related features and labels representing benign and malicious network activities.

Attack categories include examples such as:

* DoS
* DDoS
* Port scanning
* Network flooding attacks
* Other malicious IoMT traffic

For deployment, a smaller representative sample of the test dataset is used by the Streamlit application because the complete raw dataset is too large for standard GitHub file hosting.

The original dataset is used during local model development and experimentation.

---

# ⚙️ Project Workflow

```text
IoMT Dataset
     │
     ▼
Data Loading
     │
     ▼
Preprocessing
     │
     ├─────────────────────┐
     ▼                     ▼
Random Forest        Federated Autoencoder
     │                     │
Classification        Anomaly Detection
     │                     │
     │               SHAP Explanation
     │                     │
     └──────────┬──────────┘
                ▼
         Alert Generation
                │
                ▼
      Simulated Device Traffic
                │
                ▼
       Streamlit Dashboard
```

---

# 🛠️ Technology Stack

| Category                  | Technologies              |
| ------------------------- | ------------------------- |
| Programming               | Python                    |
| Data Processing           | Pandas, NumPy             |
| Machine Learning          | Scikit-learn              |
| Baseline Model            | Random Forest             |
| Deep Learning             | PyTorch                   |
| Advanced Model            | Autoencoder               |
| Privacy-Oriented Learning | Federated Learning        |
| Explainable AI            | SHAP                      |
| Model Storage             | Joblib                    |
| Dashboard                 | Streamlit                 |
| Version Control           | Git, GitHub               |
| Deployment                | Streamlit Community Cloud |

---

# 📁 Project Structure

```text
MIOT_Intrusion_Detection_System-using-ML/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── baseline_rf.pkl
│   ├── feature_columns.txt
│   ├── federated_autoencoder.pt
│   ├── federated_feature_names.txt
│   ├── federated_scaler.pkl
│   └── federated_threshold.txt
│
├── notebooks/
│
├── src/
│   ├── dashboard.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── train_advanced.py
│   ├── federated.py
│   ├── federated_trees.py
│   ├── simulate_traffic.py
│   ├── alert_engine.py
│   ├── alert_engine_advanced.py
│   └── explain.py
│
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

---

# 🚀 Running the Project Locally

### 1. Clone the repository

```bash
git clone <repository-url>
cd MIOT_Intrusion_Detection_System-using-ML
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the Streamlit dashboard

```bash
streamlit run src/dashboard.py
```

The application will normally open at:

```text
http://localhost:8501
```

---

# 🧪 Using the Dashboard

### Path A

Select:

```text
Path A: Baseline (Random Forest)
```

Choose the number of events and simulation delay, then click:

```text
▶ Start Simulation
```

The dashboard displays:

* Device status
* Suspicious/normal detections
* Prediction confidence
* Ground-truth labels
* Attack-category visualization

### Path B

Select:

```text
Path B: Federated Autoencoder
```

The dashboard additionally displays:

* Reconstruction error
* Anomaly decision
* SHAP explanation
* Ground-truth attack label

---

# ⚠️ Important Interpretation

The `true_label` displayed by the dashboard is the **ground-truth label from the dataset**.

For example:

```text
Status:       Suspicious
True Label:   DDoS SYN
```

does not mean that the binary Random Forest necessarily predicted the specific attack type `DDoS SYN`.

The IDS detection and the dataset's ground-truth attack category are displayed together to help evaluate and demonstrate the system.

Similarly, the Federated Autoencoder primarily performs **anomaly detection**, rather than directly predicting every specific attack category.

---

# ☁️ Deployment

The application is deployed using **Streamlit Community Cloud**.

Deployment workflow:

```text
Local Development
       ↓
     Git
       ↓
    GitHub
       ↓
Streamlit Community Cloud
       ↓
 Public IoMT IDS Dashboard
```

Future updates can be pushed to the same GitHub repository and reflected in the existing Streamlit deployment.

---

# 🔮 Future Scope

The project can be extended with:

* Real-time packet capture instead of dataset replay
* Integration with actual IoMT test environments
* Additional ML and deep-learning models
* XGBoost and LightGBM detection paths
* Advanced federated aggregation algorithms
* Cross-dataset evaluation
* Real-time SIEM integration
* Automated incident response
* Network-level attack blocking
* Improved model-drift detection
* Role-based SOC dashboard
* Alert storage and historical analysis
* Integration with hospital SOC environments

---

# 🔐 Security Significance

IoMT security is especially important because attacks against healthcare infrastructure can affect not only information systems but also services that support patient care.

This project demonstrates how **Machine Learning, Federated Learning, Explainable AI and interactive security monitoring** can be combined to explore more intelligent intrusion-detection approaches for healthcare IoT environments.

---

## ⭐ Project Summary

> **An IoMT intrusion detection system that compares a supervised Random Forest baseline with a privacy-oriented Federated Autoencoder anomaly detector, incorporates SHAP-based explainability, and visualizes security alerts through a deployed Streamlit dashboard.**

---

## 🌐 Live Application

**IoMT IDS Dashboard:**
https://iomt-ids.streamlit.app

---

## 📌 Disclaimer

This project is developed for **academic, research and cybersecurity educational purposes**. The medical-device identities displayed in the dashboard are simulated, and the system should not be treated as a production-ready healthcare security solution.
