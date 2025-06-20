# Diabetes Analysis Application with Cloud Integration

This project implements a diabetes analysis dashboard leveraging **Amazon's S3 cloud storage** and **Dash** for interactive visualisation. The application provides local server hosting through Dash, with seamless compatibility for deployment via **Docker containers**.

## Key Features

### 1. Cloud Storage

Data is securely stored using **Amazon S3**, ensuring:

-   Scalability to accommodate datasets of various sizes.
-   High availability and reliability.
-   Ease of access for processing and analysis.

### 2. Interactive Dashboard

Built with **Dash**, the application offers:

-   Real-time interaction and data visualisation.
-   A diabetes risk prediction tool where users can input health metrics and receive personalised predictions.

### 3. Docker Containerisation

The entire system is containerised using **Docker**, ensuring:

-   Consistent deployment across environments.
-   Simplified scalability and maintainability.

---

## Project Structure

### 1. **Data Folder (`data/`)**

Contains files for dataset preprocessing and analysis:

-   `Diabetes_data_preprocessing.ipynb`: Jupyter Notebook for cleaning and preparing raw data.
-   `diabetes_prediction_dataset.csv`: The original dataset sourced from Kaggle.
-   `Diabetes_Preprocessed_data.csv`: Fully cleaned and preprocessed dataset ready for analysis.

### 2. **Dashboard Folder (`developDashBoard/`)**

Contains the implementation of the dashboard and supporting scripts:

-   `dashboard.py`: Main Python file for building the interactive dashboard using Dash.
-   `development.py`: Script for loading and integrating data from Amazon S3.
-   `train_model.py`: Machine learning script for training the diabetes prediction model.
-   `diabetes_model.pkl`: Pre-trained machine learning model used for real-time predictions in the dashboard.

### 3. **Docker Integration**

Configuration files for containerised deployment:

-   `docker-compose.yml`: Defines services and orchestrates the Docker container.
-   `Dockerfile`: Contains the build instructions for the application container.

---

## How to Use

### **Local Execution**

1. Install the required Python libraries from `requirements.txt`:
    ```bash
    pip install -r requirements.txt
    ```
2. Navigate to the developDashBoard/ directory and run dashboard.py

ex) python dashboard.py

3. Access the dashboard locally at: http://127.0.0.1:8050.

### Docker Execution\*\*

1. Build and run the Docker container:
   ex) docker-compose up --build

2. Access the dashboard through your browser at:
   ex) http://localhost:8050.
