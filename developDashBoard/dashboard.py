import time
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import pandas as pd
import plotly.express as px
from hdfs import InsecureClient

import joblib


print("Waiting for Hadoop services to start...")
time.sleep(5)  


# Load pre-trained model
model = joblib.load("diabetes_model.pkl")

client = InsecureClient('http://namenode:9870', user='root')

# CSV file from HDFS
with client.read('/project/diabetes_data/Diabetes_Preprocessed_data.csv') as reader:
    data = pd.read_csv(reader)

# Add labels for gender and smoking history
data["gender_label"] = data["gender"].map({"Male": "Male", "Female": "Female"})
data["smoking_label"] = data["smoking_history"].map({
    "current": "Smoker", 
    "ever": "Smoker", 
    "former": "Smoker", 
    "never": "Non-Smoker", 
    "not current": "Non-Smoker", 
    "Unknown": "Unknown"
})

# Initialize Dash app
app = dash.Dash(__name__)
app.title = "Diabetes Analysis Dashboard"

# Set up the layout
app.layout = html.Div([

    # Center-aligned titles
    html.H1("Diabetes Analysis Dashboard", style={"textAlign": "center"}),  # Center align
    
        # Filters for visualizations
    html.Label("Filter by Gender:"),
    dcc.Dropdown(
        id='gender-filter',
        options=[
            {"label": "All", "value": "all"},
            {"label": "Male", "value": "Male"},
            {"label": "Female", "value": "Female"}
        ],
        value="all",
        clearable=False
    ),

    html.Label("Filter by Smoking History:"),
    dcc.Dropdown(
        id='smoking-filter',
        options=[
            {"label": "All", "value": "all"},
            {"label": "Smoker", "value": "Smoker"},
            {"label": "Non-Smoker", "value": "Non-Smoker"},
            {"label": "Unknown", "value": "Unknown"}
        ],
        value="all",
        clearable=False
    ),
    
    html.H2("Check Your Health : Diabetes!", style={"textAlign": "center"}),  # Center align

    # Inputs for Machine Learning Prediction
    html.Div([
        html.H2("Prediction Input:", style={"textAlign": "center"}),  # Center align section title
        
        # Input fields centered in the container
        html.Div([
            html.Div([
                html.Label("Age:", style={"display": "block"}),
                dcc.Input(id='input-age', type='number', placeholder="Enter age", value=30, style={"width": "100%"})
            ], style={"margin-bottom": "10px"}),

            html.Div([
                html.Label("BMI:", style={"display": "block"}),
                dcc.Input(id='input-bmi', type='number', placeholder="Enter BMI", value=25, style={"width": "100%"})
            ], style={"margin-bottom": "10px"}),

            html.Div([
                html.Label("Blood Glucose Level:", style={"display": "block"}),
                dcc.Input(id='input-blood-glucose', type='number', placeholder="Enter blood glucose level", value=100, style={"width": "100%"})
            ], style={"margin-bottom": "10px"}),

            html.Div([
                html.Label("Smoking History:", style={"display": "block"}),
                dcc.Dropdown(
                    id="smoking-input",
                    options=[
                        {"label": "Never", "value": 0},
                        {"label": "Former", "value": 1},
                        {"label": "Current", "value": 2},
                        {"label": "Not Current", "value": 3},
                        {"label": "Ever", "value": 4},
                        {"label": "Unknown", "value": 5}
                    ],
                    value=0,  # Default value
                    clearable=False,
                    style={"width": "100%"}  # Set width to 30%
                )
            ], style={"margin-bottom": "20px"}),

            html.Button("Predict", id="predict-button", n_clicks=0, style={"margin-top": "10px"}),
            html.Div(id="prediction-result", style={"margin-top": "20px", "font-weight": "bold", "textAlign": "center"})
        ], style={"margin": "0 auto", "width": "50%", "textAlign": "left"})  # Center-align the container
    ], style={"margin-bottom": "40px"}),



    dcc.RangeSlider(
        id='age-slider',
        min=data["age"].min(),
        max=data["age"].max(),
        step=1,
        value=[data["age"].min(), data["age"].max()],
        marks={i: str(i) for i in range(int(data["age"].min()), int(data["age"].max()) + 1, 10)}
    ),

    # Graphs
    dcc.Graph(id='gender-distribution-donut'),
    dcc.Graph(id='bmi-age-graph'),
    dcc.Graph(id='age-distribution-boxplot'),
    dcc.Graph(id='correlation-heatmap'),
    dcc.Graph(id='bmi-histogram'),
    dcc.Graph(id='hba1c-blood-glucose-graph'),
])

# Callback for prediction
@app.callback(
    Output("prediction-result", "children"),
    [
        Input("predict-button", "n_clicks"),
        Input("input-age", "value"),
        Input("input-bmi", "value"),
        Input("input-blood-glucose", "value"),
        Input("smoking-input", "value")
    ]
)
def make_prediction(n_clicks, age, bmi, blood_glucose, smoking):
    if n_clicks > 0:
        input_data = pd.DataFrame([[age, bmi, blood_glucose, smoking]], 
                                  columns=["age", "bmi", "blood_glucose_level", "smoking_numeric"])
        prediction = model.predict(input_data)[0]
        prediction_prob = model.predict_proba(input_data)[0]

        if prediction == 1:
            return f"Prediction: Diabetes Risk Detected (Probability: {prediction_prob[1]:.2f})"
        else:
            return f"Prediction: Low Risk of Diabetes (Probability: {prediction_prob[0]:.2f})"
    return "Enter the details and click Predict."

# Callback for filtering and updating graphs
@app.callback(
    [
        Output('gender-distribution-donut', 'figure'),
        Output('bmi-age-graph', 'figure'),
        Output('age-distribution-boxplot', 'figure'),
        Output('correlation-heatmap', 'figure'),
        Output('bmi-histogram', 'figure'),
        Output('hba1c-blood-glucose-graph', 'figure')
    ],
    [Input('gender-filter', 'value'),
     Input('smoking-filter', 'value'),
     Input('age-slider', 'value')]
)
def update_dashboard(gender_filter, smoking_filter, age_range):
    # Filter the data
    filtered_data = data
    if gender_filter != "all":
        filtered_data = filtered_data[filtered_data["gender_label"] == gender_filter]
    if smoking_filter != "all":
        filtered_data = filtered_data[filtered_data["smoking_label"] == smoking_filter]
    filtered_data = filtered_data[
        (filtered_data["age"] >= age_range[0]) & (filtered_data["age"] <= age_range[1])
    ]

    # Gender distribution donut chart
    gender_fig = px.pie(
        filtered_data,
        names="gender_label",
        title="Gender Distribution",
        hole=0.5
    )

    # BMI vs Age graph
    scatter_fig = px.scatter(
        filtered_data,
        x="age",
        y="bmi",
        color="gender_label",
        title="BMI vs Age by Gender",
        labels={"bmi": "BMI", "age": "Age"}
    )

    # Age distribution by gender box plot
    boxplot_fig = px.box(
        filtered_data,
        x="gender_label",
        y="age",
        title="Age Distribution by Gender",
        labels={"gender_label": "Gender", "age": "Age"}
    )

    # Correlation heatmap
    heatmap_fig = px.density_heatmap(
        filtered_data,
        x="age",
        y="blood_glucose_level",
        title="Correlation: Age vs Blood Glucose Level",
        labels={"age": "Age", "blood_glucose_level": "Blood Glucose Level"}
    )

    # BMI Distribution histogram
    histogram_fig = px.histogram(
        filtered_data,
        x="bmi",
        color="gender_label",
        title="BMI Distribution by Gender",
        labels={"bmi": "BMI"}
    )

    # HbA1c vs Blood Glucose graph
    hba1c_fig = px.scatter(
        filtered_data,
        x="hba1c_level",
        y="blood_glucose_level",
        color="gender_label",
        title="HbA1c vs Blood Glucose by Gender",
        labels={"hba1c_level": "HbA1c Level", "blood_glucose_level": "Blood Glucose Level"}
    )

    return gender_fig, scatter_fig, boxplot_fig, heatmap_fig, histogram_fig, hba1c_fig

# Run the app
if __name__ == "__main__":
    app.run_server(debug=True, host='0.0.0.0', port=8050)
