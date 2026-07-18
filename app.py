from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np
import os
import sklearn  # Ensures environment initialization context

app = Flask(__name__)

# Base-safe loading hook targeting 'naive_model.pkl'
def load_model():
    base_path = os.path.dirname(__file__)
    file_path = os.path.join(base_path, "naive_model.pkl")
    with open(file_path, "rb") as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except Exception as e:
    model = None
    print(f"Error loading model binary: {e}")

# Embedded Dashboard Canvas UI HTML & CSS
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Predictive Analytics Workspace</title>
    <style>
        :root {
            --bg-canvas: #F8FAFC;
            --surface: #FFFFFF;
            --primary: #1E293B;
            --accent: #10B981;
            --accent-hover: #059669;
            --border: #E2E8F0;
            --text-main: #334155;
            --text-muted: #64748B;
        }

        body {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background-color: var(--bg-canvas);
            color: var(--text-main);
            margin: 0;
            padding: 40px 20px;
            display: flex;
            justify-content: center;
        }

        .dashboard-container {
            width: 100%;
            max-width: 900px;
        }

        /* Executive Header */
        .dashboard-header {
            background-color: var(--primary);
            color: #FFFFFF;
            padding: 24px 32px;
            border-radius: 8px 8px 0 0;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }

        .dashboard-title {
            font-size: 22px;
            font-weight: 600;
            margin: 0;
            letter-spacing: -0.5px;
        }

        .dashboard-subtitle {
            font-size: 13px;
            color: #94A3B8;
            margin-top: 6px;
        }

        /* Workspace Grid Matrix */
        .workspace-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 24px;
            margin-top: 24px;
        }

        @media (min-width: 768px) {
            .workspace-grid {
                grid-template-columns: 7fr 5fr;
            }
        }

        .panel-card {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }

        .panel-title {
            font-size: 14px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--text-main);
            margin-top: 0;
            margin-bottom: 20px;
            padding-bottom: 8px;
            border-bottom: 2px solid var(--bg-canvas);
        }

        /* Styled Input Component Fields */
        .form-group {
            margin-bottom: 18px;
        }

        .form-group label {
            display: block;
            font-size: 13px;
            font-weight: 600;
            color: var(--text-muted);
            margin-bottom: 6px;
        }

        .form-control {
            width: 100%;
            padding: 10px 14px;
            font-size: 14px;
            border: 1px solid var(--border);
            border-radius: 6px;
            box-sizing: border-box;
            background-color: #FAFAFA;
            color: var(--text-main);
            transition: all 0.15s ease;
        }

        .form-control:focus {
            outline: none;
            border-color: var(--accent);
            background-color: #FFFFFF;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.1);
        }

        /* Execution Button */
        .btn-compute {
            width: 100%;
            background-color: var(--accent);
            color: #FFFFFF;
            border: none;
            padding: 12px;
            font-size: 14px;
            font-weight: 600;
            border-radius: 6px;
            cursor: pointer;
            transition: background-color 0.15s ease;
            box-shadow: 0 2px 4px rgba(16, 185, 129, 0.1);
        }

        .btn-compute:hover {
            background-color: var(--accent-hover);
        }

        /* KPI Block Result Windows */
        .kpi-block {
            background-color: #F0FDF4;
            border-left: 4px solid var(--accent);
            padding: 16px;
            border-radius: 0 6px 6px 0;
            margin-top: 20px;
            text-align: center;
        }

        .kpi-label {
            font-size: 11px;
            font-weight: 600;
            color: #166534;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .kpi-value {
            font-size: 28px;
            font-weight: 700;
            color: #14532d;
            margin-top: 4px;
        }

        .placeholder-text {
            font-size: 13px;
            color: var(--text-muted);
            text-align: center;
            padding: 20px 0;
        }
    </style>
</head>
<body>

<div class="dashboard-container">
    <div class="dashboard-header">
        <h1 class="dashboard-title">📊 Executive Predictive Analytics Dashboard</h1>
        <div class="dashboard-subtitle">Gaussian Naive Bayes Engine • Interactive Production Environment</div>
    </div>

    <div class="workspace-grid">
        <!-- Parameters Input Panel -->
        <div class="panel-card">
            <h2 class="panel-title">Dimensional Features Matrix</h2>
            <form method="POST" action="/">
                <div class="form-group">
                    <label for="gender">Gender Profile</label>
                    <select name="gender" id="gender" class="form-control">
                        <option value="1" {% if inputs and inputs['gender'] == 1 %}selected{% endif %}>Male</option>
                        <option value="0" {% if inputs and inputs['gender'] == 0 %}selected{% endif %}>Female</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="age">Target Age Metric (Years)</label>
                    <input type="number" name="age" id="age" class="form-control" min="18" max="100" value="{{ inputs['age'] if inputs else 35 }}" required>
                </div>
                <div class="form-group">
                    <label for="salary">Estimated Salary Specification (₹)</label>
                    <input type="number" name="salary" id="salary" class="form-control" min="10000" max="500000" step="5000" value="{{ inputs['salary'] if inputs else 75000 }}" required>
                </div>
                <button type="submit" class="btn-compute">Execute Summary Prediction</button>
            </form>
        </div>

        <!-- Summary Report Panel -->
        <div class="panel-card">
            <h2 class="panel-title">Analytical Output</h2>
            {% if prediction is not none %}
                <div class="kpi-block">
                    <div class="kpi-label">Classification Output Outcome</div>
                    <div class="kpi-value">Class {{ prediction }}</div>
                </div>
                <div style="margin-top: 24px;">
                    <table style="width:100%; border-collapse: collapse; font-size: 13px;">
                        <tr style="border-bottom: 1px solid var(--border); color: var(--text-muted);">
                            <td style="padding: 8px 0;">Model Engine</td>
                            <td style="padding: 8px 0; text-align: right; font-weight: 600;">Gaussian Naive Bayes</td>
                        </tr>
                        <tr style="border-bottom: 1px solid var(--border); color: var(--text-muted);">
                            <td style="padding: 8px 0;">Active Dimensions</td>
                            <td style="padding: 8px 0; text-align: right; font-weight: 600;">3 Operational Features</td>
                        </tr>
                    </table>
                </div>
            {% else %}
                <p class="placeholder-text">Input quantitative metrics and evaluate the prediction engine pipeline canvas execution triggers.</p>
            {% endif %}
        </div>
    </div>
</div>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    inputs = None
    
    if request.method == "POST":
        try:
            gender = int(request.form.get("gender"))
            age = float(request.form.get("age"))
            salary = float(request.form.get("salary"))
            
            inputs = {"gender": gender, "age": age, "salary": salary}
            
            if model:
                # Direct classification array evaluation tracking exact array mapping logic:
                # [Gender, Age, EstimatedSalary]
                feature_matrix = np.array([[gender, age, salary]])
                prediction = int(model.predict(feature_matrix)[0])
        except Exception as e:
            print(f"Pipeline parsing evaluation fault runtime state: {e}")
            
    return render_template_string(HTML_TEMPLATE, prediction=prediction, inputs=inputs)

# Standard API Endpoint Route mapping configurations
@app.route("/predict", methods=["POST"])
def predict_api():
    if not model:
        return jsonify({"error": "Model missing binary link"}), 500
    try:
        data = request.json
        # JSON feature parsing mapping
        gender = int(data["Gender"])
        age = float(data["Age"])
        salary = float(data["EstimatedSalary"])
        
        features = np.array([[gender, age, salary]])
        prediction = int(model.predict(features)[0])
        return jsonify({"prediction": prediction})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
