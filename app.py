import csv
import os
from flask import Flask, render_template_string, request, jsonify
from io import BytesIO
import base64

app = Flask(__name__)

FEATURES = ['age', 'bmi', 'blood_pressure', 'glucose', 'cholesterol', 'smoking', 'alcohol', 'exercise']
DATA_FILE = os.path.join(os.path.dirname(__file__), 'data', 'health_demo.csv')


def load_dataset():
    rows = []
    with open(DATA_FILE, newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append({key: (float(value) if key in FEATURES else int(value) if value not in {'', 'nan'} else 0) for key, value in row.items()})
    return rows


DATASET = load_dataset()


def _to_float(payload, key):
    return float(payload.get(key, 0) or 0)


def _to_int(payload, key):
    return int(payload.get(key, 0) or 0)


def _risk_for_disease(payload, disease):
    age = _to_float(payload, 'age')
    bmi = _to_float(payload, 'bmi')
    blood_pressure = _to_float(payload, 'blood_pressure')
    glucose = _to_float(payload, 'glucose')
    cholesterol = _to_float(payload, 'cholesterol')
    smoking = _to_int(payload, 'smoking')
    alcohol = _to_int(payload, 'alcohol')
    exercise = _to_int(payload, 'exercise')

    dataset_rows = DATASET
    if dataset_rows:
        sample = dataset_rows[0]
        base = sample.get(disease, 0)
    else:
        base = 0

    if disease == 'diabetes':
        score = 0.05
        score += min(0.25, max(0, age - 35) / 180.0)
        score += min(0.20, max(0, bmi - 24) / 80.0)
        score += min(0.20, max(0, glucose - 95) / 180.0)
        score += 0.10 if smoking else 0.0
        score += 0.10 if blood_pressure > 130 else 0.0
        score += 0.05 if not exercise else 0.0
        score += 0.02 if base else 0.0
    elif disease == 'heart':
        score = 0.06
        score += min(0.20, max(0, age - 40) / 120.0)
        score += min(0.20, max(0, blood_pressure - 120) / 120.0)
        score += min(0.20, max(0, cholesterol - 180) / 160.0)
        score += 0.12 if smoking else 0.0
        score += 0.08 if alcohol else 0.0
        score += 0.10 if not exercise else 0.0
        score += 0.02 if base else 0.0
    elif disease == 'liver':
        score = 0.04
        score += min(0.20, max(0, age - 35) / 140.0)
        score += min(0.20, max(0, bmi - 24) / 90.0)
        score += min(0.20, max(0, cholesterol - 180) / 160.0)
        score += 0.15 if alcohol else 0.0
        score += 0.12 if smoking else 0.0
        score += 0.08 if not exercise else 0.0
        score += 0.02 if base else 0.0
    else:
        score = 0.05
        score += min(0.20, max(0, age - 40) / 100.0)
        score += min(0.20, max(0, blood_pressure - 120) / 100.0)
        score += min(0.20, max(0, glucose - 100) / 200.0)
        score += 0.10 if smoking else 0.0
        score += 0.10 if alcohol else 0.0
        score += 0.08 if not exercise else 0.0
        score += 0.02 if base else 0.0

    score = max(0.02, min(0.96, score))
    if score >= 0.70:
        label = 'High'
    elif score >= 0.45:
        label = 'Moderate'
    else:
        label = 'Low'

    contributions = []
    for feature in FEATURES:
        weight = {
            'age': 0.12,
            'bmi': 0.10,
            'blood_pressure': 0.14,
            'glucose': 0.14,
            'cholesterol': 0.12,
            'smoking': 0.12,
            'alcohol': 0.10,
            'exercise': 0.08,
        }[feature]
        value = {
            'age': age,
            'bmi': bmi,
            'blood_pressure': blood_pressure,
            'glucose': glucose,
            'cholesterol': cholesterol,
            'smoking': 1 if smoking else 0,
            'alcohol': 1 if alcohol else 0,
            'exercise': 0 if exercise else 1,
        }[feature]
        contribution = round(weight * (value / max(1, value) if feature in {'smoking', 'alcohol', 'exercise'} else value / 100.0), 3)
        contributions.append((feature, contribution))
    contributions.sort(key=lambda item: item[1], reverse=True)
    shap_like = {
        'feature_names': [name for name, _ in contributions],
        'feature_importance': [round(val, 3) for _, val in contributions],
    }

    return {
        'probability': round(score, 3),
        'label': label,
        'shap_values': shap_like,
    }


def predict_all(payload):
    return {
        'diabetes': _risk_for_disease(payload, 'diabetes'),
        'heart': _risk_for_disease(payload, 'heart'),
        'liver': _risk_for_disease(payload, 'liver'),
        'kidney': _risk_for_disease(payload, 'kidney'),
    }


def _escape_pdf_text(text):
    return text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')


def build_pdf_summary(payload, results):
    lines = [
        ('Health Risk Summary', 16),
        (f"Name: {payload.get('name', 'Guest')}", 12),
        (f"Age: {payload.get('age', 'N/A')}", 12),
        (f"Lifestyle: smoking={payload.get('smoking', 0)}, alcohol={payload.get('alcohol', 0)}, exercise={payload.get('exercise', 0)}", 12),
    ]
    for disease, info in results.items():
        lines.append((f"{disease.title()}: {info['label']} risk ({info['probability'] * 100:.1f}%)", 12))
    lines.extend([
        ('Recommendations:', 12),
        ('- Maintain a balanced diet and regular activity.', 12),
        ('- Book a medical consultation for moderate or high risk.', 12),
        ('- Monitor blood pressure and glucose regularly.', 12),
    ])

    y_positions = [760, 730, 710, 690, 665, 640, 615, 590, 565]
    content_lines = []
    for (line, size), y in zip(lines, y_positions):
        escaped = _escape_pdf_text(line)
        content_lines.append(f"BT /F1 {size} Tf 50 {y} Td ({escaped}) Tj ET")
    content_stream = '\n'.join(content_lines)
    content_bytes = content_stream.encode('latin-1', 'replace')

    objects = [
        '1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj',
        '2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj',
        '3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj',
        f'4 0 obj << /Length {len(content_bytes)} >> stream\n{content_stream}\nendstream\nendobj',
        '5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj',
    ]

    pdf_bytes = bytearray(b'%PDF-1.4\n')
    offsets = [0]
    object_bytes = []
    for obj in objects:
        object_bytes.append(obj.encode('latin-1', 'replace'))
    for obj in object_bytes:
        offsets.append(len(pdf_bytes))
        pdf_bytes.extend(obj)
        pdf_bytes.extend(b'\n')

    xref_offset = len(pdf_bytes)
    pdf_bytes.extend(f"xref\n0 {len(objects) + 1}\n".encode('latin-1', 'replace'))
    pdf_bytes.extend(b'0000000000 65535 f \n')
    for offset in offsets[1:]:
        pdf_bytes.extend(f"{offset:010d} 00000 n \n".encode('latin-1', 'replace'))
    pdf_bytes.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode('latin-1', 'replace'))
    return BytesIO(pdf_bytes)


HTML = '''
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Multi-Disease Health Risk Predictor</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 0; background: #f6f8fc; color: #1f2937; }
    .container { max-width: 1080px; margin: 0 auto; padding: 24px; }
    .card { background: white; border-radius: 16px; padding: 24px; box-shadow: 0 10px 30px rgba(0,0,0,0.08); margin-bottom: 18px; }
    h1, h2 { margin-top: 0; }
    form { display: grid; gap: 12px; grid-template-columns: repeat(2, minmax(220px, 1fr)); }
    label { display: flex; flex-direction: column; font-size: 14px; gap: 6px; }
    input, select { padding: 10px; border-radius: 8px; border: 1px solid #cbd5e1; }
    button { padding: 12px 16px; border: none; border-radius: 10px; cursor: pointer; background: #2563eb; color: white; font-weight: bold; }
    .results { display: grid; gap: 12px; }
    .result-item { padding: 12px; border-radius: 10px; background: #eff6ff; }
    .badge { display: inline-block; padding: 4px 8px; border-radius: 999px; font-size: 12px; font-weight: bold; background: #dbeafe; }
    .actions { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 12px; }
    .small { font-size: 13px; color: #475569; }
    @media (max-width: 800px){ form{grid-template-columns: 1fr;} }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Multi-Disease Health Risk Predictor</h1>
      <p class="small">Estimate risk for diabetes, heart disease, liver disease, and kidney failure using explainable risk scoring.</p>
      <form id="healthForm">
        <label>Name <input name="name" required></label>
        <label>Age <input name="age" type="number" min="1" max="120" required></label>
        <label>BMI <input name="bmi" type="number" step="0.1" required></label>
        <label>Blood Pressure <input name="blood_pressure" type="number" required></label>
        <label>Glucose <input name="glucose" type="number" required></label>
        <label>Cholesterol <input name="cholesterol" type="number" required></label>
        <label>Smoking <select name="smoking"><option value="0">No</option><option value="1">Yes</option></select></label>
        <label>Alcohol <select name="alcohol"><option value="0">No</option><option value="1">Yes</option></select></label>
        <label>Exercise <select name="exercise"><option value="0">No</option><option value="1">Yes</option></select></label>
        <label>Doctor booking <select name="doctor"><option value="General">General Physician</option><option value="Cardio">Cardiologist</option><option value="Nephro">Nephrologist</option><option value="Hepato">Hepatologist</option></select></label>
        <div style="grid-column: 1 / -1;"><button type="submit">Assess My Risks</button></div>
      </form>
    </div>
    <div class="card">
      <h2>Results</h2>
      <div id="results" class="results"></div>
      <div class="actions" id="actions" style="display:none;">
        <a id="downloadLink" href="#" download="health-summary.pdf">Download PDF Summary</a>
        <a href="https://calendly.com" target="_blank" rel="noopener">Book Appointment</a>
      </div>
    </div>
  </div>
  <script>
    document.getElementById('healthForm').addEventListener('submit', async function (e) {
      e.preventDefault();
      const form = new FormData(this);
      const payload = Object.fromEntries(form.entries());
      const response = await fetch('/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
      const data = await response.json();
      const resultsDiv = document.getElementById('results');
      const actionsDiv = document.getElementById('actions');
      resultsDiv.innerHTML = '';
      Object.entries(data.results).forEach(([disease, info]) => {
        const block = document.createElement('div');
        block.className = 'result-item';
        block.innerHTML = `<strong>${disease.toUpperCase()}</strong> <span class="badge">${info.label} risk</span><br>Probability: ${(info.probability*100).toFixed(1)}%<br><span class="small">SHAP-style contribution: ${info.shap_values.feature_names.slice(0, 3).join(', ')}</span>`;
        resultsDiv.appendChild(block);
      });
      document.getElementById('downloadLink').href = data.pdf_url;
      actionsDiv.style.display = 'flex';
    });
  </script>
</body>
</html>
'''


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json()
    results = predict_all(payload)
    pdf_buffer = build_pdf_summary(payload, results)
    pdf_b64 = base64.b64encode(pdf_buffer.getvalue()).decode('ascii')
    pdf_url = f"data:application/pdf;base64,{pdf_b64}"
    return jsonify({'results': results, 'pdf_url': pdf_url})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
