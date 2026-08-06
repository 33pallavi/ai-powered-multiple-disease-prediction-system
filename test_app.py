import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import app as health_app


def test_predict_all_returns_all_diseases():
    payload = {
        'age': 45,
        'bmi': 28.3,
        'blood_pressure': 125,
        'glucose': 110,
        'cholesterol': 190,
        'smoking': 1,
        'alcohol': 0,
        'exercise': 0,
        'name': 'Test User',
    }
    results = health_app.predict_all(payload)
    assert set(results.keys()) == {'diabetes', 'heart', 'liver', 'kidney'}
    for info in results.values():
        assert 0 <= info['probability'] <= 1
        assert info['label'] in {'Low', 'Moderate', 'High'}


def test_pdf_summary_is_generated():
    payload = {'name': 'Test User', 'age': 45, 'smoking': 1, 'alcohol': 0, 'exercise': 0}
    results = health_app.predict_all(payload)
    pdf_buffer = health_app.build_pdf_summary(payload, results)
    assert pdf_buffer.getvalue().startswith(b'%PDF')


def test_dataset_is_loaded_from_data_folder():
    rows = health_app.load_dataset()
    assert len(rows) > 0
    assert 'age' in rows[0]
