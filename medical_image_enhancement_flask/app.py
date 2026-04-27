import os
import torch
from flask import Flask, render_template, request, send_file, session, make_response, jsonify
import io
from datetime import datetime
from model.hybrid_model import GeneratorUNetTransformer
from utils.preprocess import preprocess_image
from utils.postprocess import save_output
from utils.metrics import calculate_metrics
from utils.llm_analysis import get_llm_report, get_chat_response
from utils.report_generator import generate_report

app = Flask(__name__)
# Global storage to avoid 4KB session cookie limit
latest_result = {}

UPLOAD_DIR = "static/uploads"
OUTPUT_DIR = "static/outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GeneratorUNetTransformer().to(device)
model.load_state_dict(torch.load("model/hybrid_best.pth", map_location=device))
model.eval()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        input_path = os.path.join(UPLOAD_DIR, file.filename)
        output_path = os.path.join(OUTPUT_DIR, file.filename)

        file.save(input_path)

        inp = preprocess_image(input_path).to(device)

        with torch.no_grad():
            out = model(inp)

        save_output(out, output_path)

        # Calculate quality metrics
        metrics = calculate_metrics(input_path, output_path)
        
        # Get AI-powered report
        report = get_llm_report(input_path, output_path)

        # Store in global for PDF generation
        latest_result['data'] = {
            'input_path': input_path,
            'output_path': output_path,
            'metrics': metrics,
            'report': report
        }

        return render_template("index.html",
                               input_image=input_path,
                               output_image=output_path,
                               metrics=metrics,
                               report=report)

    return render_template("index.html")

@app.route("/report")
def download_report():
    data = latest_result.get('data')
    if not data:
        return "No report data found. Please enhance an image first.", 404
    
    try:
        pdf_bytes = generate_report(
            data['input_path'],
            data['output_path'],
            data['metrics'],
            data['report']
        )
        
        response = make_response(pdf_bytes)
        response.headers['Content-Type'] = 'application/pdf'
        response.headers['Content-Disposition'] = 'attachment; filename=MedEnhance_Report.pdf'
        return response
        
    except Exception as e:
        return f"Error generating PDF: {str(e)}", 500

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    question = data.get("question")
    
    analysis_data = latest_result.get('data')
    if not analysis_data or not question:
        return jsonify({"response": "Please enhance an image first so I can analyze it for you."}), 400
        
    response_text = get_chat_response(
        question, 
        analysis_data['input_path'], 
        analysis_data['output_path']
    )
    
    return jsonify({"response": response_text})

if __name__ == "__main__":
    app.run(debug=True)
