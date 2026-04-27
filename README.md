# AI-Powered Medical Image Enhancement & Clinical Analytics

A professional Flask-based web application for enhancing medical scans (X-rays, CTs, MRIs) using advanced deep learning (Hybrid U-Net Transformer) and generating AI-powered clinical insights.

## 🌟 Key Features

- **Hybrid Image Enhancement**: Utilizes a state-of-the-art Hybrid U-Net Transformer model for superior noise reduction and detail recovery.
- **Side-by-Side Comparison**: Intuitive UI for comparing original and enhanced medical images.
- **Clinical Quality Metrics**: Automatic calculation of PSNR (Peak Signal-to-Noise Ratio) and SSIM (Structural Similarity Index Measure).
- **AI-Powered Diagnostics**: Integrated LLM analysis providing clinical context and initial observations.
- **Bilingual Support**: AI reports supporting multiple languages (English/Hindi).
- **Clinical PDF Reports**: Generate and download professional medical reports with embedded images and analysis.
- **Interactive Medical Assistant**: Real-time AI chat for querying specific details about the scan.

## 🧠 Model & Methodology

- **Pre-training**: The base model was rigorously trained on a large dataset of **CT scan images** to learn complex anatomical structures and noise patterns.
- **Transfer Learning**: The model was further fine-tuned via **transfer learning on X-ray images**, enabling it to generalize across different medical imaging modalities.
- **Optimal Usage**: While the model is versatile, it yields the **best enhancement results when used with noisy CT scan images**, specifically designed to handle low-dose or high-noise clinical acquisition environments.

## 🛠️ Tech Stack

- **Backend**: Flask (Python)
- **Deep Learning**: PyTorch
- **Vision Models**: Hybrid U-Net Transformer
- **Reporting**: ReportLab
- **Frontend**: HTML5, Vanilla CSS3 (Modern UI)

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch (with CUDA for GPU acceleration, though CPU is supported)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Arbaz70-ajju/Medical-Image-Enhancement.git
   cd Medical-Image-Enhancement
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r medical_image_enhancement_flask/requirements.txt
   ```

4. **Configure Environment Variables**:
   Create a `.env` file in the root directory.

5. **Run the application**:
   ```bash
   python medical_image_enhancement_flask/app.py
   ```

## 🏗️ Project Structure

```text
Medical-Image-Enhancement/
├── medical_image_enhancement_flask/
│   ├── app.py                # Main Flask application
│   ├── model/                # Deep learning model definitions & weights
│   ├── static/               # CSS, JS, and image uploads/outputs
│   ├── templates/            # HTML templates
│   └── utils/                # Helper functions (metrics, report gen, LLM)
├── .env                      # Environment configurations (ignored by git)
├── .gitignore                # Git exclusion rules
└── requirements.txt          # Python dependencies
```

## 📜 License

This project is for educational and clinical research purposes.

---
*Disclaimer: This tool is intended to assist medical professionals and should not be used as the sole basis for clinical diagnosis.*
