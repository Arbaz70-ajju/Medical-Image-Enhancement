import os
import sys
# Add parent dir to path
sys.path.append(os.getcwd())

from utils.report_generator import generate_report

# Dummy data
metrics = {'ssim': 0.9, 'psnr': 30.0}
report_text = {'en': 'Test report', 'hi': 'परीक्षण रिपोर्ट'}
# Use existing images if they exist
orig = "static/uploads/test.png" # Assuming some image exists or just use a dummy
# Create a blank image for testing
from PIL import Image
dummy = Image.new('RGB', (256, 256), color='red')
dummy.save("static/uploads/dummy.png")
dummy.save("static/outputs/dummy_enh.png")

try:
    pdf_bytes = generate_report("static/uploads/dummy.png", "static/outputs/dummy_enh.png", metrics, report_text)
    with open("test_report.pdf", "wb") as f:
        f.write(pdf_bytes)
    print("PDF generated successfully as test_report.pdf")
except Exception as e:
    print(f"Error: {e}")
