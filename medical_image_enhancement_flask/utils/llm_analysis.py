import os
import google.generativeai as genai
from PIL import Image
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if api_key:
    genai.configure(api_key=api_key)

import json
import re

def get_llm_report(orig_path, enh_path):
    """
    Sends the original and enhanced image to Gemini 1.5 Flash for a clinical-style comparison.
    Returns a dictionary with 'en' and 'hi' keys.
    """
    if not api_key:
        return {"en": "API Key not found.", "hi": "API कुंजी नहीं मिली।"}

    try:
        # Fixed model name to gemini-3-flash-preview based on verified list
        model = genai.GenerativeModel(model_name="gemini-3-flash-preview")
        
        img1 = Image.open(orig_path)
        img2 = Image.open(enh_path)
        
        prompt = (
            "You are a medical imaging specialist. Compare these two versions of the same medical scan. "
            "Image 1 is the 'Original', and Image 2 is the 'Enhanced'. "
            "Analyze contrast, noise, and anatomical structure visibility. "
            "Return your findings as a JSON object with two keys: "
            "'en': A professional summary in English (max 80 words) "
            "'hi': A professional and accurate translation in Hindi. "
            "Do not include any markdown formatting outside the JSON."
        )
        
        # Adding safety settings to avoid blocking medical anatomical scans
        safety = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        
        response = model.generate_content([prompt, img1, img2], safety_settings=safety)
        text = response.text.strip()
        
        # Robust JSON extraction
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            return data
            
        return {"en": text, "hi": "Translation unavailable."}
        
    except Exception as e:
        print(f"Error generating LLM report: {e}")
        return {"en": f"Analysis unavailable: {str(e)}", "hi": f"विश्लेषण उपलब्ध नहीं है: {str(e)}"}

def get_chat_response(question, orig_path, enh_path):
    """
    Analyzes specific user questions about the scans using the multimodal model.
    """
    if not api_key:
        return "API Key not found."

    try:
        model = genai.GenerativeModel(model_name="gemini-3-flash-preview")
        
        img1 = Image.open(orig_path)
        img2 = Image.open(enh_path)
        
        prompt = (
            f"You are a Medical AI Assistant. A user is asking this question about these scans: '{question}'. "
            "Image 1 is 'Original', Image 2 is 'Enhanced'. "
            "Provide a clear, professional, and concise answer based only on what you see in the images. "
            "If the question is in Hindi, respond in Hindi. If in English, respond in English. "
            "Always maintain a clinical and helpful tone."
        )
        
        safety = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        
        response = model.generate_content([prompt, img1, img2], safety_settings=safety)
        return response.text.strip()
        
    except Exception as e:
        print(f"Error in AI Chat: {e}")
        return f"I'm sorry, I'm having trouble analyzing the images right now. Error: {str(e)}"
