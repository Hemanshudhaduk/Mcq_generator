import os
import json
import traceback
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import pdfplumber
import PyPDF2
import streamlit as st
import re
from datetime import datetime

st.set_page_config(
    page_title="AI MCQ Generator Pro",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()
KEY = os.getenv("GROQ_API_KEY")

# Initialize LLM with better error handling
@st.cache_resource
def initialize_llm():
    """Initialize the LLM with caching for better performance"""
    try:
        return ChatGroq(
            groq_api_key=KEY,
            model_name="llama-3.1-8b-instant",
            temperature=0.2,  # Even lower for more consistency
            max_tokens=4096
        )
    except Exception as e:
        st.error(f"Failed to initialize LLM: {str(e)}")
        return None

llm = initialize_llm()

# Simple, clear response template
RESPONSE_JSON = {
    "1": {
        "mcq": "What is 2 + 2?",
        "options": {
            "a": "3",
            "b": "4",
            "c": "5",
            "d": "6"
        },
        "correct": "b",
        "explanation": "Basic addition: 2 + 2 = 4"
    }
}

# Simplified, more explicit prompt
TEMPLATE = """
You are creating multiple choice questions. You MUST respond with ONLY valid JSON, nothing else.

**Text to analyze:**
{text}

**Task:**
Create EXACTLY {number} multiple choice questions about {subject} at {tone} difficulty level.

**CRITICAL INSTRUCTIONS:**
1. Return ONLY a JSON object, NO other text
2. NO markdown code blocks (no ```json or ```)
3. NO explanations outside the JSON
4. NO preamble or commentary
5. Start directly with {{ and end with }}

**Required JSON Structure:**
{{
  "1": {{
    "mcq": "Your question here?",
    "options": {{
      "a": "First option",
      "b": "Second option", 
      "c": "Third option",
      "d": "Fourth option"
    }},
    "correct": "a",
    "explanation": "Brief explanation"
  }},
  "2": {{
    "mcq": "Second question?",
    "options": {{
      "a": "Option A",
      "b": "Option B",
      "c": "Option C", 
      "d": "Option D"
    }},
    "correct": "c",
    "explanation": "Why C is correct"
  }}
}}

**Rules:**
- Number questions starting from "1"
- "correct" must be one of: a, b, c, or d (lowercase)
- Create exactly {number} questions
- Each question must have exactly 4 options
- Keep questions clear and based on the text

RESPOND WITH ONLY THE JSON OBJECT. NO OTHER TEXT.
"""

def extract_pdf_text_advanced(file):
    """Advanced PDF text extraction using pdfplumber with fallback"""
    text = ""
    method_used = ""
    
    # Method 1: PDFPlumber
    try:
        with pdfplumber.open(file) as pdf:
            if len(pdf.pages) == 0:
                raise ValueError("PDF file is empty")
            
            for page_num, page in enumerate(pdf.pages):
                try:
                    page_text = page.extract_text()
                    tables = page.extract_tables()
                    
                    if page_text and page_text.strip():
                        text += f"\n{'='*50}\nPage {page_num + 1}\n{'='*50}\n"
                        text += page_text
                        
                        if tables:
                            text += f"\n\n[Tables on page {page_num + 1}]\n"
                            for table_num, table in enumerate(tables, 1):
                                text += f"\nTable {table_num}:\n"
                                for row in table:
                                    text += " | ".join([str(cell) if cell else "" for cell in row]) + "\n"
                        text += "\n"
                
                except Exception as e:
                    st.warning(f"pdfplumber: Could not extract page {page_num + 1}: {str(e)}")
                    continue
            
            if text.strip():
                method_used = "PDFPlumber (Advanced)"
                st.success(f"✅ PDF extracted using {method_used}")
                return text.strip(), method_used
    
    except Exception as e:
        st.warning(f"PDFPlumber failed: {str(e)}. Trying fallback...")
    
    # Method 2: PyPDF2 fallback
    try:
        file.seek(0)
        reader = PyPDF2.PdfReader(file)
        
        if len(reader.pages) == 0:
            raise ValueError("PDF file is empty")
        
        for page_num, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}"
            except Exception as e:
                st.warning(f"PyPDF2: Could not extract page {page_num + 1}: {str(e)}")
                continue
        
        if text.strip():
            method_used = "PyPDF2 (Fallback)"
            st.info(f"ℹ️ PDF extracted using {method_used}")
            return text.strip(), method_used
    
    except Exception as e:
        raise ValueError(f"All PDF extraction methods failed: {str(e)}")
    
    if not text.strip():
        raise ValueError("No readable text found in PDF")
    
    return text.strip(), method_used

def clean_json_response(response_text, debug=False):
    """
    ENHANCED JSON cleaning with better debugging and multiple strategies
    """
    
    if debug:
        st.write("### 🔍 Raw LLM Response (first 500 chars):")
        st.code(response_text[:500])
    
    # Remove common problematic patterns
    cleaned = response_text.strip()
    
    # Strategy 1: Direct parsing
    try:
        result = json.loads(cleaned)
        if debug:
            st.success("✅ Strategy 1: Direct parsing worked!")
        return result
    except json.JSONDecodeError as e:
        if debug:
            st.warning(f"Strategy 1 failed: {str(e)}")
    
    # Strategy 2: Remove markdown code blocks
    cleaned = re.sub(r'```json\s*', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'```\s*', '', cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()
    
    try:
        result = json.loads(cleaned)
        if debug:
            st.success("✅ Strategy 2: Removed markdown blocks!")
        return result
    except json.JSONDecodeError as e:
        if debug:
            st.warning(f"Strategy 2 failed: {str(e)}")
    
    # Strategy 3: Extract everything between first { and last }
    first_brace = cleaned.find('{')
    last_brace = cleaned.rfind('}')
    
    if first_brace != -1 and last_brace != -1 and first_brace < last_brace:
        json_str = cleaned[first_brace:last_brace+1]
        try:
            result = json.loads(json_str)
            if debug:
                st.success("✅ Strategy 3: Extracted JSON from response!")
            return result
        except json.JSONDecodeError as e:
            if debug:
                st.warning(f"Strategy 3 failed: {str(e)}")
    
    # Strategy 4: Find JSON object pattern with regex
    json_pattern = r'\{(?:[^{}]|(?:\{(?:[^{}]|(?:\{[^{}]*\}))*\}))*\}'
    matches = re.finditer(json_pattern, cleaned, re.DOTALL)
    
    for match in matches:
        try:
            result = json.loads(match.group())
            if isinstance(result, dict) and len(result) > 0:
                if debug:
                    st.success("✅ Strategy 4: Regex extraction worked!")
                return result
        except json.JSONDecodeError:
            continue
    
    # Strategy 5: Try to fix common JSON errors
    # Replace single quotes with double quotes
    try:
        fixed = cleaned.replace("'", '"')
        result = json.loads(fixed)
        if debug:
            st.success("✅ Strategy 5: Fixed quotes!")
        return result
    except json.JSONDecodeError as e:
        if debug:
            st.warning(f"Strategy 5 failed: {str(e)}")
    
    # If all strategies fail, show detailed error
    if debug:
        st.error("❌ All parsing strategies failed!")
        st.write("### Full Response:")
        st.code(response_text)
    
    raise ValueError("Could not parse JSON from response. Enable debug mode to see details.")

def validate_mcq_json(mcq_data, expected_count):
    """Comprehensive validation of MCQ JSON structure"""
    
    if not isinstance(mcq_data, dict):
        raise ValueError("Invalid format: Response must be a JSON object")
    
    actual_count = len(mcq_data)
    if actual_count == 0:
        raise ValueError("No MCQs were generated")
    
    if actual_count != expected_count:
        st.warning(f"Expected {expected_count} MCQs but got {actual_count}. Using what was generated.")
    
    valid_mcqs = {}
    errors = []
    
    for key, mcq in mcq_data.items():
        try:
            if not isinstance(mcq, dict):
                errors.append(f"Question {key}: Invalid structure")
                continue
            
            # Check required fields
            required_keys = ['mcq', 'options', 'correct']
            missing_keys = [k for k in required_keys if k not in mcq]
            if missing_keys:
                errors.append(f"Question {key}: Missing {', '.join(missing_keys)}")
                continue
            
            # Validate question text
            if not mcq['mcq'] or not isinstance(mcq['mcq'], str):
                errors.append(f"Question {key}: Invalid question text")
                continue
            
            # Validate options
            if not isinstance(mcq['options'], dict):
                errors.append(f"Question {key}: Options must be a dictionary")
                continue
            
            if len(mcq['options']) < 2:
                errors.append(f"Question {key}: Must have at least 2 options")
                continue
            
            # Validate correct answer
            correct_answer = str(mcq['correct']).lower().strip()
            if correct_answer not in mcq['options']:
                errors.append(f"Question {key}: Correct answer '{correct_answer}' not in options")
                continue
            
            valid_mcqs[key] = mcq
            
        except Exception as e:
            errors.append(f"Question {key}: {str(e)}")
            continue
    
    if errors:
        st.warning("⚠️ Some questions had validation issues:\n" + "\n".join(errors))
    
    if not valid_mcqs:
        raise ValueError("No valid MCQs could be generated. Please try again.")
    
    return valid_mcqs

def generate_mcqs(text, number, subject, tone, debug_mode=False):
    """Generate MCQs with enhanced error handling and debugging"""
    
    if not llm:
        raise ValueError("LLM not initialized. Please check your API key.")
    
    # Limit text length
    text = text[:6000]  # Reduced for more reliable parsing
    
    # Create prompt
    prompt = PromptTemplate(
        input_variables=["text", "number", "subject", "tone"],
        template=TEMPLATE
    )
    
    # Create chain
    chain = LLMChain(llm=llm, prompt=prompt, verbose=debug_mode)
    
    # Generate with retries
    max_retries = 3
    last_error = None
    
    for attempt in range(max_retries):
        try:
            if attempt > 0:
                st.info(f"🔄 Retry attempt {attempt + 1} of {max_retries}...")
            
            # Generate response
            response = chain.run(
                text=text,
                number=number,
                subject=subject,
                tone=tone
            )
            
            # Parse with debug if enabled
            quiz_data = clean_json_response(response, debug=debug_mode)
            
            # Validate
            validated_data = validate_mcq_json(quiz_data, number)
            
            if validated_data:
                return validated_data
            
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                st.warning(f"⚠️ Attempt {attempt + 1} failed: {str(e)}")
                st.info("Retrying with adjusted parameters...")
                # Reduce text length further on retry
                text = text[:max(1000, len(text) - 1000)]
            else:
                raise e
    
    raise last_error or ValueError("Failed to generate MCQs after all retries")

def render_math_text(text):
    """Render mathematical notation"""
    text = text.replace('^2', '²').replace('^3', '³')
    text = text.replace('sqrt', '√')
    text = text.replace('<=', '≤').replace('>=', '≥')
    text = text.replace('!=', '≠').replace('~=', '≈')
    text = text.replace('pi', 'π').replace('theta', 'θ')
    return text

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(120deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .correct-answer {
        background-color: #d4edda;
        padding: 0.5rem;
        border-radius: 5px;
        color: #155724;
        font-weight: bold;
    }
    .explanation-box {
        background-color: #e7f3ff;
        border-left: 4px solid #2196F3;
        padding: 1rem;
        margin-top: 0.5rem;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Main UI
st.markdown('<p class="main-header">🧮 AI MCQ Generator Pro</p>', unsafe_allow_html=True)
st.markdown("**Advanced PDF extraction + Mathematical & Logical MCQ generation**")

# Sidebar settings
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    debug_mode = st.checkbox("🐛 Debug Mode", value=False, help="Show detailed error information")
    
    if debug_mode:
        st.warning("Debug mode enabled - you'll see raw LLM responses")
    
    st.markdown("---")
    st.markdown("## 📖 Quick Guide")
    st.info("""
    **Tips:**
    - Start with 3-5 questions
    - Use clear, educational content
    - Enable debug mode if errors occur
    - Try reducing question count if failing
    """)
    
    st.markdown("---")
    st.markdown("## 🔑 API Status")
    if KEY:
        st.success("✅ API Key found")
    else:
        st.error("❌ No API Key")
        st.code("Create .env file:\nGROQ_API_KEY=your_key")

# Input Section
col1, col2, col3 = st.columns(3)

with col1:
    subject = st.text_input(
        "📚 Subject",
        placeholder="e.g., Calculus, Logic",
        help="Enter the subject area"
    )

with col2:
    number = st.number_input(
        "🔢 Questions",
        min_value=1,
        max_value=20,
        value=3,  # Start small
        step=1,
        help="Start with 3-5 for testing"
    )

with col3:
    tone = st.selectbox(
        "📊 Difficulty",
        ["simple", "medium", "hard"],
        help="Select complexity level"
    )

# File Upload
st.markdown("### 📄 Upload Your Document")
file = st.file_uploader(
    "Choose a PDF or Text file",
    type=["pdf", "txt"],
    help="Upload educational content"
)

if file is not None:
    st.success(f"✅ **{file.name}** uploaded ({file.size / 1024:.1f} KB)")

# Generate Button
st.markdown("---")
generate_button = st.button("🚀 Generate MCQs", type="primary", use_container_width=True)

if generate_button:
    if not KEY:
        st.error("❌ GROQ_API_KEY not found. Please set it in your .env file.")
        st.info("💡 Get your free API key from: https://console.groq.com")
    elif not all([subject, number, file]):
        st.error("❌ Please fill in all fields and upload a file.")
    else:
        try:
            # Extract text
            with st.spinner("📖 Extracting text..."):
                if file.type == "application/pdf":
                    TEXT, extraction_method = extract_pdf_text_advanced(file)
                    st.caption(f"Method: {extraction_method}")
                else:
                    TEXT = file.read().decode("utf-8")
                    extraction_method = "Direct Text"
                    st.success("✅ Text loaded!")
            
            # Validate
            text_length = len(TEXT.strip())
            if text_length < 50:
                st.error("❌ Text too short (minimum 50 characters)")
                st.stop()
            elif text_length < 200:
                st.warning("⚠️ Text is short. Quality may vary.")
            
            # Preview
            with st.expander("👀 Preview"):
                st.text_area("Content", TEXT[:1000], height=200, disabled=True)
                st.caption(f"Total: {text_length:,} characters")
            
            # Generate
            with st.spinner(f"🤖 Generating {number} MCQs... (30-60 seconds)"):
                quiz_data = generate_mcqs(TEXT, number, subject, tone, debug_mode)
            
            # Success
            st.balloons()
            st.success(f"✅ Generated **{len(quiz_data)}** MCQs!")
            
            # Display
            st.markdown("---")
            st.markdown("## 📝 Your Questions")
            
            tab1, tab2 = st.tabs(["📋 Questions", "💾 Export"])
            
            with tab1:
                for idx, (key, mcq_data) in enumerate(quiz_data.items(), 1):
                    st.markdown(f"### Question {idx}")
                    st.markdown(f"**{render_math_text(mcq_data['mcq'])}**")
                    st.markdown("")
                    
                    for opt_key, option in mcq_data['options'].items():
                        is_correct = opt_key.lower() == mcq_data['correct'].lower()
                        emoji = "✅" if is_correct else "⭕"
                        st.markdown(f"{emoji} **{opt_key.upper()}.** {render_math_text(option)}")
                    
                    st.markdown(
                        f'<div class="correct-answer">✓ Answer: {mcq_data["correct"].upper()}</div>',
                        unsafe_allow_html=True
                    )
                    
                    if 'explanation' in mcq_data:
                        st.markdown(
                            f'<div class="explanation-box"><strong>💡 Explanation:</strong><br>{render_math_text(mcq_data["explanation"])}</div>',
                            unsafe_allow_html=True
                        )
                    
                    st.markdown("---")
            
            with tab2:
                col1, col2 = st.columns(2)
                
                with col1:
                    json_data = json.dumps(quiz_data, indent=2)
                    st.download_button(
                        "📥 Download JSON",
                        json_data,
                        f"mcqs_{subject}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        "application/json",
                        use_container_width=True
                    )
                
                with col2:
                    text_export = f"MCQ Quiz - {subject} ({tone})\n{'='*60}\n\n"
                    for idx, (key, mcq_data) in enumerate(quiz_data.items(), 1):
                        text_export += f"Q{idx}: {mcq_data['mcq']}\n"
                        for opt_key, option in mcq_data['options'].items():
                            marker = "[✓]" if opt_key == mcq_data['correct'] else "[ ]"
                            text_export += f"  {marker} {opt_key.upper()}. {option}\n"
                        text_export += f"\nAnswer: {mcq_data['correct'].upper()}\n"
                        if 'explanation' in mcq_data:
                            text_export += f"Explanation: {mcq_data['explanation']}\n"
                        text_export += "\n" + "-"*60 + "\n\n"
                    
                    st.download_button(
                        "📥 Download Text",
                        text_export,
                        f"mcqs_{subject}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        "text/plain",
                        use_container_width=True
                    )
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            
            if debug_mode:
                with st.expander("🔍 Full Error Details"):
                    st.code(traceback.format_exc())
            
            st.markdown("### 💡 Troubleshooting:")
            st.info("""
            **Try these solutions:**
            1. ✅ Reduce number of questions (try 3 instead of 10)
            2. ✅ Use shorter/simpler text
            3. ✅ Enable debug mode to see what's happening
            4. ✅ Check your internet connection
            5. ✅ Verify API key is valid
            6. ✅ Try a different file
            7. ✅ Wait 30 seconds and try again
            """)