"""Resume AI Builder

AI-powered resume analysis, job-fit checks, cover letters and mock interviews.
Runs fully on CPU with Mistral 7B (llama.cpp) and a LlamaIndex RAG pipeline.

Usage:
    python download_model.py   # once, about 4.4 GB
    python app.py              # opens at http://127.0.0.1:7860
"""

import os
import tempfile
import gradio as gr
import fitz  # PyMuPDF
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
import re
import warnings
from PIL import Image
import pytesseract
import io
import hashlib

# LlamaIndex imports
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.llama_cpp import LlamaCPP

# ---------------- configuration ----------------
MODEL_PATH = os.environ.get("MODEL_PATH", "models/mistral-7b-instruct-v0.1.Q4_K_M.gguf")
N_THREADS = int(os.environ.get("N_THREADS", "4"))
SHARE = os.environ.get("SHARE", "0") == "1"      # 1 = public Gradio link (used in Colab)

if not os.path.exists(MODEL_PATH):
    raise SystemExit(f"Model not found at {MODEL_PATH}. Run: python download_model.py")


def file_path(f) -> Optional[str]:
    """Gradio may pass a path string or a file object, depending on version."""
    if f is None:
        return None
    return f if isinstance(f, str) else getattr(f, "name", None)


llm = LlamaCPP(
    model_path=MODEL_PATH,
    temperature=0.1,
    max_new_tokens=512,
    context_window=4096,
    model_kwargs={"n_gpu_layers": 0, "n_threads": N_THREADS},
)

# CPU-based embedding model configuration
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    device="cpu"  # Use CPU instead of CUDA
)

# Set global LlamaIndex settings
Settings.llm = llm
Settings.embed_model = embed_model
Settings.context_window = 4096
Settings.chunk_size = 512
Settings.chunk_overlap = 100

@dataclass
class ResumeMetadata:
    """Stores metadata about the resume"""
    filename: str = ""
    total_pages: int = 0
    sections_found: List[str] = field(default_factory=list)
    processing_time: float = 0.0
    candidate_name: Optional[str] = None
    years_experience: Optional[int] = None
    key_skills: List[str] = field(default_factory=list)
    ats_score: float = 0.0
    industry: Optional[str] = None


@dataclass
class ConversationState:
    """Tracks the resume building conversation state"""
    current_section: str = "initial"
    sections_completed: List[str] = field(default_factory=list)
    extracted_info: Dict = field(default_factory=dict)
    resume_text: str = ""
    conversation_history: List[Dict] = field(default_factory=list)

def perform_ocr_on_image(image: Image.Image) -> str:
    """Extract text from PIL Image using Tesseract OCR."""
    try:
        text = pytesseract.image_to_string(image, lang='eng')
        return text.strip()
    except Exception as e:
        print(f"OCR Error: {e}")
        return ""


def extract_text_with_ocr_fallback(page) -> Tuple[str, bool]:
    """Extract text from PDF page with OCR fallback."""
    text = page.get_text()

    if text.strip():
        return text, False

    print(f"  Page {page.number}: Running OCR...")
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img_data = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_data))
        ocr_text = perform_ocr_on_image(image)

        if ocr_text:
            print(f"  ✓ OCR extracted {len(ocr_text)} characters")
            return ocr_text, True
        else:
            return "[No text found]", True
    except Exception as e:
        print(f"  ✗ OCR failed: {e}")
        return f"[OCR error: {str(e)}]", True


def process_image_file(image_path: str) -> str:
    """Process standalone image file with OCR."""
    try:
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')

        text = perform_ocr_on_image(image)
        return text if text else "[No text found in image]"
    except Exception as e:
        return f"[Error processing image: {str(e)}]"

def classify_resume_industry(text: str) -> str:
    """Classify resume by industry/role"""
    text_lower = text.lower()

    patterns = {
        'Software Engineering': ['python', 'java', 'react', 'api', 'backend', 'frontend', 'full stack', 'software engineer'],
        'Product Management': ['product manager', 'roadmap', 'stakeholder', 'user stories', 'agile', 'scrum'],
        'Data Science': ['machine learning', 'data analysis', 'python', 'sql', 'pandas', 'tensorflow', 'statistics'],
        'Marketing': ['marketing', 'campaign', 'seo', 'content', 'social media', 'brand'],
        'Finance': ['financial', 'accounting', 'cpa', 'investment', 'portfolio', 'analyst'],
        'Healthcare': ['medical', 'patient', 'clinical', 'healthcare', 'nurse', 'doctor'],
        'Education': ['teacher', 'educator', 'curriculum', 'student', 'teaching'],
        'Sales': ['sales', 'revenue', 'quota', 'pipeline', 'crm', 'b2b', 'account executive'],
    }

    scores = {}
    for industry, keywords in patterns.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[industry] = score

    if scores:
        return max(scores, key=scores.get)
    return 'General'


def extract_years_of_experience(text: str) -> Optional[int]:
    """Extract years of experience from resume text"""
    patterns = [
        r'(\d+)\+?\s*years?\s+(?:of\s+)?experience',
        r'experience[:\s]+(\d+)\+?\s*years?',
        r'(\d+)\+?\s*years?\s+in\s+',
    ]

    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return int(match.group(1))

    return None


def extract_key_skills(text: str) -> List[str]:
    """Extract key technical/professional skills"""
    skill_patterns = [
        r'skills?[:\s]+([^\n]+)',
        r'technologies?[:\s]+([^\n]+)',
        r'technical\s+skills?[:\s]+([^\n]+)',
    ]

    skills = []
    for pattern in skill_patterns:
        matches = re.findall(pattern, text.lower())
        for match in matches:
            skill_items = re.split(r'[,;•\|]', match)
            skills.extend([s.strip() for s in skill_items if len(s.strip()) > 2])

    return list(dict.fromkeys(skills))[:10]


def calculate_ats_score(text: str) -> float:
    """Calculate ATS compatibility score"""
    score = 100.0
    text_lower = text.lower()

    if len(text) < 500:
        score -= 20

    required_sections = ['experience', 'education', 'skills']
    for section in required_sections:
        if section not in text_lower:
            score -= 15

    if not re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text):
        score -= 10

    if not re.search(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', text):
        score -= 5

    metrics_count = len(re.findall(r'\d+%|\$\d+|Rank #\d+|\d+\+', text))
    score += min(metrics_count * 2, 20)

    return max(0.0, min(100.0, score))

def extract_resume_text(pdf_file) -> Tuple[str, ResumeMetadata]:
    """Extract text from resume PDF/image with OCR support"""
    start_time = datetime.now()

    try:
        path = file_path(pdf_file)
        if path:
            filename = os.path.basename(path)
            file_ext = filename.lower().split('.')[-1]

            if file_ext == 'pdf':
                doc = fitz.open(path)
                full_text = ""
                total_ocr_pages = 0

                for page_num, page in enumerate(doc):
                    text, used_ocr = extract_text_with_ocr_fallback(page)
                    full_text += f"\n{text}"
                    if used_ocr:
                        total_ocr_pages += 1

                total_pages = len(doc)
                doc.close()

            elif file_ext in ['png', 'jpg', 'jpeg', 'tiff', 'bmp']:
                full_text = process_image_file(path)
                total_pages = 1
                total_ocr_pages = 1
            else:
                raise ValueError(f"Unsupported file type: {file_ext}")
        else:
            raise ValueError("Invalid file input")

        # Detect sections
        sections_found = []
        section_keywords = {
            'Summary': ['summary', 'objective', 'profile'],
            'Experience': ['experience', 'work history', 'employment'],
            'Education': ['education', 'academic', 'degree'],
            'Skills': ['skills', 'technologies', 'competencies'],
            'Projects': ['projects', 'portfolio'],
            'Certifications': ['certifications', 'certificates'],
        }

        text_lower = full_text.lower()
        for section, keywords in section_keywords.items():
            if any(kw in text_lower for kw in keywords):
                sections_found.append(section)

        # Extract metadata
        industry = classify_resume_industry(full_text)
        years_exp = extract_years_of_experience(full_text)
        key_skills = extract_key_skills(full_text)
        ats_score = calculate_ats_score(full_text)

        processing_time = (datetime.now() - start_time).total_seconds()

        metadata = ResumeMetadata(
            filename=filename,
            total_pages=total_pages,
            sections_found=sections_found,
            processing_time=processing_time,
            years_experience=years_exp,
            key_skills=key_skills,
            ats_score=ats_score,
            industry=industry
        )

        return full_text, metadata

    except Exception as e:
        print(f"Error extracting resume: {e}")
        raise

SKILL_TRANSLATION_DATABASE = {
    # Teacher → Product Manager
    ('Education', 'Product Management'): {
        'lesson planning': 'product roadmapping',
        'curriculum development': 'feature specification',
        'student assessment': 'user feedback analysis',
        'classroom management': 'team coordination',
        'teaching': 'stakeholder communication',
        'grading': 'metrics tracking',
    },

    # Engineer → Product Manager
    ('Software Engineering', 'Product Management'): {
        'coding': 'technical specification',
        'debugging': 'problem solving',
        'system design': 'product architecture',
        'api development': 'integration planning',
        'code review': 'quality assurance',
    },

    # Sales → Marketing
    ('Sales', 'Marketing'): {
        'cold calling': 'outbound campaigns',
        'quota attainment': 'goal achievement',
        'pipeline management': 'funnel optimization',
        'client meetings': 'stakeholder presentations',
        'crm usage': 'marketing automation',
    },
}


def translate_experience(experience_text: str, from_industry: str, to_industry: str) -> str:
    """Translate experience from one industry to another"""
    translation_key = (from_industry, to_industry)

    if translation_key not in SKILL_TRANSLATION_DATABASE:
        return experience_text

    translations = SKILL_TRANSLATION_DATABASE[translation_key]
    translated_text = experience_text.lower()

    for old_term, new_term in translations.items():
        translated_text = translated_text.replace(old_term, new_term)

    return translated_text

class ResumeRAGAssistant:
    """
    Complete RAG pipeline for resume analysis and building
    """

    def __init__(self):
        self.index = None
        self.metadata = None
        self.raw_text = ""
        self.query_engine = None
        self.document_id = None
        self.conversation_state = ConversationState()

    def reset(self):
        """Reset the assistant"""
        self.index = None
        self.metadata = None
        self.raw_text = ""
        self.query_engine = None
        self.document_id = None
        self.conversation_state = ConversationState()
        print("🔄 Assistant reset")

    def process_resume(self, pdf_file):
        """Process uploaded resume"""
        self.reset()

        print("📄 Extracting resume...")
        self.raw_text, self.metadata = extract_resume_text(pdf_file)

        if not self.raw_text.strip():
            raise ValueError("No text extracted from file")

        print(f"✅ Extracted {len(self.raw_text)} characters")
        print(f"📋 Sections: {', '.join(self.metadata.sections_found)}")
        print(f"🎯 Industry: {self.metadata.industry}")
        print(f"📊 ATS Score: {self.metadata.ats_score:.0f}%")

        # Generate document ID
        self.document_id = hashlib.md5(self.raw_text.encode()).hexdigest()[:8]

        # Create LlamaIndex document
        document = Document(
            text=self.raw_text,
            metadata={
                "filename": self.metadata.filename,
                "pages": self.metadata.total_pages,
                "sections": ", ".join(self.metadata.sections_found),
                "industry": self.metadata.industry,
                "type": "resume",
                "doc_id": self.document_id,
            },
            doc_id=self.document_id
        )

        print("🔨 Building vector index...")
        self.index = VectorStoreIndex.from_documents(
            [document],
            show_progress=True
        )

        # Create query engine with CPU-optimized settings
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=4,
            response_mode="compact",
            llm=LlamaCPP(
                model_path=MODEL_PATH,
                temperature=0.7,
                max_new_tokens=1024,
                context_window=4096,
                model_kwargs={"n_gpu_layers": 0, "n_threads": N_THREADS},  # CPU only
                verbose=False,
            )
        )

        print("✅ Resume indexed!\n")
        return self.metadata

    def analyze_resume(self, analysis_type: str) -> Dict:
        """Perform specific resume analysis"""
        if not self.query_engine:
            return {'answer': "Please upload a resume first.", 'confidence': 0.0}

        analysis_prompts = {
            'strengths': f"""Analyze this resume and identify the TOP 3 STRENGTHS with specific evidence:

For each strength:
1. Quote the exact accomplishment from the resume
2. Explain why it's strong (metrics, impact, leadership, etc.)
3. Rate the strength (Strong/Very Strong/Exceptional)

Example format:
**Strength 1: Quantified Impact**
- Quote: "Increased revenue by 40% ($2M) through strategic partnerships"
- Why it's strong: Shows measurable business impact with specific numbers
- Rating: Very Strong

Focus on:
- Quantifiable achievements (numbers, percentages, dollar amounts)
- Leadership examples (team size, projects led)
- Unique skills or rare accomplishments
- Clear business impact

Be specific and cite exact text.""",

            'weaknesses': f"""Identify TOP 3 AREAS FOR IMPROVEMENT with actionable fixes:

For each weakness:
1. Identify the specific issue
2. Quote the problematic section from the resume
3. Provide a concrete "before → after" example
4. Explain why the change improves the resume

Example format:
**Weakness 1: Vague Responsibilities**
- Issue: Bullet point lacks impact and metrics
- Current text: "Responsible for managing social media"
- Improved version: "Managed social media across 3 platforms (10K+ followers), increasing engagement 45% through data-driven content strategy"
- Why better: Adds platforms, follower count, specific metric, and strategy

Look for:
- Missing metrics (no numbers, percentages, or amounts)
- Passive language ("responsible for", "helped with")
- Vague descriptions without context
- Weak action verbs
- Spelling/grammar errors

Provide specific before/after examples from THIS resume.""",

            'ats_optimization': f"""Perform a detailed ATS (Applicant Tracking System) analysis with specific recommendations:

**Part 1: Keyword Analysis**
- Extract all keywords currently in the resume
- Identify overused words (appears 3+ times)
- List important keywords that are MISSING for this role/industry
- Provide specific phrases to add

**Part 2: Section Analysis**
- Check for required sections: Contact Info, Summary, Experience, Education, Skills
- Identify any sections with poor formatting (tables, columns, graphics)
- Check if contact info is parseable (email, phone visible)

**Part 3: Language Optimization**
For each overused word/phrase:
- Word: "[overused word]" (used X times)
- Alternative suggestions: [list 3-5 synonyms]
- Example replacement: Show how to rewrite one bullet point

**Part 4: Specific Fixes**
Provide 5 concrete changes:
1. [Specific issue] → [Exact fix with before/after]
2. [Specific issue] → [Exact fix with before/after]
etc.

Example:
**Issue**: Word "managed" used 7 times
**Alternatives**: Led, Directed, Oversaw, Coordinated, Spearheaded
**Example fix**:
- Before: "Managed team of developers"
- After: "Led cross-functional development team of 8 engineers"

Be extremely specific. Quote actual text from the resume.""",

            'industry_match': f"""Analyze this resume and determine the BEST SUITED INDUSTRIES and roles:

**Part 1: Current Profile Analysis**
Based on the resume content:
- Primary skills and expertise
- Years of experience and level (Entry/Mid/Senior)
- Educational background
- Project types and accomplishments

**Part 2: Top 3 Best-Fit Industries**

For each industry, provide:
1. **Industry Name** (e.g., "Software Engineering - Backend", "Product Management - SaaS", "Data Science - Finance")
2. **Match Score**: X/10
3. **Why it's a good fit**: List 3-4 specific pieces of evidence from the resume
4. **Sample job titles**: 3-5 specific roles they could apply for
5. **Salary range**: Expected compensation based on experience level

Example format:
**Industry 1: Software Engineering - Cloud Infrastructure** (9/10)
- Why good fit:
  * 5 years experience with AWS, Docker, Kubernetes (from Experience section)
  * Led team of 8 engineers (leadership experience)
  * Architected systems serving 50K+ users (scale experience)
  * CS degree from top university

- Sample roles:
  * Senior Software Engineer - Cloud
  * DevOps Engineer
  * Site Reliability Engineer (SRE)
  * Cloud Solutions Architect

- Expected salary: $130K-$180K (based on 5 years experience, leadership)

**Part 3: Alternative Industries** (Good matches but require skill additions)
List 2 industries where they could pivot with 6-12 months of learning:
- Industry name
- What skills to add
- Why they'd be competitive

**Part 4: Industries to AVOID**
List 1-2 industries that would be a poor fit and explain why.

Be specific and use actual evidence from the resume.""",
        }

        prompt = analysis_prompts.get(analysis_type, "Analyze this resume.")

        try:
            response = self.query_engine.query(prompt)

            # Extract sources but DON'T include in output
            sources = []
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    if hasattr(node, 'text'):
                        sources.append({
                            'text': node.text[:150] + "...",
                            'score': node.score if hasattr(node, 'score') else 0.0
                        })

            confidence = (sum(s['score'] for s in sources) / len(sources) * 100) if sources else 50.0

            return {
                'answer': str(response),
                'sources': sources,
                'confidence': min(confidence, 100.0),
                'chunks_used': len(sources)
            }

        except Exception as e:
            print(f"Analysis error: {e}")
            return {
                'answer': f"Error during analysis: {str(e)}",
                'confidence': 0.0,
                'chunks_used': 0
            }

    def conversational_query(self, user_message: str, conversation_history: List = None) -> str:
        """Handle conversational resume building"""
        if not self.query_engine:
            return "Please upload a resume first, or let's start building one from scratch!"

        # Build context from conversation history
        context = ""
        if conversation_history:
            context = "\n".join([
                f"User: {msg['user']}\nAssistant: {msg['assistant']}"
                for msg in conversation_history[-3:]
            ])

        prompt = f"""You are a professional resume consultant helping to improve or build a resume.

Previous conversation:
{context}

Current resume content:
{self.raw_text[:1000]}...

User question: {user_message}

Provide helpful, specific advice. If the user is asking about improvements, reference specific parts of their resume. If building from scratch, ask clarifying questions to extract details.

Response:"""

        try:
            response = self.query_engine.query(prompt)
            return str(response)
        except Exception as e:
            return f"Error: {str(e)}"

# Initialize the assistant
assistant = ResumeRAGAssistant()

def upload_resume_handler(file):
    """Handle resume upload"""
    if file is None:
        return (
            "Please upload a resume file",
            "",
            "",
            None,
            None,
            gr.update(visible=False)
        )

    try:
        metadata = assistant.process_resume(file)

        status = f"""**Resume Processed Successfully**

**File:** {metadata.filename}
**Pages:** {metadata.total_pages}
**Industry:** {metadata.industry}
**ATS Score:** {metadata.ats_score:.0f}%
**Processing Time:** {metadata.processing_time:.1f}s"""

        analysis = f"""### Document Analysis

**Sections Found:** {', '.join(metadata.sections_found) if metadata.sections_found else 'None detected'}

**Years of Experience:** {metadata.years_experience if metadata.years_experience else 'Not detected'}

**Industry Classification:** {metadata.industry}
"""

        preview = assistant.raw_text

        ats_visual = f"""### ATS Compatibility Score

**Score: {metadata.ats_score:.0f}/100**

{'🟢' * int(metadata.ats_score/10)}{'⚪' * (10 - int(metadata.ats_score/10))}

{get_ats_recommendation(metadata.ats_score)}
"""

        pdf_images = convert_pdf_to_images(file)

        return (
            status,
            analysis,
            preview,
            ats_visual,
            pdf_images,
            gr.update(visible=True, open=True)
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return (
            f"Error: {str(e)}",
            "",
            "",
            None,
            None,
            gr.update(visible=False)
        )


def get_ats_recommendation(score: float) -> str:
    """Get recommendation based on ATS score"""
    if score >= 80:
        return "Excellent - Your resume is highly ATS-compatible."
    elif score >= 60:
        return "Good - Room for improvement. Check recommendations below."
    else:
        return "Needs work - Your resume may not pass ATS screening. See critical fixes below."


def run_analysis(analysis_type):
    """Run specific analysis"""
    if not assistant.query_engine:
        return "### Please upload a resume first"

    result = assistant.analyze_resume(analysis_type)
    response = f"### {analysis_type.replace('_', ' ').title()}\n\n{result['answer']}\n\n"
    response += f"---\n*Analysis Confidence: {result['confidence']:.1f}%*"
    return response


def chat_with_resume(message, history):
    """Handle chat interactions"""
    if not assistant.query_engine and not message.strip():
        return history

    conv_history = [
        {"user": h[0], "assistant": h[1]}
        for h in history
    ] if history else []

    response = assistant.conversational_query(message, conv_history)
    history = history + [[message, response]]
    return history


def clear_chat():
    """Clear chat history"""
    return []


def convert_pdf_to_images(file):
    """Convert PDF pages to images for preview"""
    path = file_path(file)
    file_ext = os.path.splitext(path)[1].lower()

    if file_ext == '.pdf':
        try:
            doc = fitz.open(path)
            preview_images = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                img_path = os.path.join(tempfile.gettempdir(), f'preview_page_{page_num}.png')
                pix.save(img_path)
                preview_images.append(img_path)

            doc.close()
            return preview_images if preview_images else None
        except Exception as e:
            print(f"PDF preview error: {e}")
            return None
    else:
        return [path]


def analyze_job_fit(jd_text):
    """Analyze how well resume matches job description"""
    if not assistant.query_engine:
        return "### Please upload your resume first (Tab 1)"

    if not jd_text or len(jd_text.strip()) < 100:
        return "### Please paste a complete job description (at least 100 characters)"

    prompt = f"""Analyze how well this resume matches the following job description:

JOB DESCRIPTION:
{jd_text}

RESUME CONTENT:
{assistant.raw_text[:2000]}

Provide a detailed job fit analysis:

**Part 1: Overall Match Score**
- Match percentage: X/100
- Overall assessment: Excellent/Good/Fair/Poor fit
- One sentence summary

**Part 2: Skills Comparison**

✅ **Skills You Have** (that match the job):
List 5-8 skills from your resume that match job requirements
- [Skill] - Evidence: [where it appears on your resume]

⚠️ **Skills You're Missing** (mentioned in job description):
List 3-5 required skills you don't have
- [Skill] - Priority: High/Medium/Low
- Quick fix: [How to add this to your resume if you have related experience]

**Part 3: Experience Alignment**
- Years required: X years
- Your experience: Y years
- Assessment: [Meets/Exceeds/Below requirements]

**Part 4: Resume Tailoring Recommendations**

Provide 5 specific changes to make your resume perfect for this job:

1. **Add Keywords**:
   - Missing keywords: [list 3-5 keywords from JD]
   - Where to add them: [specific section]
   - Example: "Add 'Agile methodology' to Skills section"

2. **Reorder Bullets**:
   - Which experience bullets to move to top
   - Why: [relevance to this specific job]

3. **Emphasize Relevant Projects**:
   - [Project from your resume] matches [requirement from JD]
   - How to highlight it better

4. **Add Missing Sections**:
   - [Section to add, if any]
   - What to include

5. **Quantify Achievements**:
   - [Specific bullet to improve]
   - Suggested improvement with metrics

**Part 5: Application Strategy**
- Should you apply? Yes/No/Maybe
- If Maybe: What to do first (learn skill, add project, etc.)
- Estimated time to become competitive: X days/weeks
- Cover letter focus: [Top 3 things to emphasize]

Be specific and actionable. Use actual text from the resume and job description."""

    try:
        response = assistant.query_engine.query(prompt)
        return f"### Job Fit Analysis\n\n{str(response)}\n\n---\n*Analysis based on current resume*"
    except Exception as e:
        return f"### Error\n\nCouldn't analyze job fit: {str(e)}"


def generate_cover_letter(jd_text):
    """Generate personalized cover letter"""
    if not assistant.query_engine:
        return "### Please upload your resume first (Tab 1)"

    if not jd_text or len(jd_text.strip()) < 100:
        return "### Please paste a complete job description"

    prompt = f"""Generate a professional cover letter for this job application:

JOB DESCRIPTION:
{jd_text}

CANDIDATE'S RESUME:
{assistant.raw_text[:2500]}

Write a compelling cover letter following this structure:

**[Opening Paragraph]**
- Express enthusiasm for the specific role and company
- Mention how you found the position
- Brief statement of why you're a strong fit (1-2 sentences)

**[Body Paragraph 1: Relevant Experience]**
- Highlight your most relevant experience from the resume
- Use specific examples that match job requirements
- Include quantifiable achievements
- Connect your past work to their needs

**[Body Paragraph 2: Skills & Qualifications]**
- Address 2-3 key requirements from the job description
- Provide evidence from your background
- Show how your skills solve their problems
- Mention relevant tools/technologies they mentioned

**[Body Paragraph 3: Why This Company/Role]**
- Show you researched the company
- Explain why you want THIS job (not just any job)
- Connect your career goals to their mission
- Demonstrate cultural fit

**[Closing Paragraph]**
- Reiterate interest and fit
- Call to action (looking forward to discussing, etc.)
- Thank them for consideration
- Professional sign-off

CRITICAL REQUIREMENTS:
1. Use ONLY information from the resume - don't fabricate experience
2. Mirror language from the job description
3. Keep tone professional but enthusiastic
4. Length: 300-400 words (3-4 paragraphs)
5. Avoid clichés like "I am writing to apply" or "I would be a great fit"
6. Start strong with specific enthusiasm
7. Use actual company name if mentioned in job description
8. Include specific metrics and achievements from resume

Format as a complete letter ready to copy/paste."""

    try:
        response = assistant.query_engine.query(prompt)
        cover_letter = str(response)

        formatted_letter = f"""### Your Cover Letter

---

{cover_letter}

---

**Next Steps:**
1. Copy the letter above
2. Replace [Your Name] with your actual name
3. Add your contact information at the top
4. Add recipient's name/company if known
5. Review and customize to your voice
6. Proofread before sending

**Tips:**
* Customize the company research paragraph with specific details
* Add your contact info: email, phone, LinkedIn
* Keep it to one page (300-400 words)
* Match the tone to the company culture
"""
        return formatted_letter

    except Exception as e:
        return f"### Error\n\nCouldn't generate cover letter: {str(e)}"

def generate_interview_questions(jd_text):
    """Generate 10 likely interview questions based on resume and job description"""
    if not assistant.query_engine:
        return "### Please upload your resume first (Tab 1)"

    job_context = f"\n\nJOB DESCRIPTION:\n{jd_text}" if jd_text and len(jd_text.strip()) > 50 else ""

    prompt = f"""Based on this resume{' and job description' if job_context else ''}, generate 10 likely interview questions with suggested answers.

RESUME:
{assistant.raw_text[:2000]}{job_context}

Generate 10 interview questions covering:
1. **Behavioral Questions** (3-4 questions)
   - "Tell me about a time when..."
   - Focus on specific experiences from the resume

2. **Technical/Role-Specific Questions** (3-4 questions)
   - Based on skills and technologies mentioned
   - Industry-specific scenarios

3. **Situational Questions** (2-3 questions)
   - "How would you handle..."
   - Based on responsibilities in the resume

For EACH question, provide:
- **Question**: [The actual question]
- **Why they ask this**: [The interviewer's intent]
- **Suggested answer structure**: [Brief framework using STAR method]
- **Key points to mention**: [Specific items from YOUR resume to reference]

Example format:

### Question 1: Behavioral
**"Tell me about a time you led a challenging project."**

**Why they ask**: Testing leadership, problem-solving, and communication skills

**Suggested structure**:
- Situation: [Brief context]
- Task: [Your responsibility]
- Action: [Steps you took]
- Result: [Quantifiable outcome]

**From your resume, mention**:
- [Specific project from resume]
- Team size you managed
- Metrics: [specific achievement]

---

Be specific and reference actual content from the resume."""

    try:
        response = assistant.query_engine.query(prompt)
        return f"### Interview Questions & Suggested Answers\n\n{str(response)}\n\n---\n*Practice these out loud! Click 'Start Mock Interview' for interactive practice.*"
    except Exception as e:
        return f"### Error\n\nCouldn't generate questions: {str(e)}"


# Global variable to track interview state
interview_state = {
    'questions_asked': 0,
    'total_questions': 5,  # Default 5 questions per mock interview
    'current_question': None,
    'waiting_for_answer': False
}


def start_mock_interview(jd_text):
    """Start an interactive mock interview"""
    global interview_state

    if not assistant.query_engine:
        return (
            "### Please upload your resume first (Tab 1)",
            [],
            gr.update(visible=False),
            gr.update(visible=False)
        )

    # Reset interview state
    interview_state = {
        'questions_asked': 0,
        'total_questions': 5,
        'current_question': None,
        'waiting_for_answer': False
    }

    # Generate first question
    job_context = f"\n\nJOB DESCRIPTION:\n{jd_text}" if jd_text and len(jd_text.strip()) > 50 else ""

    prompt = f"""You are conducting a job interview. Based on this resume{' and job description' if job_context else ''}, ask ONE interview question.

RESUME:
{assistant.raw_text[:1500]}{job_context}

Generate 1 interview question. Make it:
- Specific to their experience
- Behavioral or situational
- Appropriate difficulty level

Just output the question, nothing else. Be conversational and professional.

Question:"""

    try:
        response = assistant.query_engine.query(prompt)
        question = str(response).strip()

        interview_state['current_question'] = question
        interview_state['waiting_for_answer'] = True
        interview_state['questions_asked'] = 1

        # Initial greeting + first question
        initial_chat = [
            ["", f"**Welcome to your mock interview**\n\nI'll ask you {interview_state['total_questions']} questions based on your resume. Take your time with each answer.\n\n---\n\n**Question 1/{interview_state['total_questions']}:**\n\n{question}"]
        ]

        return (
            gr.update(value=""),  # Hide instructions
            initial_chat,
            gr.update(visible=True),  # Show answer input
            gr.update(visible=True)   # Show next/end buttons
        )
    except Exception as e:
        return (
            f"### Error\n\nCouldn't start interview: {str(e)}",
            [],
            gr.update(visible=False),
            gr.update(visible=False)
        )


def submit_interview_answer(answer, chat_history, jd_text):
    """Process the user's answer and provide feedback"""
    global interview_state

    if not answer or not answer.strip():
        return chat_history, ""

    if not interview_state['waiting_for_answer']:
        return chat_history, ""

    # Add user's answer to chat
    chat_history = chat_history + [[answer, "Analyzing your answer..."]]

    # Generate feedback
    job_context = f"\n\nJOB DESCRIPTION:\n{jd_text}" if jd_text and len(jd_text.strip()) > 50 else ""

    prompt = f"""You are an interview coach. Evaluate this candidate's answer.

QUESTION: {interview_state['current_question']}

CANDIDATE'S ANSWER: {answer}

CANDIDATE'S RESUME (for context):
{assistant.raw_text[:1500]}{job_context}

Provide constructive feedback in this format:

**What worked well:**
- [2-3 specific strengths]

**Areas to improve:**
- [2-3 specific suggestions]

**Better approach:**
[Show how to structure the answer using STAR method with their actual experience]

**Score: X/10**

Keep it encouraging but honest. Be specific."""

    try:
        response = assistant.query_engine.query(prompt)
        feedback = str(response).strip()

        # Update last message with feedback
        chat_history[-1] = [answer, feedback]

        interview_state['waiting_for_answer'] = False

        return chat_history, ""
    except Exception as e:
        chat_history[-1] = [answer, f"Error generating feedback: {str(e)}"]
        return chat_history, ""


def ask_next_question(chat_history, jd_text):
    """Ask the next interview question"""
    global interview_state

    if interview_state['questions_asked'] >= interview_state['total_questions']:
        # Interview complete
        summary = f"""
**Mock Interview Complete**

You answered {interview_state['total_questions']} questions. Great practice!

**Next Steps:**
1. Review the feedback above
2. Practice your answers out loud
3. Focus on using the STAR method
4. Add more specific metrics from your resume

Click "End Interview" to finish or "Next Question" to continue practicing.
"""
        chat_history = chat_history + [["", summary]]
        return chat_history

    # Generate next question
    job_context = f"\n\nJOB DESCRIPTION:\n{jd_text}" if jd_text and len(jd_text.strip()) > 50 else ""

    # Keep track of asked questions to avoid repeats
    previous_questions = "\n".join([h[1] for h in chat_history if "Question" in str(h[1])])

    prompt = f"""You are conducting a job interview. Based on this resume, ask ONE NEW interview question.

RESUME:
{assistant.raw_text[:1500]}{job_context}

QUESTIONS ALREADY ASKED:
{previous_questions}

Generate 1 NEW interview question that is DIFFERENT from the ones already asked. Make it:
- Specific to their experience
- Behavioral, technical, or situational
- Appropriate difficulty level

Just output the question, nothing else.

Question:"""

    try:
        response = assistant.query_engine.query(prompt)
        question = str(response).strip()

        interview_state['current_question'] = question
        interview_state['waiting_for_answer'] = True
        interview_state['questions_asked'] += 1

        chat_history = chat_history + [
            ["", f"**Question {interview_state['questions_asked']}/{interview_state['total_questions']}:**\n\n{question}"]
        ]

        return chat_history
    except Exception as e:
        chat_history = chat_history + [["", f"Error generating next question: {str(e)}"]]
        return chat_history


def end_mock_interview(chat_history):
    """End the mock interview and show summary"""
    global interview_state

    summary = f"""
### Interview Session Ended

**Questions Answered:** {interview_state['questions_asked']}/{interview_state['total_questions']}

**Summary:**
Review the feedback above and practice incorporating the suggestions.

**Interview Tips:**
* Use the STAR method for behavioral questions
* Include specific metrics from your resume
* Practice answers out loud
* Keep answers to 1-2 minutes
* Ask thoughtful questions at the end

Good luck with your real interview!
"""

    return (
        gr.update(value=summary),  # Show summary in main output
        [],  # Clear chat
        gr.update(visible=False),  # Hide answer input
        gr.update(visible=False)   # Hide next/end buttons
    )

def create_interface():
    """Create the complete Resume AI Builder interface"""

    with gr.Blocks(title="Resume AI Builder") as demo:

        gr.Markdown("""
        # Resume AI Builder
        ### AI-Powered Resume Analysis, Optimization & Career Pivot Support
        """)

        with gr.Tabs() as tabs:

            # TAB 1: Resume Upload & Analysis
            with gr.Tab("Upload & Analyze"):

                gr.Markdown("### Step 1: Upload Your Resume")

                with gr.Row():
                    with gr.Column(scale=1):
                        file_input = gr.File(
                            label="Upload Resume (PDF or Image)",
                            file_types=[".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"]
                        )

                        status_display = gr.Markdown("Waiting for upload...")

                        preview_accordion = gr.Accordion("Document Visual Preview", open=False, visible=False)
                        with preview_accordion:
                            pdf_viewer = gr.Gallery(
                                label="PDF Pages",
                                show_label=False,
                                columns=1,
                                rows=3,
                                height=600,
                                object_fit="contain",
                                interactive=False
                            )

                        with gr.Accordion("Extracted Text Preview", open=False):
                            preview_display = gr.Textbox(
                                label="Full Extracted Text",
                                lines=25,
                                interactive=False,
                                show_copy_button=True,
                                container=True,
                                autoscroll=False
                            )

                    with gr.Column(scale=1):
                        analysis_display = gr.Markdown("### Document analysis will appear here")
                        ats_score_display = gr.Markdown("### ATS score will appear here")

                gr.Markdown("---")
                gr.Markdown("### Step 2: Quick Analysis")

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("**Select Analysis Type:**")
                        strength_btn = gr.Button("Analyze Strengths", size="lg")
                        weakness_btn = gr.Button("Find Weaknesses", size="lg")
                        ats_btn = gr.Button("ATS Optimization", size="lg")
                        industry_btn = gr.Button("Best Suited Industries", size="lg")

                        gr.Markdown("""
                        **What each does:**
                        * Strengths: Highlights your top accomplishments
                        * Weaknesses: Identifies areas to improve
                        * ATS: Optimizes for applicant tracking systems
                        * Industries: Suggests best-fit career paths

                        Note: Running on CPU - responses may take 30-60 seconds
                        """)

                    with gr.Column(scale=2):
                        analysis_output = gr.Markdown("### Click a button to see analysis results")

                # Event handlers
                file_input.upload(
                    fn=upload_resume_handler,
                    inputs=[file_input],
                    outputs=[status_display, analysis_display, preview_display, ats_score_display, pdf_viewer, preview_accordion]
                )

                strength_btn.click(fn=lambda: run_analysis('strengths'), outputs=[analysis_output])
                weakness_btn.click(fn=lambda: run_analysis('weaknesses'), outputs=[analysis_output])
                ats_btn.click(fn=lambda: run_analysis('ats_optimization'), outputs=[analysis_output])
                industry_btn.click(fn=lambda: run_analysis('industry_match'), outputs=[analysis_output])

            # TAB 2: Conversational Resume Builder
            with gr.Tab("Chat & Improve"):

                gr.Markdown("""
                ### Conversational Resume Improvement
                Ask questions, get suggestions, or build your resume through conversation.

                Note: Running on CPU - responses may take 30-60 seconds
                """)

                chatbot = gr.Chatbot(label="Resume Assistant", height=500, type="tuples")

                with gr.Row():
                    msg_input = gr.Textbox(placeholder="Ask me anything about your resume or career...", scale=4, show_label=False)
                    send_btn = gr.Button("Send", scale=1, variant="primary")

                with gr.Row():
                    clear_btn = gr.Button("Clear Chat", variant="secondary")

                gr.Markdown("""
                **Example Questions:**
                * How can I make my experience section stronger?
                * What skills should I add for a Product Manager role?
                * Help me rewrite this bullet point with metrics
                * How do I translate my teaching experience for tech roles?
                """)

                msg_input.submit(fn=chat_with_resume, inputs=[msg_input, chatbot], outputs=[chatbot]).then(lambda: "", outputs=[msg_input])
                send_btn.click(fn=chat_with_resume, inputs=[msg_input, chatbot], outputs=[chatbot]).then(lambda: "", outputs=[msg_input])
                clear_btn.click(fn=clear_chat, outputs=[chatbot])

            # TAB 3: Job Application Helper
            with gr.Tab("Job Application Helper"):

                gr.Markdown("""
                ### Tailored Job Applications
                Paste a job description to get personalized insights and a custom cover letter.

                Note: Running on CPU - responses may take 30-60 seconds
                """)

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Step 1: Paste Job Description")

                        jd_input = gr.Textbox(
                            label="Job Description",
                            placeholder="Paste the full job description here...",
                            lines=15,
                            show_copy_button=False
                        )

                        with gr.Row():
                            analyze_fit_btn = gr.Button("Analyze Job Fit", variant="primary", size="lg")
                            generate_cover_letter_btn = gr.Button("Generate Cover Letter", variant="secondary", size="lg")

                    with gr.Column(scale=1):
                        gr.Markdown("#### Results")
                        job_analysis_output = gr.Markdown("### Instructions will appear here")

                gr.Markdown("""
                ---
                **Tips:**
                * Copy the entire job description for best results
                * Include company name and role for personalized cover letters
                * Use the analysis to tailor your resume before applying
                """)

                analyze_fit_btn.click(fn=analyze_job_fit, inputs=[jd_input], outputs=[job_analysis_output])
                generate_cover_letter_btn.click(fn=generate_cover_letter, inputs=[jd_input], outputs=[job_analysis_output])

            # TAB 4: Mock Interview Practice
            with gr.Tab("Mock Interview"):

                gr.Markdown("""
                ### AI-Powered Interview Practice
                Practice answering interview questions tailored to your resume and target job.

                Note: Running on CPU - responses may take 30-60 seconds
                """)

                with gr.Row():
                    # Left: Job Description Input
                    with gr.Column(scale=1):
                        gr.Markdown("#### Step 1: Paste Job Description (Optional)")

                        interview_jd_input = gr.Textbox(
                            label="Job Description",
                            placeholder="""Optional: Paste job description for tailored questions.

If left blank, questions will be based only on your resume.

Example:
Senior Product Manager
Requirements:
- 5+ years PM experience
- Led cross-functional teams
- Launched products at scale
...""",
                            lines=10,
                            show_copy_button=False
                        )

                        with gr.Row():
                            generate_questions_btn = gr.Button("Generate Interview Questions", variant="primary", size="lg")
                            start_mock_btn = gr.Button("Start Mock Interview", variant="secondary", size="lg")

                        gr.Markdown("""
                        **What each does:**
                        * Generate Questions: Get 10 likely interview questions with suggested answers
                        * Start Mock Interview: Interactive Q&A with AI feedback on each answer
                        """)

                    # Right: Results/Chat
                    with gr.Column(scale=1):
                        gr.Markdown("#### Results")

                        # Interview questions output
                        interview_questions_output = gr.Markdown("""
### Instructions

**Option 1: Generate Questions**
1. Optionally paste a job description
2. Click "Generate Interview Questions"
3. Review 10 tailored questions with suggested answers

**Option 2: Mock Interview**
1. Optionally paste a job description
2. Click "Start Mock Interview"
3. Answer questions one by one and receive feedback

**Tips:**
* Use the STAR method (Situation, Task, Action, Result)
* Include specific metrics from your resume
* Practice answers out loud before interviews
                        """)

                        # Mock interview chat
                        interview_chatbot = gr.Chatbot(
                            label="Mock Interview",
                            height=400,
                            type="tuples",
                            visible=False
                        )

                        with gr.Row(visible=False) as mock_interview_controls:
                            interview_answer_input = gr.Textbox(
                                placeholder="Type your answer here...",
                                scale=4,
                                show_label=False
                            )
                            submit_answer_btn = gr.Button("Submit Answer", scale=1, variant="primary")

                        with gr.Row(visible=False) as mock_interview_actions:
                            next_question_btn = gr.Button("Next Question", variant="secondary")
                            end_interview_btn = gr.Button("End Interview", variant="stop")

                # Event handlers for Tab 4
                generate_questions_btn.click(
                    fn=generate_interview_questions,
                    inputs=[interview_jd_input],
                    outputs=[interview_questions_output]
                )

                start_mock_btn.click(
                    fn=start_mock_interview,
                    inputs=[interview_jd_input],
                    outputs=[
                        interview_questions_output,
                        interview_chatbot,
                        mock_interview_controls,
                        mock_interview_actions
                    ]
                )

                submit_answer_btn.click(
                    fn=submit_interview_answer,
                    inputs=[interview_answer_input, interview_chatbot, interview_jd_input],
                    outputs=[interview_chatbot, interview_answer_input]
                )

                interview_answer_input.submit(
                    fn=submit_interview_answer,
                    inputs=[interview_answer_input, interview_chatbot, interview_jd_input],
                    outputs=[interview_chatbot, interview_answer_input]
                )

                next_question_btn.click(
                    fn=ask_next_question,
                    inputs=[interview_chatbot, interview_jd_input],
                    outputs=[interview_chatbot]
                )

                end_interview_btn.click(
                    fn=end_mock_interview,
                    inputs=[interview_chatbot],
                    outputs=[
                        interview_questions_output,
                        interview_chatbot,
                        mock_interview_controls,
                        mock_interview_actions
                    ]
                )

        gr.Markdown("""
        ---
        Built with Mistral 7B + LlamaIndex RAG + Gradio | Running on CPU
        """)

    return demo

if __name__ == "__main__":
    demo = create_interface()
    demo.launch(share=SHARE)
