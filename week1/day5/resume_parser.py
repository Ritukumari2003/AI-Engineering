import os
from pathlib import Path
from groq import Groq
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import json

from pypdf import PdfReader
from docx import Document
import time

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("No API Key available!!")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


# Defining Job Description Schema 

job_description='''
Description
Are you a software engineer who is excited about writing clean, well-tested code that ships to production and impacts millions of customers? At Amazon, you will have the opportunity to build software that operates at massive scale while growing your technical skills alongside talented engineers. As a Software Development Engineer, you will contribute to the full lifecycle of software—from design and development through testing, deployment, and operations. You will tackle well-defined problems, learn new technologies and design patterns, and collaborate with your team to deliver solutions that create real value for customers. If you are a self-starter who thrives on learning and wants to make a meaningful impact early in your career, this is the role for you.

Key job responsibilities
- Design, develop, test, deploy, and maintain software components that are high-quality, well-tested, and production-ready, collaborating with your team across the full software development lifecycle.
- Write logical, well-organized code using optimal data structures and algorithms, making thoughtful trade-offs between factors such as maintainability, efficiency, and complexity.
- Participate in code reviews and operational support, helping identify root causes of issues and advocating for improvements to software quality and reliability.
- Leverage generative artificial intelligence tools where appropriate to augment productivity, evaluating and refining outputs to ensure they meet quality standards and responsible practices.
- Collaborate with team members to refactor and improve existing software, contributing to a codebase that is easy for others to understand, extend, and maintain.

A day in the life
You will start your day reviewing code changes from teammates and providing feedback during code reviews. From there, you might pick up a well-scoped feature, break it into components, and begin writing and testing your implementation. You will join standups and design discussions where you can ask questions, share progress, and learn from more experienced engineers. When operational issues arise, you will help troubleshoot and resolve them, building your understanding of the systems your team owns.

About the team
Our team is focused on building reliable, scalable software that directly improves the customer experience at Amazon. We value collaboration, continuous learning, and writing code we are proud of. You will work alongside engineers who are invested in helping you grow, whether through mentorship, pair programming, or constructive code reviews. We are excited about what lies ahead and are looking for curious, thoughtful engineers who want to grow with us.
Basic qualifications
1+ years of non-internship professional software development experience
Experience programming with at least one software programming language
Preferred qualifications
Bachelor's degree in computer science or equivalent
'''

class JobD(BaseModel):
    role: str
    required_skills: list[str]
    preferred_skills: list[str] = []
    minimum_experience: float | None = None
    education_requirement: list[str]
    responsibilities: list[str]

jobd_schema=JobD.model_json_schema()

def parse_job_description(job_description):
    system_prompt=f'''
    You are an expert HR assisstant.

    Your job is to analyze the job description and extract strcutured information from them.

    Return only valid JSON matching this schema:
    {jobd_schema}

    IMPORTANT:
    DO NOT return the schema itself.
    DO NOT return the fields like "properties", "title", "type", etc.
    Fill the schema with the actual information extracted from the job description.

    If minimum experience is not mentioned, return null.
    If information for a list is missing, return an empty list.
    Do not invent new information.
    '''

    user_prompt=f'''
    Analyze the following jon description:
    {job_description}
    '''

    message_system={
        "role":"system",
        "content":system_prompt
    }

    message_user={
        "role":"user",
        "content":user_prompt
    }

    response_format={
        "type": "json_object"
    }

    messages=[message_system, message_user]

    response=client.chat.completions.create(model=model, messages=messages, response_format=response_format)

    # print(response)

    answer=response.choices[0].message.content 

    raw_json=answer

    job_data=json.loads(raw_json)
    jobd=JobD(**job_data)
    return jobd

# Defining Resume Schema 
class Experience(BaseModel):
    company: list[str] = []
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = []

class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone_no: str | None = None

    total_experience: float | None = None

    skills: list[str] = []
    experiences: list[Experience] = []
    projects: list[str] = []
    certifications: list[str] = []

resume_schema = Resume.model_json_schema()

def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def read_docx(file_path):
    document = Document(file_path)
    text = ""
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text += cell.text + "\n"
    return text

def read_resume(file_path):
    if file_path.suffix.lower() == ".pdf":
        return read_pdf(file_path)
    elif file_path.suffix.lower() == ".docx":
        return read_docx(file_path)
    else:
        return None

def parse_resume(resume_text):
    system_prompt=f'''
    You are an expert resume parser.

    Extract information from the resume based on its meaning,
    not only based on the extracted section heading.

    Different resumes may use different headings.
    For example:
    - Experience
    - Professional Expereince
    - Work history
    - Employment
    - Internships

    These may all contain relevant experience.

    Skills may also appear in the skills sections, work experience, internships or projects.

    Return only valid JSON matching the following schema:
    {resume_schema}

    Important rules:
    Do not invent information.
    If a value is not available, return null.
    If a list has no information, return empty list.
    Include internship as an experience.
    Extract skills mentioned across entire resume.
    '''

    user_prompt=f'''
    Parse the following resume:
    {resume_text}
    '''

    message_system={
        "role":"system",
        "content":system_prompt
    }

    message_user={
        "role":"user",
        "content":user_prompt
    }

    messages = [message_system, message_user]

    response_format={
        "type": "json_object"
    }

    response = client.chat.completions.create(
        model=model, 
        messages=messages, 
        response_format=response_format, 
        max_completion_tokens=4096
    )
    raw_json=response.choices[0].message.content
    data = json.loads(raw_json)
    resume= Resume(**data)
    return resume

class MatchResult(BaseModel):
    score: float 
    details: dict


def final_score(parsed_job, parsed_resume):
    match_schema = MatchResult.model_json_schema()
    prompt=f'''
    You are an HR recruiter.
    Compare the candidate's resume with Job description.
    
    JOB DESCRIPTION:
    {parsed_job.model_dump_json(indent=2)}

    CANDIDATE RESUME:
    {parsed_resume.model_dump_json(indent=2)}

    Return a JSON matching this schema:
    {match_schema}

    Give me:

    1. Candidate name
    2. Matching skills
    3. Missing important skills
    4. Whether experience requirement is met
    5. Overall match percentage from 0 to 100
    6. A short final verdict

    Keep the response concise and easy to read.
    '''

    message={
        "role": "user",
        "content": prompt
    }

    messages = [message]

    response_format={
        "type":"json_object"
    }

    response = client.chat.completions.create(model=model,messages=messages,response_format=response_format)
    raw_json=response.choices[0].message.content
    data=json.loads(raw_json)
    return MatchResult(**data)


# fetch all resumes from resumes folder
resume_folder = Path("resumes")
all_results=[]

for file_path in resume_folder.iterdir():
    if file_path.suffix.lower() not in [".pdf", ".docx"]:
        continue
    
    print("\nProcessing: ", file_path.name)
    
    resume_text = read_resume(file_path)
    
    parsed_job = parse_job_description(job_description)
    print("Parsed Job \n",parsed_job)
    parsed_resume=parse_resume(resume_text)
    print("Parsed Resume: \n",parsed_resume)
    
    time.sleep(5)    
    result = final_score(parsed_job, parsed_resume)
    time.sleep(5)

    print("Score: ", result.score)

    all_results.append({
        "name": parsed_resume.name,
        "score": result.score,
        "details": result.details
    })

all_results.sort(
    key=lambda candidate: candidate['score'],
    reverse=True
)

top_2 = all_results[:2]

print()

print("TOP 2 CANDIDATES")
for candidate in top_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )

    print(candidate["details"])








