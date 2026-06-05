import os
import asyncio
import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from ddgs import DDGS
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Pydantic Models ---

class InputClassification(BaseModel):
    is_ticker: bool
    resolved_subject: str = Field(description="Company name and context if ticker, otherwise the general query")

class SearchAngles(BaseModel):
    angles: list[str] = Field(description="3-4 non-overlapping search angles/keywords")

class ExtractedFact(BaseModel):
    fact: str
    source_url: str
    source_title: str

class SectionFindings(BaseModel):
    angle: str
    key_findings: list[str]
    evidence_bullets: list[ExtractedFact]
    risks_conflicts: list[str]

# --- Agents ---

classifier_agent = Agent(
    'openai:gpt-5-mini',
    output_type=InputClassification,
    system_prompt=(
        "Analyze the user input. Determine if it is a stock ticker or a general query. "
        "If it's a ticker, resolve to company name and context (e.g., NVDA -> NVIDIA, semiconductors, GPU, AI). "
        "If general, just return the query."
    )
)

angles_agent = Agent(
    'openai:gpt-5-mini',
    output_type=SearchAngles,
    system_prompt=(
        "Given the subject and initial search results, generate 3-4 search angles (keywords) that are relevant and non-overlapping. "
        "For a stock, examples include: SWOT analysis, last 12 months stock performance, competition and market positioning, latest quarterly results and forward guidance."
    )
)

extractor_agent = Agent(
    'openai:gpt-5-mini',
    output_type=SectionFindings,
    system_prompt=(
        "Given the search angle and the fetched page contents, extract key facts, numbers, and claims. "
        "Track which source supports which claim. Prefer primary sources for financials and reputable outlets for news."
    )
)

synthesis_agent = Agent(
    'openai:gpt-5-mini',
    system_prompt=(
        "Produce a single detailed report in Markdown based on the provided section findings.\n"
        "Include:\n"
        "- Executive summary\n"
        "- Key findings per section\n"
        "- Evidence bullets with citations (url + source title)\n"
        "- Risks/uncertainties and conflicting info\n"
        "- 'What to watch next' list\n"
        "Make it professional, well-structured, and easy to read."
    )
)

# --- Helper Functions ---

async def fetch_page(url: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            # Extract text
            text = soup.get_text(separator=' ', strip=True)
            # Truncate to avoid massive tokens
            return text[:5000]
    except Exception as e:
        return f"Failed to fetch content: {str(e)}"

async def deep_dive_angle(angle: str) -> SectionFindings:
    # 1. Search DDG
    try:
        def search_ddg():
            with DDGS() as ddgs:
                return list(ddgs.text(angle, max_results=3))
        results = await asyncio.to_thread(search_ddg)
    except Exception as e:
        results = []
    
    # 2. Fetch pages
    fetched_contents = []
    for r in results:
        content = await fetch_page(r['href'])
        fetched_contents.append({
            'title': r['title'],
            'url': r['href'],
            'snippet': r['body'],
            'content': content
        })
    
    # 3. Extract findings
    prompt = f"Search Angle: {angle}\n\nSearch Results & Contents:\n"
    for item in fetched_contents:
        prompt += f"Title: {item['title']}\nURL: {item['url']}\nSnippet: {item['snippet']}\nContent: {item['content']}\n\n"
        
    result = await extractor_agent.run(prompt)
    return result.output

async def research_pipeline(query: str, progress_callback=None) -> str:
    """
    Executes the deep research pipeline.
    Optionally accepts a progress_callback function that takes (progress_float, desc_string).
    """
    if progress_callback:
        progress_callback(0, "Classifying input...")
    
    # 1. Classify
    class_result = await classifier_agent.run(query)
    classification = class_result.output
    subject = classification.resolved_subject
    
    if progress_callback:
        progress_callback(0.1, f"Initial discovery for: {subject}")
    
    # 2. Initial Discovery
    try:
        def search_ddg_initial():
            with DDGS() as ddgs:
                return list(ddgs.text(subject, max_results=3))
        initial_results = await asyncio.to_thread(search_ddg_initial)
    except Exception as e:
        initial_results = []
        
    initial_context = f"Subject: {subject}\n\nInitial Results:\n"
    for r in initial_results:
        initial_context += f"- {r['title']}: {r['body']}\n"
        
    if progress_callback:
        progress_callback(0.2, "Generating search angles...")
    
    # 3. Generate Angles
    angles_result = await angles_agent.run(initial_context)
    angles = angles_result.output.angles
    
    # 4. Parallel Deep Dives
    if progress_callback:
        progress_callback(0.3, f"Running deep dives for {len(angles)} angles...")
    
    tasks = [deep_dive_angle(angle) for angle in angles]
    section_findings = await asyncio.gather(*tasks)
    
    # 5. Synthesis
    if progress_callback:
        progress_callback(0.8, "Synthesizing final report...")
    
    synthesis_prompt = f"Subject: {subject}\n\nSection Findings:\n"
    for finding in section_findings:
        synthesis_prompt += f"Angle: {finding.angle}\n"
        synthesis_prompt += f"Key Findings: {finding.key_findings}\n"
        synthesis_prompt += f"Evidence:\n"
        for ev in finding.evidence_bullets:
            synthesis_prompt += f" - {ev.fact} (Source: {ev.source_title} - {ev.source_url})\n"
        synthesis_prompt += f"Risks/Conflicts: {finding.risks_conflicts}\n\n"
        
    final_result = await synthesis_agent.run(synthesis_prompt)
    
    if progress_callback:
        progress_callback(1.0, "Done!")
        
    return final_result.output
