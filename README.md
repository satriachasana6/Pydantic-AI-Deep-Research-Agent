# Deep Research Agent

This is a multi-step GenAI agent built using [Pydantic AI](https://ai.pydantic.dev/) and [Gradio](https://www.gradio.app/). It uses the `gpt-5-mini` model from OpenAI to perform deep research on a given topic or stock ticker.

## Features
- **Input Classification**: Detects whether the query is a general topic or a stock ticker (e.g., `NVDA`).
- **Initial Discovery**: Runs a preliminary DuckDuckGo search to gather context.
- **Search Angles Generation**: Generates 3-4 non-overlapping search angles based on the initial discovery.
- **Parallel Deep Dives**: Runs concurrent DuckDuckGo searches and fetches page contents for each angle.
- **Synthesis**: Extracts key facts, numbers, claims, and evidence to produce a comprehensive Markdown report.

## Prerequisites

- Python 3.10 or higher
- An OpenAI API key

## Setup Instructions

1. **Create and Activate a Virtual Environment**
   It is recommended to use a virtual environment to keep your dependencies isolated.
   ```bash
   python -m venv venv
   ```
   Activate the virtual environment:
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

2. **Install Dependencies**
   Open your terminal and install the required Python packages using `pip`:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**
   Open the `.env` file in the root directory and replace `your_openai_api_key_here` with your actual OpenAI API key:
   ```env
   OPENAI_API_KEY=sk-proj-...
   ```

4. **Run the Application**
   Start the Gradio frontend by running the `app.py` script:
   ```bash
   python app.py
   ```

5. **Interact with the Agent**
   Once the script is running, it will provide a local URL (usually `http://127.0.0.1:7860`). Open this URL in your web browser.
   
   You can try queries like:
   - `NVDA`
   - `NVIDIA AI chip competition`
   - `Indonesia renewable energy outlook`
   
   *Note: Research may take a minute or two as the agent performs multiple searches and page fetches in the background.*

## Files Overview
- `app.py`: The frontend application file containing the Gradio UI.
- `research_agent.py`: The backend file containing the Pydantic AI agents, DuckDuckGo search logic, and the research pipeline.
- `.env`: Environment variables file to securely store your API key.
- `requirements.txt`: List of Python dependencies needed to run the project.
