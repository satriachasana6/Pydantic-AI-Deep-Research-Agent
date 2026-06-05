import gradio as gr
from research_agent import research_pipeline

async def chat_function(message, history, progress=gr.Progress()):
    """
    Chat function for Gradio interface.
    Takes the user message, runs it through the Deep Research pipeline,
    and returns the detailed Markdown report.
    """
    try:
        # Pass the Gradio progress object directly as a callback
        return await research_pipeline(message, progress_callback=progress)
    except Exception as e:
        return f"An error occurred: {str(e)}"

# Create a simple Gradio ChatInterface
demo = gr.ChatInterface(
    fn=chat_function,
    title="Deep Research Agent",
    description="A multi-step research agent that classifies input, generates search angles, fetches sources, and synthesizes a detailed report. Powered by Pydantic AI and DuckDuckGo.",
)

if __name__ == "__main__":
    demo.launch()
