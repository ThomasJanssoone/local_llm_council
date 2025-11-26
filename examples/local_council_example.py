"""
Example: Using LocalLanguageModelCouncil with RAG and Gradio UI

This example shows how to:
1. Configure local LLMs running on vLLM servers
2. Set up RAG for document-based context
3. Launch the Gradio web interface
4. Run evaluations with the local council

Prerequisites:
- vLLM servers running with your local models
- Install dependencies: poetry install

Usage:
    python examples/local_council_example.py
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from lm_council import LocalLanguageModelCouncil
from lm_council.rag import DocumentStore
from lm_council.ui import launch_gradio
from lm_council.judging import PRESET_EVAL_CONFIGS


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

# Set your vLLM server host (can also use VLLM_HOST environment variable)
VLLM_HOST = os.getenv("VLLM_HOST", "192.168.1.15")

# Configure your local models
# Each model should be running on a separate vLLM server instance
MODELS_CONFIG = {
    "llama-3.1-8b": {
        "host": VLLM_HOST,
        "port": 8000,
    },
    "qwen-2.5-7b": {
        "host": VLLM_HOST,
        "port": 8001,
    },
    # Add more models as needed:
    # "liquidai-1.3b": {
    #     "host": VLLM_HOST,
    #     "port": 8002,
    # },
}

# Alternative: Use base_url directly
# MODELS_CONFIG = {
#     "llama-3.1-8b": "http://192.168.1.15:8000/v1",
#     "qwen-2.5-7b": "http://192.168.1.15:8001/v1",
# }


# ═══════════════════════════════════════════════════════════════════════════════
# Example 1: Basic Usage
# ═══════════════════════════════════════════════════════════════════════════════

async def basic_example():
    """Basic usage of LocalLanguageModelCouncil."""
    print("\n" + "=" * 60)
    print("Example 1: Basic Council Usage")
    print("=" * 60)
    
    # Create the council
    council = LocalLanguageModelCouncil(
        models_config=MODELS_CONFIG,
        eval_config=PRESET_EVAL_CONFIGS["default_rubric"],
    )
    
    print(f"Council initialized with models: {council.models}")
    print(f"Model endpoints: {council.get_model_endpoints()}")
    
    # Get responses without judging (fast chat mode)
    print("\n--- Chat Mode ---")
    responses = await council.chat("What is the capital of France?")
    
    for model, response in responses.items():
        print(f"\n{model}:")
        print(f"  {response[:200]}...")
    
    # Full evaluation with judging
    print("\n--- Full Evaluation ---")
    completions_df, judgments_df = await council.execute(
        "Explain quantum computing in simple terms."
    )
    
    print(f"Completions: {len(completions_df)}")
    print(f"Judgments: {len(judgments_df)}")
    
    # Show leaderboard
    print("\n--- Leaderboard ---")
    council.leaderboard()
    
    return council


# ═══════════════════════════════════════════════════════════════════════════════
# Example 2: Using RAG for Document Context
# ═══════════════════════════════════════════════════════════════════════════════

async def rag_example():
    """Using RAG to provide document context."""
    print("\n" + "=" * 60)
    print("Example 2: RAG with Document Context")
    print("=" * 60)
    
    # Create document store
    doc_store = DocumentStore(
        persist_directory="./example_rag_data",
        embedding_model="all-MiniLM-L6-v2",
    )
    
    # Add some sample documents (you can add PDFs, DOCX, TXT files)
    sample_text = """
    Company Policy: Remote Work Guidelines
    
    1. Eligibility: All full-time employees who have completed 90 days are eligible.
    2. Equipment: The company provides a laptop and monitor for home use.
    3. Hours: Core hours are 10 AM - 3 PM in your local timezone.
    4. Communication: Daily standup at 10 AM via video call.
    5. Expenses: Internet stipend of $50/month is provided.
    
    For questions, contact HR at hr@company.com.
    """
    
    doc_store.add_text(sample_text, source="remote_work_policy")
    print(f"Document store: {doc_store.get_stats()}")
    
    # Create council
    council = LocalLanguageModelCouncil(
        models_config=MODELS_CONFIG,
        eval_config=PRESET_EVAL_CONFIGS["default_rubric"],
    )
    
    # Bind document store for automatic RAG
    doc_store.bind_to_council(council)
    
    # Query with RAG context
    query = "Am I eligible for remote work and what equipment will I get?"
    
    # Inject context before querying
    doc_store.inject_context(council, query, k=3)
    
    print(f"\nQuery: {query}")
    print("\n--- Responses with RAG Context ---")
    
    responses = await council.chat(query)
    
    for model, response in responses.items():
        print(f"\n{model}:")
        print(f"  {response[:300]}...")
    
    # Clear context when done
    doc_store.clear_council_context(council)
    
    return council, doc_store


# ═══════════════════════════════════════════════════════════════════════════════
# Example 3: Pairwise Comparison Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

async def pairwise_example():
    """Using pairwise comparison instead of rubric evaluation."""
    print("\n" + "=" * 60)
    print("Example 3: Pairwise Comparison Evaluation")
    print("=" * 60)
    
    # Use pairwise comparison config
    eval_config = PRESET_EVAL_CONFIGS["default_pairwise"]
    
    # Update reference model to one of our local models
    if hasattr(eval_config.config, 'algorithm_config'):
        eval_config.config.algorithm_config.reference_models = ["llama-3.1-8b"]
    
    council = LocalLanguageModelCouncil(
        models_config=MODELS_CONFIG,
        eval_config=eval_config,
    )
    
    print(f"Evaluation type: {eval_config.type}")
    
    # Run evaluation
    completions_df, judgments_df = await council.execute(
        "Write a haiku about programming."
    )
    
    print(f"\nCompletions: {len(completions_df)}")
    print(f"Pairwise Judgments: {len(judgments_df)}")
    
    # Show win rates
    if len(judgments_df) > 0:
        print("\n--- Win Rate Analysis ---")
        council.explicit_win_rate_heatmap()
    
    return council


# ═══════════════════════════════════════════════════════════════════════════════
# Example 4: Launch Gradio UI
# ═══════════════════════════════════════════════════════════════════════════════

def launch_ui_example():
    """Launch the Gradio web interface."""
    print("\n" + "=" * 60)
    print("Example 4: Launching Gradio UI")
    print("=" * 60)
    
    # Option 1: Launch with no pre-configuration (configure in UI)
    # launch_gradio()
    
    # Option 2: Launch with pre-configured council and document store
    council = LocalLanguageModelCouncil(
        models_config=MODELS_CONFIG,
        eval_config=PRESET_EVAL_CONFIGS["default_rubric"],
    )
    
    doc_store = DocumentStore(
        persist_directory="./lm_council_rag_data",
    )
    doc_store.bind_to_council(council)
    
    # Launch the UI
    launch_gradio(
        council=council,
        doc_store=doc_store,
        server_name="0.0.0.0",  # Allow network access
        server_port=7860,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

async def main():
    """Run all examples."""
    load_dotenv()
    
    print("\n🏛️ Local Language Model Council Examples")
    print("=" * 60)
    
    # Uncomment the example you want to run:
    
    # Example 1: Basic usage
    # await basic_example()
    
    # Example 2: RAG with documents
    # await rag_example()
    
    # Example 3: Pairwise comparison
    # await pairwise_example()
    
    # Example 4: Launch Gradio UI (blocking)
    launch_ui_example()


if __name__ == "__main__":
    asyncio.run(main())

