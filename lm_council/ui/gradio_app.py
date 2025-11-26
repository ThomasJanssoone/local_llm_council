"""
Gradio web interface for the Language Model Council.

Provides an interactive UI for:
- Chatting with the council
- Managing documents for RAG
- Configuring model settings
- Viewing evaluation results
"""

import asyncio
import os
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from lm_council.local_council import LocalLanguageModelCouncil, ModelConfig
from lm_council.rag import DocumentStore
from lm_council.judging import PRESET_EVAL_CONFIGS


# ═══════════════════════════════════════════════════════════════════════════════
# Global state management
# ═══════════════════════════════════════════════════════════════════════════════

class AppState:
    """Manages application state across Gradio callbacks."""
    
    def __init__(self):
        self.council: LocalLanguageModelCouncil | None = None
        self.doc_store: DocumentStore | None = None
        self.chat_history: list[tuple[str, str]] = []
        self.is_initialized = False


# ═══════════════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════════════

def run_async(coro):
    """Run an async coroutine from sync context."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    return loop.run_until_complete(coro)


def format_model_responses(responses: dict[str, str]) -> str:
    """Format model responses for display."""
    parts = []
    for model, response in responses.items():
        parts.append(f"### {model}\n\n{response}")
    return "\n\n---\n\n".join(parts)


def format_completions_table(completions_df: pd.DataFrame) -> pd.DataFrame:
    """Format completions dataframe for display."""
    if completions_df.empty:
        return pd.DataFrame()
    
    display_df = completions_df[["model", "completion_text"]].copy()
    display_df.columns = ["Model", "Response"]
    display_df["Response"] = display_df["Response"].str[:500] + "..."
    return display_df


def format_judgments_table(judgments_df: pd.DataFrame) -> pd.DataFrame:
    """Format judgments dataframe for display."""
    if judgments_df.empty:
        return pd.DataFrame()
    
    # Select relevant columns based on what's available
    columns = ["judge_model", "model_being_judged"]
    
    # Add score columns if present
    for col in judgments_df.columns:
        if col not in columns and col not in ["user_prompt", "temperature", 
                                               "completion_tokens", "prompt_tokens", 
                                               "total_tokens"]:
            columns.append(col)
    
    available_cols = [c for c in columns if c in judgments_df.columns]
    return judgments_df[available_cols]


# ═══════════════════════════════════════════════════════════════════════════════
# UI Creation Functions
# ═══════════════════════════════════════════════════════════════════════════════

def create_settings_tab(state: AppState):
    """Create the settings configuration tab."""
    
    with gr.Column():
        gr.Markdown("## Model Configuration")
        gr.Markdown(
            "Configure the local LLM endpoints. Each model should be running "
            "on a vLLM server with OpenAI-compatible API."
        )
        
        with gr.Row():
            default_host = gr.Textbox(
                label="Default Host IP",
                value=os.getenv("VLLM_HOST", "192.168.1.15"),
                placeholder="192.168.1.15",
            )
            rate_limit = gr.Slider(
                label="Rate Limit (calls/10s)",
                minimum=1,
                maximum=100,
                value=50,
                step=1,
            )
        
        gr.Markdown("### Model Endpoints")
        gr.Markdown(
            "Add your local models below. Format: `model_name:port` (one per line). "
            "The host IP from above will be used."
        )
        
        models_input = gr.Textbox(
            label="Models Configuration",
            placeholder="llama-3.1-8b:8000\nqwen-2.5-7b:8001\nliquidai-1.3b:8002",
            lines=5,
        )
        
        gr.Markdown("### Evaluation Settings")
        
        with gr.Row():
            eval_type = gr.Radio(
                label="Evaluation Type",
                choices=["direct_assessment", "pairwise_comparison"],
                value="direct_assessment",
            )
            temperature = gr.Slider(
                label="Temperature",
                minimum=0.0,
                maximum=2.0,
                value=0.7,
                step=0.1,
            )
        
        gr.Markdown("### RAG Settings")
        
        with gr.Row():
            rag_enabled = gr.Checkbox(
                label="Enable RAG",
                value=True,
            )
            rag_k = gr.Slider(
                label="Number of context chunks",
                minimum=1,
                maximum=10,
                value=5,
                step=1,
            )
        
        rag_dir = gr.Textbox(
            label="RAG Data Directory",
            value="./lm_council_rag_data",
            placeholder="./lm_council_rag_data",
        )
        
        initialize_btn = gr.Button("Initialize Council", variant="primary")
        status_text = gr.Markdown("*Council not initialized*")
        
        def initialize_council(
            host: str,
            rate: int,
            models_text: str,
            eval_type_val: str,
            temp: float,
            rag_on: bool,
            rag_directory: str,
        ):
            try:
                # Parse models configuration
                models_config = {}
                for line in models_text.strip().split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    if ":" in line:
                        parts = line.split(":")
                        model_name = parts[0].strip()
                        port = int(parts[1].strip())
                        models_config[model_name] = {
                            "host": host,
                            "port": port,
                        }
                
                if not models_config:
                    return "⚠️ No models configured. Please add at least one model."
                
                # Select eval config
                if eval_type_val == "pairwise_comparison":
                    eval_config = PRESET_EVAL_CONFIGS["default_pairwise"]
                else:
                    eval_config = PRESET_EVAL_CONFIGS["default_rubric"]
                
                # Update temperature
                eval_config.temperature = temp
                
                # Create council
                state.council = LocalLanguageModelCouncil(
                    models_config=models_config,
                    eval_config=eval_config,
                    default_host=host,
                    rate_limit_calls=rate,
                )
                
                # Create document store if RAG enabled
                if rag_on:
                    state.doc_store = DocumentStore(
                        persist_directory=rag_directory,
                    )
                    state.doc_store.bind_to_council(state.council)
                else:
                    state.doc_store = None
                
                state.is_initialized = True
                state.chat_history = []
                
                models_list = ", ".join(models_config.keys())
                rag_status = f"RAG enabled ({state.doc_store.count()} documents)" if rag_on else "RAG disabled"
                
                return f"✅ **Council initialized!**\n\n**Models:** {models_list}\n\n**{rag_status}**"
                
            except Exception as e:
                return f"❌ Error initializing council: {str(e)}"
        
        initialize_btn.click(
            fn=initialize_council,
            inputs=[default_host, rate_limit, models_input, eval_type, 
                   temperature, rag_enabled, rag_dir],
            outputs=[status_text],
        )
    
    return {
        "default_host": default_host,
        "models_input": models_input,
        "rag_enabled": rag_enabled,
        "rag_k": rag_k,
    }


def create_documents_tab(state: AppState, settings: dict):
    """Create the document management tab."""
    
    with gr.Column():
        gr.Markdown("## Document Management")
        gr.Markdown(
            "Upload documents to enable RAG (Retrieval-Augmented Generation). "
            "The council will use these documents to provide context-aware responses."
        )
        
        with gr.Row():
            with gr.Column(scale=2):
                file_upload = gr.File(
                    label="Upload Documents",
                    file_count="multiple",
                    file_types=[".pdf", ".docx", ".txt", ".md"],
                )
                upload_btn = gr.Button("Add Documents", variant="primary")
                upload_status = gr.Markdown("")
            
            with gr.Column(scale=1):
                stats_display = gr.JSON(
                    label="Document Store Stats",
                    value={},
                )
                refresh_stats_btn = gr.Button("Refresh Stats")
        
        gr.Markdown("### Document Sources")
        sources_list = gr.Dataframe(
            headers=["Source", "Actions"],
            label="Indexed Documents",
        )
        
        with gr.Row():
            source_to_delete = gr.Textbox(
                label="Source path to delete",
                placeholder="/path/to/document.pdf",
            )
            delete_btn = gr.Button("Delete Source", variant="stop")
        
        clear_all_btn = gr.Button("Clear All Documents", variant="stop")
        
        gr.Markdown("### Add Text Directly")
        
        with gr.Row():
            text_input = gr.Textbox(
                label="Text Content",
                placeholder="Paste text content here...",
                lines=5,
            )
            text_source = gr.Textbox(
                label="Source Name",
                placeholder="manual_input",
                value="manual_input",
            )
        
        add_text_btn = gr.Button("Add Text")
        
        def upload_documents(files):
            if not state.doc_store:
                return "⚠️ Please initialize the council with RAG enabled first.", {}
            
            if not files:
                return "⚠️ No files selected.", state.doc_store.get_stats()
            
            total_chunks = 0
            errors = []
            
            for file in files:
                try:
                    chunks = state.doc_store.add_file(file.name)
                    total_chunks += chunks
                except Exception as e:
                    errors.append(f"{Path(file.name).name}: {str(e)}")
            
            if errors:
                error_msg = "\n".join(errors)
                return f"⚠️ Added {total_chunks} chunks with errors:\n{error_msg}", state.doc_store.get_stats()
            
            return f"✅ Successfully added {total_chunks} chunks from {len(files)} files.", state.doc_store.get_stats()
        
        def get_stats():
            if not state.doc_store:
                return {"status": "Document store not initialized"}
            return state.doc_store.get_stats()
        
        def get_sources():
            if not state.doc_store:
                return pd.DataFrame(columns=["Source"])
            sources = state.doc_store.list_sources()
            return pd.DataFrame({"Source": sources})
        
        def delete_source(source: str):
            if not state.doc_store:
                return "⚠️ Document store not initialized."
            if not source.strip():
                return "⚠️ Please enter a source path to delete."
            
            try:
                state.doc_store.delete_source(source.strip())
                return f"✅ Deleted documents from: {source}"
            except Exception as e:
                return f"❌ Error: {str(e)}"
        
        def clear_all():
            if not state.doc_store:
                return "⚠️ Document store not initialized.", {}
            
            state.doc_store.clear()
            return "✅ All documents cleared.", state.doc_store.get_stats()
        
        def add_text(text: str, source: str):
            if not state.doc_store:
                return "⚠️ Document store not initialized.", {}
            if not text.strip():
                return "⚠️ Please enter some text.", state.doc_store.get_stats()
            
            try:
                chunks = state.doc_store.add_text(text, source=source or "manual_input")
                return f"✅ Added {chunks} chunks.", state.doc_store.get_stats()
            except Exception as e:
                return f"❌ Error: {str(e)}", state.doc_store.get_stats()
        
        upload_btn.click(
            fn=upload_documents,
            inputs=[file_upload],
            outputs=[upload_status, stats_display],
        ).then(
            fn=get_sources,
            outputs=[sources_list],
        )
        
        refresh_stats_btn.click(
            fn=get_stats,
            outputs=[stats_display],
        ).then(
            fn=get_sources,
            outputs=[sources_list],
        )
        
        delete_btn.click(
            fn=delete_source,
            inputs=[source_to_delete],
            outputs=[upload_status],
        ).then(
            fn=get_stats,
            outputs=[stats_display],
        ).then(
            fn=get_sources,
            outputs=[sources_list],
        )
        
        clear_all_btn.click(
            fn=clear_all,
            outputs=[upload_status, stats_display],
        ).then(
            fn=get_sources,
            outputs=[sources_list],
        )
        
        add_text_btn.click(
            fn=add_text,
            inputs=[text_input, text_source],
            outputs=[upload_status, stats_display],
        )


def create_chat_tab(state: AppState, settings: dict):
    """Create the chat interface tab."""
    
    with gr.Column():
        gr.Markdown("## Chat with the Council")
        gr.Markdown(
            "Send messages to the council and see responses from all models. "
            "If RAG is enabled, relevant document context will be included."
        )
        
        chatbot = gr.Chatbot(
            label="Council Chat",
            height=400,
            type="messages",
        )
        
        with gr.Row():
            msg_input = gr.Textbox(
                label="Your Message",
                placeholder="Ask a question or describe a task...",
                lines=2,
                scale=4,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)
        
        with gr.Accordion("Advanced Options", open=False):
            with gr.Row():
                use_rag = gr.Checkbox(
                    label="Use RAG context",
                    value=True,
                )
                show_context = gr.Checkbox(
                    label="Show retrieved context",
                    value=False,
                )
            
            context_display = gr.Textbox(
                label="Retrieved Context",
                lines=5,
                visible=False,
            )
        
        gr.Markdown("### Model Responses")
        responses_display = gr.Markdown("")
        
        clear_btn = gr.Button("Clear Chat")
        
        def send_message(message: str, history: list, use_rag_val: bool, show_ctx: bool, rag_k: int):
            if not state.council:
                return (
                    history + [{"role": "user", "content": message}, 
                              {"role": "assistant", "content": "⚠️ Please initialize the council first in Settings."}],
                    "",
                    "",
                    gr.update(visible=False),
                )
            
            if not message.strip():
                return history, "", "", gr.update(visible=False)
            
            # Get RAG context if enabled
            context = ""
            if use_rag_val and state.doc_store:
                context = state.doc_store.get_context(message, k=rag_k)
                state.council.set_rag_context(context)
            else:
                state.council.set_rag_context(None)
            
            try:
                # Get responses from all models
                responses = run_async(state.council.chat(message))
                
                # Format responses
                formatted_responses = format_model_responses(responses)
                
                # Create summary for chat
                summary = f"**Council responded** ({len(responses)} models)\n\n"
                for model, resp in responses.items():
                    preview = resp[:100] + "..." if len(resp) > 100 else resp
                    summary += f"- **{model}**: {preview}\n"
                
                new_history = history + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": summary},
                ]
                
                return (
                    new_history,
                    formatted_responses,
                    "",
                    gr.update(visible=show_ctx, value=context if context else "No context retrieved."),
                )
                
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                return (
                    history + [{"role": "user", "content": message}, 
                              {"role": "assistant", "content": error_msg}],
                    error_msg,
                    "",
                    gr.update(visible=False),
                )
        
        def clear_chat():
            state.chat_history = []
            return [], "", "", gr.update(visible=False)
        
        send_btn.click(
            fn=send_message,
            inputs=[msg_input, chatbot, use_rag, show_context, settings["rag_k"]],
            outputs=[chatbot, responses_display, msg_input, context_display],
        )
        
        msg_input.submit(
            fn=send_message,
            inputs=[msg_input, chatbot, use_rag, show_context, settings["rag_k"]],
            outputs=[chatbot, responses_display, msg_input, context_display],
        )
        
        clear_btn.click(
            fn=clear_chat,
            outputs=[chatbot, responses_display, msg_input, context_display],
        )
        
        show_context.change(
            fn=lambda x: gr.update(visible=x),
            inputs=[show_context],
            outputs=[context_display],
        )


def create_evaluate_tab(state: AppState):
    """Create the evaluation tab."""
    
    with gr.Column():
        gr.Markdown("## Evaluate Responses")
        gr.Markdown(
            "Run a full council evaluation with judging. This will collect responses "
            "from all models and have them judge each other."
        )
        
        eval_prompt = gr.Textbox(
            label="Evaluation Prompt",
            placeholder="Enter a prompt to evaluate...",
            lines=3,
        )
        
        evaluate_btn = gr.Button("Run Evaluation", variant="primary")
        eval_status = gr.Markdown("")
        
        gr.Markdown("### Completions")
        completions_table = gr.Dataframe(label="Model Completions")
        
        gr.Markdown("### Judgments")
        judgments_table = gr.Dataframe(label="Judge Ratings")
        
        gr.Markdown("### Leaderboard")
        leaderboard_plot = gr.Image(label="Leaderboard")
        
        def run_evaluation(prompt: str):
            if not state.council:
                return "⚠️ Please initialize the council first.", None, None, None
            
            if not prompt.strip():
                return "⚠️ Please enter a prompt.", None, None, None
            
            try:
                # Run council evaluation
                completions_df, judgments_df = run_async(
                    state.council.execute(prompt)
                )
                
                # Generate leaderboard
                try:
                    leaderboard_path = "/tmp/council_leaderboard.png"
                    state.council.leaderboard(outfile=leaderboard_path)
                    leaderboard_img = leaderboard_path
                except Exception as e:
                    leaderboard_img = None
                    print(f"Could not generate leaderboard: {e}")
                
                return (
                    f"✅ Evaluation complete! {len(completions_df)} completions, {len(judgments_df)} judgments.",
                    format_completions_table(completions_df),
                    format_judgments_table(judgments_df),
                    leaderboard_img,
                )
                
            except Exception as e:
                return f"❌ Error: {str(e)}", None, None, None
        
        evaluate_btn.click(
            fn=run_evaluation,
            inputs=[eval_prompt],
            outputs=[eval_status, completions_table, judgments_table, leaderboard_plot],
        )
        
        gr.Markdown("### Export Results")
        
        with gr.Row():
            export_dir = gr.Textbox(
                label="Export Directory",
                value="./council_results",
            )
            export_btn = gr.Button("Export Results")
        
        export_status = gr.Markdown("")
        
        def export_results(directory: str):
            if not state.council:
                return "⚠️ No council to export."
            
            try:
                state.council.save(directory)
                return f"✅ Results exported to: {directory}"
            except Exception as e:
                return f"❌ Error: {str(e)}"
        
        export_btn.click(
            fn=export_results,
            inputs=[export_dir],
            outputs=[export_status],
        )


def create_results_tab(state: AppState):
    """Create the results visualization tab."""
    
    with gr.Column():
        gr.Markdown("## Results & Analysis")
        gr.Markdown(
            "View detailed analysis of council evaluations including agreement "
            "matrices, win rates, and affinity scores."
        )
        
        refresh_btn = gr.Button("Refresh Results", variant="primary")
        
        with gr.Tabs():
            with gr.Tab("Summary"):
                summary_md = gr.Markdown("*Run an evaluation to see results*")
            
            with gr.Tab("Agreement"):
                agreement_plot = gr.Image(label="Judge Agreement")
                agreement_table = gr.Dataframe(label="Agreement Matrix")
            
            with gr.Tab("Win Rates"):
                winrate_plot = gr.Image(label="Win Rate Heatmap")
            
            with gr.Tab("Affinity"):
                affinity_plot = gr.Image(label="Affinity Heatmap")
        
        def refresh_results():
            if not state.council:
                return (
                    "*No council initialized*",
                    None, None, None, None,
                )
            
            completions_df = state.council.get_completions_df()
            judgments_df = state.council.get_judging_df()
            
            if completions_df.empty:
                return (
                    "*No evaluations run yet*",
                    None, None, None, None,
                )
            
            # Generate summary
            summary = f"""
### Evaluation Summary

- **Total prompts evaluated:** {len(state.council.user_prompts)}
- **Total completions:** {len(completions_df)}
- **Total judgments:** {len(judgments_df)}
- **Models:** {', '.join(state.council.models)}
- **Judge models:** {', '.join(state.council.judge_models)}
"""
            
            # Try to generate plots
            agreement_img = None
            winrate_img = None
            affinity_img = None
            agreement_df = None
            
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                
                # Agreement
                try:
                    result = state.council.judge_agreement(show_plots=False)
                    if result:
                        _, agreement_df = result
                except Exception:
                    pass
                
                # Win rates (pairwise only)
                if state.council.eval_config.type == "pairwise_comparison":
                    try:
                        state.council.explicit_win_rate_heatmap()
                        plt.savefig("/tmp/winrate.png", bbox_inches="tight")
                        plt.close()
                        winrate_img = "/tmp/winrate.png"
                    except Exception:
                        pass
                
            except Exception as e:
                print(f"Error generating plots: {e}")
            
            return summary, agreement_img, agreement_df, winrate_img, affinity_img
        
        refresh_btn.click(
            fn=refresh_results,
            outputs=[summary_md, agreement_plot, agreement_table, winrate_plot, affinity_plot],
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Main App Creation
# ═══════════════════════════════════════════════════════════════════════════════

def create_app(
    council: LocalLanguageModelCouncil | None = None,
    doc_store: DocumentStore | None = None,
) -> gr.Blocks:
    """
    Create the Gradio application.
    
    Args:
        council: Optional pre-configured council instance.
        doc_store: Optional pre-configured document store.
        
    Returns:
        Gradio Blocks application.
    """
    # Initialize state
    state = AppState()
    state.council = council
    state.doc_store = doc_store
    state.is_initialized = council is not None
    
    # Create theme with distinctive styling
    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Source Sans Pro"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    ).set(
        body_background_fill="linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%)",
        body_background_fill_dark="linear-gradient(135deg, #0d0d1a 0%, #0b1120 50%, #081530 100%)",
        block_background_fill="rgba(255, 255, 255, 0.03)",
        block_background_fill_dark="rgba(0, 0, 0, 0.2)",
        block_border_color="rgba(99, 102, 241, 0.2)",
        block_border_color_dark="rgba(99, 102, 241, 0.3)",
        block_title_text_color="#e0e7ff",
        body_text_color="#c7d2fe",
        body_text_color_dark="#e0e7ff",
        button_primary_background_fill="linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%)",
        button_primary_background_fill_hover="linear-gradient(90deg, #4f46e5 0%, #7c3aed 100%)",
        input_background_fill="rgba(15, 23, 42, 0.6)",
        input_background_fill_dark="rgba(15, 23, 42, 0.8)",
    )
    
    # Custom CSS for extra styling
    custom_css = """
    .gradio-container {
        max-width: 1400px !important;
    }
    
    .dark .prose h1, .dark .prose h2, .dark .prose h3 {
        color: #e0e7ff !important;
    }
    
    .dark .prose p, .dark .prose li {
        color: #c7d2fe !important;
    }
    
    .dark code {
        background: rgba(99, 102, 241, 0.2) !important;
        color: #a5b4fc !important;
    }
    
    .tab-nav button {
        font-weight: 600 !important;
    }
    
    .tab-nav button.selected {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
    }
    """
    
    with gr.Blocks(
        theme=theme,
        css=custom_css,
        title="LM Council",
    ) as app:
        gr.Markdown(
            """
            # 🏛️ Language Model Council
            
            *A democratic council of local LLMs with RAG-powered document assistance*
            
            Configure your local models, upload documents for context, and let the council help with your tasks.
            """
        )
        
        with gr.Tabs() as tabs:
            with gr.Tab("⚙️ Settings", id="settings"):
                settings = create_settings_tab(state)
            
            with gr.Tab("📄 Documents", id="documents"):
                create_documents_tab(state, settings)
            
            with gr.Tab("💬 Chat", id="chat"):
                create_chat_tab(state, settings)
            
            with gr.Tab("🎯 Evaluate", id="evaluate"):
                create_evaluate_tab(state)
            
            with gr.Tab("📊 Results", id="results"):
                create_results_tab(state)
        
        gr.Markdown(
            """
            ---
            *Built with [LM Council](https://github.com/llm-council/lm-council) • 
            Using local LLMs via vLLM • RAG powered by ChromaDB & Sentence Transformers*
            """
        )
    
    return app


def launch_gradio(
    council: LocalLanguageModelCouncil | None = None,
    doc_store: DocumentStore | None = None,
    share: bool = False,
    server_name: str = "0.0.0.0",
    server_port: int = 7860,
    **kwargs,
):
    """
    Launch the Gradio web interface.
    
    Args:
        council: Optional pre-configured council instance.
        doc_store: Optional pre-configured document store.
        share: Whether to create a public Gradio share link.
        server_name: Server hostname (0.0.0.0 for all interfaces).
        server_port: Server port number.
        **kwargs: Additional arguments passed to gr.Blocks.launch().
    """
    app = create_app(council=council, doc_store=doc_store)
    
    print(f"\n🏛️ Launching Language Model Council UI...")
    print(f"   Local URL: http://localhost:{server_port}")
    if server_name == "0.0.0.0":
        print(f"   Network URL: http://<your-ip>:{server_port}")
    
    app.launch(
        share=share,
        server_name=server_name,
        server_port=server_port,
        **kwargs,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Launch LM Council Gradio UI")
    parser.add_argument("--host", default="0.0.0.0", help="Server hostname")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create public share link")
    
    args = parser.parse_args()
    
    launch_gradio(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )

