"""UniGuide AI Streamlit interface (presentation layer only).

Nothing in this package retrieves, ranks or generates answers. It calls the
lead's pipelines in src/ (src.rag.answer_question and
src.agent.agent_answer_question) and reads real result files from results/.
"""
