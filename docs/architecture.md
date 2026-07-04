# Architectural Overview

## System Components

1. **Frontend (Streamlit)**: 
   - `apps/streamlit_app.py` is the main entry point for the user interface.
   - It provides a chat-based interface where users can upload datasets, start training workflows, and perform inference.

2. **Backend Services Layer**:
   - `backend/services/workflow_service.py` processes requests from the Streamlit frontend. 
   - It manages the state using a custom LangGraph implementation, bridging the chat-based interaction with complex workflows like ML training and dataset generation.

3. **Core Packages (`backend/packages/`)**:
   - `ml/`: Handles the deep learning models (training and inference) based on EfficientNetB0.
   - `storage/`: Manages local persistence for threads, datasets, trained models, and artifacts under the `.runtime/` directory.
   - `camera/` and `audio/`: Device integrations for capturing live images or processing audio.
   - `main_graph.py`: The LangGraph state machine orchestrating conversational steps and automated agents.
   - `prompts.py`: Defines the prompts for Groq LLM integrations, enabling intelligent interactions and dataset parameter extraction.

## Workflow Execution

1. **Initialization**: A user session generates a unique `thread_id`.
2. **Interaction**: User messages, file uploads, or camera captures are sent to `run_workflow_request`.
3. **State Management**: LangGraph restores past state (from `get_saved_thread`) and transitions to new states based on intent (e.g., dataset creation, model training, or chat).
4. **Persistence**: All artifacts (models, zips, metadata) are stored in `.runtime/threads/<thread_id>/`.
