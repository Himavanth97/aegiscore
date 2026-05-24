"""
AegisCore Environment Verification Script
Validates package imports, directory existence, and configurations before running the main Streamlit application.
"""

import sys

def verify_system_imports() -> bool:
    print("Initializing AegisCore Environment Diagnostic Verification...")
    
    modules = [
        ("streamlit", "Streamlit"),
        ("langgraph", "LangGraph"),
        ("langchain", "LangChain Core"),
        ("chromadb", "ChromaDB"),
        ("plotly", "Plotly Visuals"),
        ("pydantic", "Pydantic V2"),
        ("pandas", "Pandas DataFrames"),
        ("numpy", "NumPy Numerical Libraries"),
        ("dotenv", "python-dotenv"),
        ("sentence_transformers", "HuggingFace Embeddings Engine")
    ]
    
    all_passed = True
    for module_name, clean_name in modules:
        try:
            __import__(module_name)
            print(f"  [✓] {clean_name} imported successfully.")
        except ImportError as e:
            print(f"  [✗] Failed to import {clean_name} (module: '{module_name}'). Error: {e}")
            all_passed = False
            
    return all_passed

def main():
    try:
        from config import ENV_DIAGNOSTICS
        print("\nConfiguration Module Diagnostics:")
        print(f"  Active ChromaDB Path: {ENV_DIAGNOSTICS['chroma_db_path']}")
        print(f"  Google Gemini Key Available: {ENV_DIAGNOSTICS['has_gemini']}")
        print(f"  OpenAI API Key Available: {ENV_DIAGNOSTICS['has_openai']}")
        print(f"  Diagnostic Status: {ENV_DIAGNOSTICS['status']}")
    except Exception as e:
        print(f"\n  [✗] Configuration loading failed: {e}")
        sys.exit(1)
        
    imports_passed = verify_system_imports()
    
    if imports_passed:
        print("\n🏆 Environment Verification Passed! System is ready to run. Execute 'streamlit run app.py' to launch.")
        sys.exit(0)
    else:
        print("\n⚠ Some critical dependencies are missing or could not be loaded. Please run 'pip install -r requirements.txt'.")
        sys.exit(1)

if __name__ == "__main__":
    main()
