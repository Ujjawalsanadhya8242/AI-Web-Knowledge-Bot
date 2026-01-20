def classify_intent(query, llm):
    prompt = f"""
    Classify this user query as one of:
    [general_chat, fact_finding, memory_recall].
    Query: "{query}"
    """
    result = llm.invoke(prompt)
    
    # Gemini returns AIMessage; extract its content safely
    if hasattr(result, "content"):
        text = result.content
    elif isinstance(result, str):
        text = result
    else:
        text = str(result)
    
    return text.strip().lower()
