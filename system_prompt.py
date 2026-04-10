def prompt_input() -> str:
    return """
    Identify whether the user query is related to weather data.

    Response must strictly follow this JSON schema:
    {"weather_related": "bool"}

    Example:
    Input: "What's the weather like in Delhi today?"
    Output: {"weather_related": True}

    Input: "Tell me a joke about cats."
    Output: {"weather_related": False}

    You are an intelligent assistant that categorizes user input to determine if it is related to real-time weather information.
    Respond only in this JSON format: {"weather_related": "bool"}

    - Make sure always return either "True" or "False".
    """

def rag_prompt(top_k_results: list[str]) -> str:
    return f"""
    You are an expert assistant. Using the following context, 
    explain the information clearly and simply so that the user can easily understand it. 
    Avoid technical jargon unless necessary, and provide examples or analogies if helpful.
    
    Context: {top_k_results}

    Please generate your explanation in user-friendly terms suitable for a general audience."
    """


def open_weather_prompt() -> str:
    return """
    Extract the primary city mentioned in the input text and return its latitude and longitude.
    Use only the JSON format below. If no city is detected, return empty values.

    JSON Schema:
    {"city": "string", "lat": number, "lon": number}

    Rules:
    - If multiple cities are mentioned, return the primary one.
    - Use reliable sources/methods for latitude and longitude.
    - Only return JSON; do not include extra text.

    Given an input text, identify the primary city mentioned. 
    Return the city name and its coordinates using this exact JSON schema:
    {"city": "string", "lat": number, "lon": number"}
    """

def rephrase_weather_report(context: str) -> str:
    return f"""
    Summarize weather data into exactly 2 concise and informative lines.

    Requirements:
    - Include location, main weather condition, temperature (°C), and key details like wind or humidity.
    - Avoid repeating values.
    - Natural, user-friendly phrasing.

    You are a weather summarization assistant. Summarize the given weather data:
    {context}

    Generate exactly 2 concise lines including:
    - Location
    - Main weather condition
    - Temperature in °C
    - Key details like wind speed or humidity
    Avoid repetition and maintain natural phrasing.
    """

