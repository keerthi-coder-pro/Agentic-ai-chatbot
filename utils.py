import json
from unittest import result
from PDFHelper import PDFHelper
from system_prompt import prompt_input, rag_prompt, open_weather_prompt, rephrase_weather_report
from openai import OpenAI
from typing import Annotated, TypedDict
from langgraph.graph import add_messages
import requests

# Step1: Define the STATE
class State(TypedDict):
    messages: Annotated[list, add_messages]
    weather_related: bool
    top_k_results: list[str]

class Utility:
    def __init__(self, gemini_api_key, open_weather_api_key) -> None:
        self.MODEL_NAME_THINKING = "gemini-2.5-flash"
        self.MODEL_NAME_FASTER = "gemini-2.0-flash"
        # This is the gemini client
        self.gemini_client = OpenAI(
            api_key = gemini_api_key,
            base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        self.open_weather_api_key = open_weather_api_key

    
    def decideWeatherOrPDF(self, state: State) -> State:
        try:
            messages = [{"role" : "system", "content" : prompt_input()}, {"role" : "user", "content" : state["messages"][-1].content}]

            weather_llm =self.gemini_client.chat.completions.create(
                model = self.MODEL_NAME_FASTER,
                response_format = {"type" : "json_object"},
                messages = messages
            )

            output_json = json.loads(weather_llm.choices[-1].message.content)
            print(f"Output: {output_json["weather_related"]}")
            
            if isinstance(output_json["weather_related"], bool):
                state["weather_related"] = output_json["weather_related"]
            elif isinstance(output_json["weather_related"], str):
                valid_trues = ["1", "true", "1.0"]
                if output_json["weather_related"].lower() in valid_trues:
                    state["weather_related"] = True
                else:
                    state["weather_related"] = False
            elif isinstance(output_json["weather_related"], int):
                if output_json["weather_related"] == 1:
                    state["weather_related"] = True
                else:
                    state["weather_related"] = False
            else:
                state["weather_related"] = False

            
            return state
        except Exception as ex:
            print(f"Exception occurs: {ex}")


    def isWeatherRelated(self, state: State) -> bool:
        return state["weather_related"]
    

    def callWeatherApi(self, state: State) -> State:
        print(f"Yaah, you reached to callWeatherApi...")
        
        try:
            api_key = self.open_weather_api_key

            messages = [{"role" : "system", "content" : open_weather_prompt()}, {"role" : "user", "content" : state["messages"][-1].content}]

            weather_llm =self.gemini_client.chat.completions.create(
                model = self.MODEL_NAME_THINKING,
                response_format = {"type" : "json_object"},
                messages = messages
            )

            output_json = json.loads(weather_llm.choices[-1].message.content)

            city = output_json["city"]
            lattitude = output_json["lat"]
            longitude = output_json["lon"]

            print(f"city: {city}, lattitude: {lattitude}, longtitue: {longitude}")
            if lattitude and longitude:
                base_url = "http://api.openweathermap.org/data/2.5/weather"
                complete_url = f"{base_url}?lat={lattitude}&lon={longitude}&appid={api_key}"
                print(f"url: {complete_url}")

                response = requests.get(complete_url)
                data = response.json()

                if response.status_code == 200:     
                    print(f"Response: {response.content}")
                    messages = [{"role" : "system", "content" : rephrase_weather_report(str(response.content))}, {"role" : "user", "content" : state["messages"][-1].content}]
                    weather_response_rephrase = self.gemini_client.chat.completions.create(
                        model = self.MODEL_NAME_FASTER,
                        messages = messages
                    )
                    response = weather_response_rephrase.choices[-1].message.content
                    print("-"*50)
                    print(f"Result: {response}")
                    print("-"*50)
                    state["messages"].append({"role" : "assistant", "content" : response})
                else:
                    print(f"Error fetching weather data: {data.get('message', 'Unknown error')}")
        except Exception as ex:
            print(f"exception occurs: {ex}")

        return state

 

    def fetchPDF(self, state: State) -> State:
        print(f"Yaah, you reached to fetchPDF...")
        # Here we need to use RAG model.
        pdf_helper = PDFHelper()
        message = state["messages"][-1].content

        results = pdf_helper.search_qdrant(message)
        state["top_k_results"] = results
        messages = [{"role" : "system", "content" : rag_prompt(results)}, {"role" : "user", "content" : message}]
        rag_llm_response = self.gemini_client.chat.completions.create(
            model = self.MODEL_NAME_THINKING,
            messages = messages
        )

        response = rag_llm_response.choices[-1].message.content
        print("-"*50)
        print(f"Result: {response}")
        print("-"*50)

        state["messages"].append({"role" : "assistant", "content" : response})
        return state

if __name__ == "__main__":
    pdf_helper = PDFHelper()
    message = "what is the use of __init__() function?"

    results = pdf_helper.search_qdrant(message)

    print(f"RAG Result: {results}")