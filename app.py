import os

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, template_folder=BASE_DIR)
CORS(app)

def load_local_env():
    env_path = os.path.join(BASE_DIR, ".env")

    if not os.path.exists(env_path):
        return

    with open(env_path, encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip().strip('"').strip("'")

load_local_env()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_FALLBACK_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
]

def json_error(message, status_code=500, **extra):
    payload = {"error": message}
    payload.update(extra)
    return jsonify(payload), status_code

def gemini_error_message(response):
    try:
        message = response.json().get("error", {}).get("message", "")
    except ValueError:
        message = response.text

    if response.status_code == 403 and "leaked" in message.lower():
        return "The Gemini API key has been blocked because it was reported as leaked. Revoke it in Google AI Studio, create a new key, update GEMINI_API_KEY in .env, and restart this app."

    if "api key expired" in message.lower():
        return "The Gemini API key has expired. Create a new key in Google AI Studio, update GEMINI_API_KEY in .env, and restart this app."

    if response.status_code == 429 or "quota" in message.lower():
        return "Gemini quota is temporarily exceeded. Please wait a minute and try again, or switch to another Gemini model/API key with available quota."

    if response.status_code in (500, 502, 503, 504) or "high demand" in message.lower() or "try again later" in message.lower():
        return "Gemini is temporarily busy. The app tried the available fallback models, but they are also unavailable right now. Please try again in a few minutes."

    return message or response.text

def should_try_next_model(response):
    if response.status_code == 404:
        return True

    try:
        message = response.json().get("error", {}).get("message", "").lower()
    except ValueError:
        message = response.text.lower()

    temporary_error = response.status_code in (429, 500, 502, 503, 504)
    temporary_message = any(
        phrase in message
        for phrase in (
            "quota",
            "high demand",
            "try again later",
            "temporarily unavailable",
            "overloaded",
            "service unavailable",
        )
    )

    return temporary_error or temporary_message

def post_to_gemini(model, payload):
    return requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        params={"key": GEMINI_API_KEY},
        json=payload,
        timeout=60
    )

def find_location(location):
    response = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={
            "name": location,
            "count": 1,
            "language": "en",
            "format": "json"
        },
        timeout=20
    )

    if response.status_code != 200:
        return None, json_error(response.text, response.status_code)

    results = response.json().get("results", [])

    if not results:
        return None, json_error("Location not found. Try a nearby town or city name.", 404)

    place = results[0]

    return {
        "name": place.get("name", location),
        "admin1": place.get("admin1", ""),
        "country": place.get("country", ""),
        "latitude": place.get("latitude"),
        "longitude": place.get("longitude")
    }, None

@app.route('/')
def home():
    return render_template('farm.html')

@app.route('/api/geocode')
def geocode():
    try:
        location = request.args.get("location", "").strip()

        if not location:
            return json_error("Location name is required", 400)

        place, error = find_location(location)

        if error:
            return error

        return jsonify(place)

    except requests.RequestException as e:
        return json_error(f"Location search unavailable: {e}", 502)
    except Exception as e:
        return json_error(str(e), 500)

@app.route('/api/weather')
def weather():
    try:
        location = request.args.get("location", "").strip()
        latitude = request.args.get("lat", type=float)
        longitude = request.args.get("lon", type=float)
        place = None

        if location:
            place, error = find_location(location)

            if error:
                return error

            latitude = place["latitude"]
            longitude = place["longitude"]
        elif latitude is None or longitude is None:
            return json_error("Latitude and longitude or location name are required", 400)

        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,precipitation,rain,weather_code,wind_speed_10m",
                "daily": "precipitation_sum,precipitation_probability_max,temperature_2m_max,temperature_2m_min",
                "forecast_days": 3,
                "timezone": "auto"
            },
            timeout=20
        )

        if response.status_code != 200:
            return json_error(response.text, response.status_code)

        weather_data = response.json()

        if place:
            weather_data["location"] = place

        return jsonify(weather_data)

    except requests.RequestException as e:
        return json_error(f"Weather service unavailable: {e}", 502)
    except Exception as e:
        return json_error(str(e), 500)

def to_gemini_contents(messages):
    contents = []

    for message in messages:
        role = "model" if message.get("role") == "assistant" else "user"
        content = message.get("content", "")
        parts = []

        if isinstance(content, str):
            parts.append({"text": content})
        elif isinstance(content, list):
            for item in content:
                if item.get("type") == "text":
                    parts.append({"text": item.get("text", "")})
                elif item.get("type") == "image":
                    source = item.get("source", {})
                    parts.append({
                        "inline_data": {
                            "mime_type": source.get("media_type", "image/jpeg"),
                            "data": source.get("data", "")
                        }
                    })

        if parts:
            contents.append({"role": role, "parts": parts})

    return contents

@app.route('/api/ai', methods=['POST'])
def ai():
    try:
        data = request.get_json(silent=True) or {}
        messages = data.get("messages", [])

        if not GEMINI_API_KEY:
            return json_error("Missing GEMINI_API_KEY. Add it to .env and restart the Flask app.", 500)

        if not messages:
            return json_error("At least one message is required.", 400)

        payload = {
            "system_instruction": {
                "parts": [{"text": data.get("system", "")}]
            },
            "contents": to_gemini_contents(messages),
            "generationConfig": {
                "maxOutputTokens": 3072
            }
        }

        response = None
        tried_models = []

        for model in [GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]:
            if model in tried_models:
                continue

            tried_models.append(model)
            response = post_to_gemini(model, payload)

            if response.status_code == 200 or not should_try_next_model(response):
                break

        if response.status_code != 200:
            return json_error(
                gemini_error_message(response),
                response.status_code,
                tried_models=tried_models
            )

        result = response.json()
        text = ""

        candidates = result.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            for part in parts:
                text += part.get("text", "")

        if not text:
            return json_error("Gemini returned an empty response. Try adding more field details or a clearer image.", 502)

        return jsonify({"reply": text})

    except requests.RequestException as e:
        return json_error(f"Gemini service unavailable: {e}", 502)
    except Exception as e:
        return json_error(str(e), 500)
if __name__ == '__main__':
    port = int(os.getenv("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
