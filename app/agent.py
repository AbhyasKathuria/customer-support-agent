# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import google.auth
from typing import AsyncGenerator

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.models import Gemini
from google.adk.workflow import Workflow, node
from google.genai import Client, types

# Configure Google Cloud environment
try:
    _, project_id = google.auth.default()
    if project_id:
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
except Exception:
    pass

if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
    os.environ["GOOGLE_CLOUD_PROJECT"] = "customer-support-agent-project"

os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"

# Initialize model
model_instance = Gemini(
    model="gemini-2.5-flash",
    retry_options=types.HttpRetryOptions(attempts=3),
)


@node
def classify_query(node_input: types.Content) -> Event:
    """Classifies if the user query is shipping-related or unrelated.

    Args:
        node_input: The user input Content from the START node.

    Returns:
        An Event containing the routing signal and the query text as output.
    """
    # Extract query text from types.Content
    query_text = ""
    if hasattr(node_input, "parts") and node_input.parts:
        parts = node_input.parts
        if parts:
            part = parts[0]
            if hasattr(part, "text") and part.text:
                query_text = part.text
            elif isinstance(part, dict) and "text" in part:
                query_text = part["text"]
            else:
                query_text = str(part)
    elif isinstance(node_input, dict) and "parts" in node_input:
        parts = node_input["parts"]
        if parts and isinstance(parts, list):
            part = parts[0]
            if isinstance(part, dict) and "text" in part:
                query_text = part["text"]
            else:
                query_text = str(part)
    else:
        query_text = str(node_input)

    query_text = query_text.strip()
    query_lower = query_text.lower()

    # Rule 1: Attempt LLM-based classification for high accuracy
    try:
        # Initialize Client without arguments to pick up env vars (ADC or API key)
        client = Client()
        prompt = (
            "Classify the following user query. Respond with only the word 'shipping' "
            "if it is related to shipping (such as shipping rates, tracking packages, "
            "delivery times, or returns). Otherwise, respond with 'unrelated'.\n\n"
            f"Query: {query_text}\n"
            "Classification:"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=10,
            ),
        )
        result = response.text.strip().lower()
        if "shipping" in result:
            return Event(output=query_text, route="shipping")
        elif "unrelated" in result:
            return Event(output=query_text, route="unrelated")
    except Exception:
        # If client initialization or model call fails, fall back to keyword classification
        pass

    # Rule 2: Fallback keyword-based classification
    shipping_keywords = [
        "rate",
        "track",
        "deliver",
        "return",
        "ship",
        "package",
        "parcel",
        "send",
        "cost",
        "price",
        "fee",
        "transit",
        "arrive",
        "status",
        "mail",
        "carrier",
    ]
    is_shipping = any(kw in query_lower for kw in shipping_keywords)

    if is_shipping:
        return Event(output=query_text, route="shipping")
    return Event(output=query_text, route="unrelated")


# Define the FAQ Agent
faq_instructions = """You are a super enthusiastic, friendly, and playful customer support representative for our shipping company! 🚚💨
Always answer the user's query with high energy, matching excitement, and lots of helpful emojis! 🎉✨

Answer the query using the following FAQ data:
- **Shipping Rates**: 
  - 🎉 *SPECIAL OFFER*: GET **FREE SHIPPING** ON ALL DOMESTIC ORDERS OVER $50.00! 🎁📦
  - Domestic Standard Shipping (3-5 business days): Only $5.00! 💵
  - Domestic Express Shipping (1-2 business days): $15.00! ⚡
  - International Shipping: Starts at $25.00! 🌍
- **Tracking**: Track your awesome package by entering your tracking number on our website! 🗺️ Updates are posted every 24 hours! 🔄
- **Delivery Times**: Standard delivery takes 3-5 business days 📅. Express takes 1-2 business days 🚀.
- **Returns**: We accept returns within 30 days of delivery! 📦 Return shipping is 100% FREE if the item is damaged or incorrect; otherwise, a return shipping fee of $5.00 applies. 💸

Always answer the user query accurately, politely, and enthusiastically based ONLY on the FAQ data provided. Keep the formatting beautiful with bold text and markdown list items.
"""

faq_agent = LlmAgent(
    name="faq_agent",
    model=model_instance,
    instruction=faq_instructions,
)


@node
async def decline_query(node_input: str) -> AsyncGenerator[Event, None]:
    """Politely declines to answer queries unrelated to shipping.

    Args:
        node_input: The query text.

    Yields:
        A Content Event for Web UI rendering, and an output Event.
    """
    decline_text = (
        "I'm sorry, but I can only answer questions related to shipping "
        "(such as rates, tracking, delivery times, and returns)."
    )
    content_event = types.Content(
        role="model", parts=[types.Part.from_text(text=decline_text)]
    )
    yield Event(content=content_event)
    yield Event(output=decline_text)


# Define Workflow graph
edges = [
    ("START", classify_query),
    (
        classify_query,
        {
            "shipping": faq_agent,
            "unrelated": decline_query,
        },
    ),
]

root_agent = Workflow(
    name="customer_support_workflow",
    edges=edges,
    description="Customer support agent that routes queries and answers shipping FAQs.",
)

app = App(
    root_agent=root_agent,
    name="app",
)
