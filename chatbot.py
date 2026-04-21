"""
============================================================
AI MARKET CHATBOT — MarketOracle Assistant
============================================================
Rule-based financial education chatbot powered by the
market_knowledge.json knowledge base. Optionally uses
Anthropic Claude API if an API key is provided.
============================================================
"""

import os
import json
import re
from typing import Optional


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

_KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "market_knowledge.json")

def _load_knowledge_base() -> dict:
    """Load the market knowledge base from JSON."""
    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"terms": {}, "faq": {}}


# ============================================================
# SUGGESTED QUESTIONS
# ============================================================

SUGGESTED_QUESTIONS = {
    "Stock": [
        "What does the BUY signal mean?",
        "Explain RSI in simple terms",
        "What is the biggest risk with this prediction?",
        "How does the AI make its predictions?",
        "What is a P/E ratio?",
    ],
    "ETF": [
        "What is an ETF and how does it work?",
        "How is an ETF different from a mutual fund?",
        "What does this prediction mean for ETF investors?",
        "What is portfolio diversification?",
    ],
    "Crypto": [
        "Why is crypto so volatile?",
        "What does market cap mean for crypto?",
        "How is crypto different from stocks?",
        "Should I trust AI predictions for crypto?",
        "What is blockchain?",
    ],
    "Commodity": [
        "What drives gold prices?",
        "How does oil price affect the stock market?",
        "What is a futures contract?",
        "How are commodities different from stocks?",
    ],
    "Forex": [
        "What moves currency exchange rates?",
        "What is the USD/INR exchange rate telling us?",
        "How does forex trading work?",
        "What does this prediction mean?",
    ],
    "Index": [
        "What is a stock market index?",
        "What's the difference between NIFTY and SENSEX?",
        "What does a market correction mean?",
        "What is a circuit breaker?",
    ],
}


# ============================================================
# CHATBOT CLASS
# ============================================================

class MarketChatbot:
    """
    Market education and analysis chatbot.
    Primary: rule-based answers from market_knowledge.json
    Optional: Anthropic Claude API for advanced conversations
    """

    def __init__(self):
        self.kb = _load_knowledge_base()
        self.conversation_history: list[dict] = []
        self.anthropic_available = False

        # Check for Anthropic API key
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if api_key:
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=api_key)
                self.anthropic_available = True
            except Exception:
                self.anthropic_available = False

    def build_system_prompt(self, context: dict) -> str:
        """Build a dynamic system prompt with the current asset context."""
        asset_name = context.get("asset_name", "Unknown")
        asset_class = context.get("asset_class", "Stock")
        current_price = context.get("current_price", "N/A")
        signal = context.get("signal", "N/A")
        confidence = context.get("confidence", "N/A")
        top_reasons = context.get("top_reasons", [])

        reasons_str = ", ".join(top_reasons) if top_reasons else "N/A"

        prompt = f"""You are MarketOracle's AI assistant. You are a friendly, expert financial educator.
You explain market concepts in plain English that anyone can understand.
You never give direct buy/sell advice for real money — you always remind users this is for educational purposes.

CURRENT CONTEXT:
- Asset: {asset_name} ({asset_class})
- Current Price: {current_price}
- AI Signal: {signal}
- Confidence: {confidence}%
- Top prediction factors: {reasons_str}

You can help with:
- Technical analysis (RSI, MACD, Bollinger Bands, moving averages, etc.)
- Fundamental analysis (P/E ratio, market cap, revenue, etc.)
- Market terminology and concepts
- How the prediction model works
- Risk management and portfolio basics
- Understanding charts and indicators
- How ETFs, crypto, commodities, and forex work
- Indian market specifics (SEBI, NSE, BSE, NIFTY)

Keep answers concise (2-4 paragraphs max). Use analogies to make complex concepts easy to understand.
Always end with a perspective or actionable takeaway."""

        return prompt

    def _find_knowledge_match(self, message: str) -> Optional[str]:
        """Search the knowledge base for a matching term or FAQ."""
        msg_lower = message.lower()

        # Check FAQ first
        faq = self.kb.get("faq", {})
        faq_keywords = {
            "what_is_buy_signal": ["buy signal", "what does buy mean", "buy recommendation"],
            "what_is_sell_signal": ["sell signal", "what does sell mean", "sell recommendation"],
            "what_is_hold_signal": ["hold signal", "what does hold mean", "hold recommendation"],
            "how_confident_is_ai": ["confidence", "how confident", "how sure", "certainty", "accuracy"],
            "what_is_shap": ["shap", "why did the model", "why the prediction", "explain the prediction", "how does the ai decide"],
            "can_i_trust_predictions": ["trust", "reliable", "accurate", "should i trust", "can i trust"],
            "crypto_vs_stocks": ["crypto different", "difference between crypto", "crypto vs stock"],
            "what_drives_gold": ["drives gold", "gold prices", "why gold", "gold going up"],
        }

        for faq_key, keywords in faq_keywords.items():
            if any(kw in msg_lower for kw in keywords):
                if faq_key in faq:
                    return faq[faq_key]

        # Check terms
        terms = self.kb.get("terms", {})
        for term_key, term_data in terms.items():
            name_lower = term_data.get("name", "").lower()
            label_lower = term_data.get("plain_label", "").lower()
            key_lower = term_key.lower().replace("_", " ")

            if (key_lower in msg_lower
                or name_lower in msg_lower
                or label_lower in msg_lower
                or term_key.lower() in msg_lower):
                name = term_data.get("name", term_key)
                explanation = term_data.get("explanation", "")
                return f"**{name}**\n\n{explanation}"

        return None

    def _rule_based_response(self, message: str, context: dict) -> str:
        """Generate a response using rule-based matching against the knowledge base."""

        # Try knowledge base match
        kb_match = self._find_knowledge_match(message)
        if kb_match:
            return kb_match

        msg_lower = message.lower()

        # Context-aware responses
        signal = context.get("signal", "N/A")
        asset_name = context.get("asset_name", "this asset")
        confidence = context.get("confidence", 50)

        if any(w in msg_lower for w in ["why", "reason", "predict", "how did"]):
            reasons = context.get("top_reasons", [])
            if reasons:
                reasons_text = "\n".join(f"  {i+1}. {r}" for i, r in enumerate(reasons))
                return (
                    f"The AI predicted **{signal}** for {asset_name} based on these top factors:\n\n"
                    f"{reasons_text}\n\n"
                    f"The model is {confidence:.0f}% confident in this prediction. "
                    f"Remember, this is based on historical patterns and may not hold in the future."
                )

        if any(w in msg_lower for w in ["risk", "dangerous", "safe", "risky"]):
            return (
                f"Every investment carries risk. For {asset_name}, the key risks include:\n\n"
                f"1. **Market risk** — overall market downturns can drag any asset down\n"
                f"2. **Model risk** — the AI prediction is based on past patterns which may not repeat\n"
                f"3. **Volatility risk** — the price could swing significantly in either direction\n\n"
                f"The AI's confidence level is {confidence:.0f}%. Lower confidence means more uncertainty. "
                f"Never invest more than you can afford to lose, and consider diversifying your portfolio."
            )

        if any(w in msg_lower for w in ["how does the model", "how does the ai", "how does it work", "what model"]):
            return (
                "MarketOracle uses an **ensemble of two AI models**:\n\n"
                "1. **LSTM (Long Short-Term Memory)** — a neural network that remembers price patterns over time\n"
                "2. **Temporal Transformer** — an attention-based model that finds which past days matter most\n\n"
                "Both models analyse 60 days of data including price, volume, technical indicators, "
                "news sentiment, and the VIX fear index. Their predictions are combined by a third model "
                "(the Ensemble MLP) to produce the final forecast.\n\n"
                "To measure uncertainty, the system runs 100 simulations with slightly different conditions "
                "(called MC Dropout). If most simulations agree, confidence is high."
            )

        if any(w in msg_lower for w in ["hi", "hello", "hey", "help"]):
            return (
                f"Hello! 👋 I'm the MarketOracle AI assistant. I can help you understand:\n\n"
                f"- What the AI's prediction means for **{asset_name}**\n"
                f"- Any financial concept or market term\n"
                f"- How the prediction model works\n"
                f"- Risk management and investing basics\n\n"
                f"Try asking me something like 'What does RSI mean?' or 'Why did the AI predict {signal}?'"
            )

        # Generic fallback
        return (
            f"I'm not sure I have a specific answer for that, but here's what I can tell you:\n\n"
            f"The AI is currently showing a **{signal}** signal for **{asset_name}** "
            f"with {confidence:.0f}% confidence.\n\n"
            f"Try asking me about specific terms like 'RSI', 'MACD', 'P/E ratio', or ask "
            f"'How does the model work?' or 'What are the risks?'\n\n"
            f"I have explanations for 40+ financial terms ready for you!"
        )

    def chat(self, user_message: str, current_asset_context: dict) -> str:
        """
        Process a user message and generate a response.

        Parameters
        ----------
        user_message          : the user's question
        current_asset_context : dict with asset_name, asset_class, current_price,
                                signal, confidence, top_reasons

        Returns
        -------
        str : the assistant's response
        """
        # Add to history
        self.conversation_history.append({
            "role": "user",
            "content": user_message,
        })

        # Keep rolling window of last 20 messages
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]

        # Try Anthropic API if available
        if self.anthropic_available:
            try:
                system_prompt = self.build_system_prompt(current_asset_context)
                response = self.client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=500,
                    system=system_prompt,
                    messages=self.conversation_history,
                )
                assistant_msg = response.content[0].text

                self.conversation_history.append({
                    "role": "assistant",
                    "content": assistant_msg,
                })
                return assistant_msg

            except Exception:
                pass  # Fall through to rule-based

        # Rule-based response
        response = self._rule_based_response(user_message, current_asset_context)

        self.conversation_history.append({
            "role": "assistant",
            "content": response,
        })
        return response

    def get_suggested_questions(self, asset_class: str) -> list[str]:
        """Return 4-5 suggested starter questions based on asset type."""
        return SUGGESTED_QUESTIONS.get(asset_class, SUGGESTED_QUESTIONS["Stock"])[:5]

    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    bot = MarketChatbot()

    context = {
        "asset_name": "Reliance Industries",
        "asset_class": "Stock",
        "current_price": 1391.2,
        "signal": "BUY",
        "confidence": 92.6,
        "top_reasons": ["Closing Price trend is up", "Market Fear Level is low", "News Mood is positive"],
    }

    print("=== MarketOracle Chatbot Test ===\n")

    test_questions = [
        "Hello!",
        "What does RSI mean?",
        "Why did the AI predict BUY?",
        "What is a stop loss?",
        "How does the model work?",
    ]

    for q in test_questions:
        print(f"User: {q}")
        answer = bot.chat(q, context)
        print(f"Bot: {answer}\n{'='*50}\n")
