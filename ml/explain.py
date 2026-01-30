import os
from openai import OpenAI

def get_llm_explanation(row: dict, predicted_class: str) -> str:
    """
    Generates an explanation for the classification using OpenAI GPT-4o Mini.
    """
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    if OPENAI_API_KEY:
        try:
            client = OpenAI(api_key=OPENAI_API_KEY)
            
            views = row.get('views', 0)
            vph = row.get('views_per_hour', 0)
            like_ratio = row.get('like_ratio', 0)
            title = row.get('title', '')
            description = row.get('description', '')[:100]
            
            if views == 0:
                context_str = "Status: Pre-upload (No view data yet)."
                metrics_str = "Metrics: N/A (Prediction based on Title/Description/Timing)"
            else:
                context_str = f"Total Views: {views}"
                metrics_str = f"Views/Hour: {vph:.2f}, Like Ratio: {like_ratio:.2%}"

            prompt = f"""You are a YouTube analytics expert helping creators understand their video's predicted performance.

Video Information:
- Title: "{title}"
- Description: "{description}..."
- {context_str}
- {metrics_str}
- Predicted Lifecycle: "{predicted_class}"

Your task:
1. Explain WHY this video was classified as "{predicted_class}" based on the title, description, and available data.
2. Provide 1-2 specific, actionable suggestions to improve performance:
   - Title rewrite suggestion (if the title could be improved)
   - Description improvement tip (if relevant)

Format your response as:
**Why {predicted_class}:** [2-3 sentence explanation]

**Suggestions to Improve:**
- [Specific suggestion 1 with example]
- [Specific suggestion 2 with example]

Tone: Educational and supportive, not manipulative. Focus on genuine improvements that respect the audience.
Keep total response under 150 words."""
            
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful YouTube analytics assistant focused on providing educational insights to creators."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=250,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"LLM Error: {type(e).__name__}: {str(e)[:200]}")
            return f"Explanation unavailable (LLM Error: {type(e).__name__})."
    else:
        return "Explanation unavailable (OpenAI API Key missing)."
