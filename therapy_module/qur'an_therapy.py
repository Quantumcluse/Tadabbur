import pandas as pd
from sentence_transformers import SentenceTransformer, util
import numpy as np
import joblib

# Load data and embeddings
df, verse_embeddings = joblib.load("quran_embeddings.pkl")

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

def define_emotion_prompts() -> dict:
    return {
        "hopeless": "feeling of hopelessness and needing hope from Allah",
        "anxious": "anxiety and fear, seeking calm and peace from Allah",
        "depressed": "depression and sadness, needing emotional healing from Allah",
        "fear": "fearful heart, looking for Allah’s protection and strength",
        "lonely": "feeling alone, seeking the companionship of Allah",
        "angry": "anger and frustration, needing patience and control",
        "grateful": "deep gratitude and thankfulness to Allah",
        "lost": "feeling lost and directionless, seeking guidance from Allah",
        "guilty": "guilt and remorse, asking for repentance and mercy",
        "hopeful": "hope for better days, and trust in Allah’s plan"
    }

def retrieve_one_relevant_verse(df, embeddings, model, query, top_k=15):
    query_embedding = model.encode(query, convert_to_tensor=True)
    similarities = util.cos_sim(query_embedding, embeddings)[0]
    top_results = similarities.topk(k=top_k)

    indices = top_results.indices.cpu().numpy()
    scores = top_results.values.cpu().numpy()

    random_index = np.random.choice(len(indices))
    selected_idx = indices[random_index]
    selected_score = scores[random_index]

    selected_verse = df.iloc[selected_idx].copy()
    selected_verse["Score"] = selected_score
    return selected_verse

# 👇 Interactive section
emotion_prompts = define_emotion_prompts()
print("\n📖 Qur'an Emotional Assistant")
emotion = input(f"What emotion are you feeling? ({', '.join(emotion_prompts.keys())}): ").strip().lower()

if emotion not in emotion_prompts:
    print("❌ Invalid emotion. Please choose from the list.")
else:
    query = emotion_prompts[emotion]
    result = retrieve_one_relevant_verse(df, verse_embeddings, model, query)
    print("\n🕋 Verse from the Qur'an:\n")
    print(f"📌 Surah {result['Name']} ({int(result['Surah'])}), Ayah {int(result['Ayat'])}:\n{result['Verse']}\nScore: {result['Score']:.3f}")
