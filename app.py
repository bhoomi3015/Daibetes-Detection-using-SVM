# ================================================================
# Diabetes Detection using SVM — app.py
# Flask backend: prediction + rule-based health chatbot
# ================================================================

from flask import Flask, request, jsonify, render_template
import pickle, numpy as np, os, re

app = Flask(__name__)

for f in ['model.pkl','scaler.pkl','model_info.pkl']:
    if not os.path.exists(f):
        raise FileNotFoundError(f"Run train_model.py first! Missing: {f}")

with open('model.pkl','rb')      as f: model      = pickle.load(f)
with open('scaler.pkl','rb')     as f: scaler     = pickle.load(f)
with open('model_info.pkl','rb') as f: model_info = pickle.load(f)

ORIG    = ['TimesPregnant','GlucoseConcentration','BloodPrs',
           'SkinThickness','Serum','BMI','DiabetesFunct','Age']
MEDIANS = {'GlucoseConcentration':117,'BloodPrs':72,'SkinThickness':29,'Serum':125,'BMI':32}

def preprocess(d):
    v = {k: float(d[k]) for k in ORIG}
    for col in ['GlucoseConcentration','BloodPrs','SkinThickness','Serum','BMI']:
        if v[col] == 0: v[col] = MEDIANS[col]
    v['Glucose_BMI']     = v['GlucoseConcentration'] * v['BMI']
    v['Age_Pregnancy']   = v['Age'] * v['TimesPregnant']
    v['Insulin_Glucose'] = v['Serum'] / (v['GlucoseConcentration'] + 1)
    v['BP_BMI']          = v['BloodPrs'] * v['BMI']
    v['Glucose_Age']     = v['GlucoseConcentration'] * v['Age']
    v['Glucose_sq']      = v['GlucoseConcentration'] ** 2
    v['BMI_sq']          = v['BMI'] ** 2
    order = ORIG + ['Glucose_BMI','Age_Pregnancy','Insulin_Glucose',
                    'BP_BMI','Glucose_Age','Glucose_sq','BMI_sq']
    return np.array([v[k] for k in order]).reshape(1, -1)

# ── Chatbot knowledge base ────────────────────────────────────
CHATBOT_KB = {
    # Greetings
    'hello|hi|hey|hii|good morning|good evening': {
        'reply': "Hello! 👋 I'm your Diabetes Health Assistant. I can help you with:\n• 🍎 Diet & nutrition advice\n• 🌿 Home remedies\n• 💊 Medicines & treatments\n• 📊 Understanding your results\n• ❓ General diabetes questions\n\nWhat would you like to know?"
    },
    # Diet questions
    'diet|food|eat|eating|meal|nutrition|what to eat|avoid food|food list': {
        'reply': "🍎 **Diabetes Diet Guide**\n\n✅ **Eat more of:**\n• Leafy greens (spinach, methi, palak)\n• Whole grains (brown rice, oats, bajra)\n• Lentils & legumes (dal, rajma, chana)\n• Bitter gourd (karela) — natural blood sugar reducer\n• Fenugreek seeds (methi dana)\n• Nuts — almonds, walnuts (handful/day)\n• Fish, eggs, lean chicken\n• Cinnamon — sprinkle on food\n\n❌ **Strictly avoid:**\n• White rice, maida, white bread\n• Sugary drinks (cola, juice, chai with sugar)\n• Sweets, mithai, chocolates\n• Processed/fried/fast foods\n• Alcohol\n\n💡 **Tip:** Eat 5–6 small meals instead of 3 large ones."
    },
    # Home remedies
    'home remedy|remedy|remedies|natural|herbal|ayurvedic|gharelu': {
        'reply': "🌿 **Proven Home Remedies for Diabetes**\n\n1. **Karela (Bitter Gourd) Juice** — Drink 30ml on empty stomach daily. Naturally lowers blood sugar.\n\n2. **Methi (Fenugreek) Seeds** — Soak 1 tsp seeds overnight, eat them and drink the water in the morning.\n\n3. **Cinnamon (Dalchini)** — Add ½ tsp to warm water daily. Improves insulin sensitivity.\n\n4. **Amla (Indian Gooseberry)** — Eat 1–2 raw or drink juice. Rich in Vitamin C, helps control sugar.\n\n5. **Jamun Seeds Powder** — Dry & powder jamun seeds, take ½ tsp twice daily with water.\n\n6. **Aloe Vera Juice** — 2 tbsp of fresh juice before meals helps regulate blood sugar.\n\n7. **Giloy (Guduchi)** — Boil stems in water, drink daily. Known blood sugar controller.\n\n⚠️ These support treatment but do NOT replace doctor-prescribed medicines."
    },
    # Medicines
    'medicine|medication|drug|tablet|metformin|insulin|treatment|pills': {
        'reply': "💊 **Common Diabetes Medicines**\n\n🔵 **Type 2 Diabetes (most common):**\n• **Metformin** — First-line medicine, reduces liver glucose production\n• **Glipizide / Glimepiride** — Stimulates insulin release\n• **Sitagliptin (Januvia)** — DPP-4 inhibitor, controls sugar after meals\n• **Empagliflozin** — Removes excess sugar through urine\n\n🔴 **Type 1 Diabetes:**\n• **Insulin injections** — Rapid-acting, long-acting varieties\n\n🌿 **Ayurvedic / Natural:**\n• Dia-B tablets (Himalaya)\n• Neem capsules\n• Karela-Jamun juice supplements\n\n⚠️ **IMPORTANT:** Never self-medicate. Always consult a doctor for proper prescription. Dosage depends on your specific condition."
    },
    # Exercise
    'exercise|workout|walk|yoga|physical|activity|gym|running': {
        'reply': "🏃 **Exercise Guide for Diabetics**\n\n✅ **Best exercises:**\n• **Walking** — 30 min brisk walk daily is the #1 recommendation\n• **Yoga** — Surya Namaskar, Pranayama, Vrikshasana\n• **Cycling** — Low-impact, highly effective\n• **Swimming** — Full body, easy on joints\n• **Light strength training** — 2–3x per week\n\n📅 **How much:** At least 150 minutes of moderate exercise per week\n\n⏰ **Best time:** 30–60 min after meals to prevent blood sugar spikes\n\n⚠️ **Tips:**\n• Always check blood sugar before exercising\n• Carry glucose tablets in case of hypoglycemia\n• Stay hydrated — drink water before, during, after"
    },
    # Symptoms
    'symptom|symptoms|signs|sign|feel|feeling|thirsty|urination|blurry|tired|fatigue': {
        'reply': "🩺 **Common Diabetes Symptoms**\n\n🔴 **Early Warning Signs:**\n• Frequent urination (especially at night)\n• Excessive thirst and dry mouth\n• Unexplained weight loss\n• Constant hunger even after eating\n• Blurry vision\n• Slow-healing cuts or wounds\n• Tingling/numbness in hands & feet\n• Fatigue and weakness\n• Skin darkening (neck, armpits) — called Acanthosis Nigricans\n\n🆘 **Seek immediate help if:**\n• Blood sugar > 300 mg/dL\n• Extreme confusion or dizziness\n• Fruity breath odor\n• Chest pain\n\n💡 If you notice 3+ symptoms, please see a doctor immediately for a proper blood test."
    },
    # Blood sugar levels
    'blood sugar|glucose level|sugar level|normal range|hba1c|fasting': {
        'reply': "📊 **Blood Sugar Level Guide**\n\n| Test | Normal | Pre-Diabetic | Diabetic |\n|------|--------|--------------|----------|\n| Fasting | < 100 | 100–125 | ≥ 126 |\n| After meal (2hr) | < 140 | 140–199 | ≥ 200 |\n| HbA1c (%) | < 5.7% | 5.7–6.4% | ≥ 6.5% |\n| Random | < 140 | 140–199 | ≥ 200 |\n\nAll values in mg/dL unless stated.\n\n💡 **HbA1c** is the most reliable test — shows average blood sugar over 3 months.\n\n✅ **Target for diabetics:** Fasting < 130, After meals < 180, HbA1c < 7%"
    },
    # What is diabetes
    'what is diabetes|diabetes meaning|types|type 1|type 2|explain': {
        'reply': "📚 **What is Diabetes?**\n\nDiabetes is a condition where your body cannot properly regulate blood sugar (glucose) because of problems with insulin.\n\n🔵 **Type 1** — Body doesn't produce insulin at all. Usually diagnosed in children/young adults. Requires insulin injections.\n\n🟠 **Type 2** — Body produces insulin but cells don't respond properly (insulin resistance). Most common type (90%+ of cases). Often lifestyle-related.\n\n🟡 **Gestational** — Develops during pregnancy. Usually resolves after birth but increases future T2D risk.\n\n🌡️ **Pre-Diabetes** — Blood sugar higher than normal but not yet diabetic. Fully reversible with lifestyle changes!\n\n⚠️ Untreated diabetes can damage kidneys, eyes, nerves, and heart."
    },
    # Stress
    'stress|mental|anxiety|depression|emotional|mindfulness|sleep': {
        'reply': "🧘 **Stress & Mental Health in Diabetes**\n\nStress directly raises blood sugar levels — it's not just mental!\n\n✅ **Proven stress-relief techniques:**\n• **Deep breathing** — 4-7-8 breathing technique (4 inhale, 7 hold, 8 exhale)\n• **Meditation** — 10 min daily with apps like Headspace or Calm\n• **Yoga & Pranayama** — Especially Anulom-Vilom\n• **Adequate sleep** — 7–8 hours; poor sleep raises blood sugar\n• **Social support** — Talk to family and friends\n• **Journaling** — Write down thoughts to process emotions\n\n💊 If anxiety/depression is severe, consult a psychiatrist — mental health IS health."
    },
    # Prevention
    'prevent|prevention|avoid diabetes|reduce risk|lifestyle': {
        'reply': "🛡️ **How to Prevent or Delay Diabetes**\n\n✅ **Top lifestyle changes:**\n1. **Lose weight** — Even 5–7% loss cuts risk by 58%\n2. **Daily exercise** — 30 min walk every day\n3. **Eat smart** — Less sugar, more fiber & protein\n4. **Quit smoking** — Smokers have 30–40% higher diabetes risk\n5. **Limit alcohol** — Max 1 drink/day for women, 2 for men\n6. **Manage stress** — Chronic stress raises blood sugar\n7. **Sleep well** — 7–8 hours per night\n8. **Regular screening** — HbA1c test once a year after 40\n\n💡 Pre-diabetes is 100% reversible with these changes!"
    },
    # BMI / weight
    'bmi|weight|obesity|overweight|fat|lose weight|body mass': {
        'reply': "⚖️ **BMI & Weight in Diabetes**\n\n| BMI | Category | Diabetes Risk |\n|-----|----------|---------------|\n| < 18.5 | Underweight | Low |\n| 18.5–24.9 | Normal | Lowest |\n| 25–29.9 | Overweight | Moderate |\n| 30–34.9 | Obese | High |\n| 35+ | Severely Obese | Very High |\n\n💡 **Calculate BMI:** weight(kg) ÷ height(m)²\n\n✅ **Tips to lose weight safely:**\n• Calorie deficit of 300–500 kcal/day\n• High-protein breakfast (eggs, paneer, dal)\n• Avoid eating after 8 PM\n• Drink 2–3 litres of water daily\n• Walk 10,000 steps daily"
    },
    # Doctor / when to see doctor
    'doctor|hospital|consult|specialist|endocrinologist|test': {
        'reply': "👨‍⚕️ **When to See a Doctor**\n\n🚨 **Go immediately if:**\n• Blood sugar > 300 mg/dL\n• Chest pain, confusion, or unconsciousness\n• Fruity smell in breath (diabetic ketoacidosis)\n• Foot wound that won't heal\n\n📅 **Regular checkups (if diabetic):**\n• Blood sugar — check daily at home\n• HbA1c — every 3 months\n• Eye exam — once a year\n• Kidney function (creatinine) — every 6 months\n• Foot exam — every visit\n• Blood pressure — every visit\n\n🏥 **Specialist to see:** Endocrinologist (diabetes specialist)\n\n💡 Keep a blood sugar diary to show your doctor!"
    },
    # Thank you
    'thank|thanks|thank you|helpful|great|good|awesome|nice': {
        'reply': "😊 You're welcome! Stay healthy and take care. Remember:\n\n• Check your blood sugar regularly\n• Eat right, move more\n• Never skip your medicines\n• Sleep well and manage stress\n\nFeel free to ask me anything anytime! 💙"
    },
    # Result explanation
    'result|prediction|what does it mean|explain result|positive|negative|risk': {
        'reply': "📋 **Understanding Your Result**\n\n🔴 **High Risk (Diabetic):**\nThe AI found patterns similar to diabetic patients in your values. This is a SCREENING result, not a diagnosis.\n→ Get an HbA1c blood test immediately\n→ See an endocrinologist\n→ Start lifestyle changes now\n\n🟢 **Low Risk (Non-Diabetic):**\nYour values don't show strong diabetic patterns.\n→ Keep maintaining healthy habits\n→ Get annual checkups after age 40\n→ Watch your weight and diet\n\n⚠️ This AI tool has 83.85% accuracy. A proper blood test from a certified lab is always the gold standard."
    },
}

def chatbot_reply(message):
    msg = message.lower().strip()
    for pattern, data in CHATBOT_KB.items():
        if any(re.search(r'\b'+kw.strip()+r'\b', msg) for kw in pattern.split('|')):
            return data['reply']
    # Default fallback
    return ("🤔 I'm not sure about that specific question. Here's what I can help with:\n\n"
            "• 🍎 **Diet** — ask 'what food to eat'\n"
            "• 🌿 **Home Remedies** — ask 'home remedies for diabetes'\n"
            "• 💊 **Medicines** — ask 'diabetes medicines'\n"
            "• 🏃 **Exercise** — ask 'exercise tips'\n"
            "• 📊 **Blood Sugar Levels** — ask 'normal blood sugar range'\n"
            "• 🩺 **Symptoms** — ask 'diabetes symptoms'\n"
            "• 🛡️ **Prevention** — ask 'how to prevent diabetes'\n\n"
            "Or type **hello** to see all options!")

# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html', info=model_info)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        d     = request.get_json()
        fs    = scaler.transform(preprocess(d))
        pred  = model.predict(fs)[0]
        proba = model.predict_proba(fs)[0]
        risk  = round(float(proba[1]) * 100, 1)
        level = 'High' if risk >= 60 else ('Moderate' if risk >= 35 else 'Low')
        return jsonify({'success': True, 'result': {
            'prediction':    int(pred),
            'label':         'Diabetic' if pred == 1 else 'Non-Diabetic',
            'confidence':    round(float(max(proba)) * 100, 1),
            'prob_diabetic': risk,
            'prob_healthy':  round(float(proba[0]) * 100, 1),
            'risk_level':    level,
        }})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/chat', methods=['POST'])
def chat():
    try:
        msg   = request.get_json().get('message', '').strip()
        reply = chatbot_reply(msg)
        return jsonify({'success': True, 'reply': reply})
    except Exception as e:
        return jsonify({'success': False, 'reply': 'Sorry, something went wrong. Please try again.'}), 400

if __name__ == '__main__':
    print("\n🩺 Diabetes Detection using SVM")
    print("   http://127.0.0.1:5000\n")
    app.run(debug=True)
